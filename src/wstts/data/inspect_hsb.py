"""Inspect Hugging Face Upper Sorbian dataset (Korla/nahrawanja-tts) without downloading audio."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile
from rich.console import Console
from rich.table import Table

from wstts.text import TextNormalizer, get_normalizer

METADATA_EXTENSIONS: frozenset[str] = frozenset({".csv", ".tsv", ".txt", ".json", ".jsonl", ".md"})
AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"})
ARCHIVE_EXTENSIONS: frozenset[str] = frozenset({".tar", ".gz", ".tgz", ".zip", ".7z", ".bz2"})


@dataclass(frozen=True)
class RepoFileInfo:
    """Lightweight representation of a file in a Hugging Face dataset repository."""

    path: str
    size_bytes: int

    @property
    def extension(self) -> str:
        return Path(self.path).suffix.lower()

    @property
    def top_folder(self) -> str:
        parts = Path(self.path).parts
        return parts[0] if len(parts) > 1 else "<root>"


@dataclass(frozen=True)
class TranscriptRecord:
    """Single transcript entry parsed from metadata or sidecar text file."""

    speaker: str
    utt_id: str
    text: str
    source_file: str


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _distribution_stats(values: Sequence[int | float]) -> dict[str, float]:
    if not values:
        return {"count": 0.0, "min": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    sorted_vals = sorted(float(v) for v in values)
    return {
        "count": float(len(sorted_vals)),
        "min": sorted_vals[0],
        "median": float(statistics.median(sorted_vals)),
        "p95": _percentile(sorted_vals, 95.0),
        "max": sorted_vals[-1],
    }


def list_dataset_files(repo_id: str) -> list[RepoFileInfo]:
    """List all files and byte sizes in a HF dataset repo via API without downloading blobs."""
    api = HfApi()
    entries = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True)
    files: list[RepoFileInfo] = []
    for entry in entries:
        if isinstance(entry, RepoFile):
            files.append(RepoFileInfo(path=entry.path, size_bytes=int(entry.size or 0)))
    return sorted(files, key=lambda item: item.path)


def summarize_repo_tree(
    files: list[RepoFileInfo],
    large_audio_threshold_bytes: int = 5_000_000,
) -> dict[str, Any]:
    """Summarize file counts, sizes, audio distributions, and large raw files."""
    by_folder_ext: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"count": 0, "total_mb": 0.0})
    )
    wav_sizes_kb: list[float] = []
    large_audio_files: list[dict[str, Any]] = []
    archive_files: list[dict[str, Any]] = []
    total_bytes = 0

    for item in files:
        total_bytes += item.size_bytes
        ext = item.extension or "<no_ext>"
        bucket = by_folder_ext[item.top_folder][ext]
        bucket["count"] += 1
        bucket["total_mb"] = round(bucket["total_mb"] + item.size_bytes / (1024 * 1024), 4)

        if ext == ".wav":
            wav_sizes_kb.append(item.size_bytes / 1024.0)
        if ext in AUDIO_EXTENSIONS and item.size_bytes > large_audio_threshold_bytes:
            large_audio_files.append(
                {
                    "path": item.path,
                    "size_mb": round(item.size_bytes / (1024 * 1024), 2),
                }
            )
        if ext in ARCHIVE_EXTENSIONS:
            archive_files.append(
                {
                    "path": item.path,
                    "size_mb": round(item.size_bytes / (1024 * 1024), 2),
                }
            )

    return {
        "total_files": len(files),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "folders": {folder: dict(exts) for folder, exts in sorted(by_folder_ext.items())},
        "wav_size_kb_stats": _distribution_stats(wav_sizes_kb),
        "large_audio_files": large_audio_files,
        "archive_files": archive_files,
    }


def filter_metadata_files(files: list[RepoFileInfo]) -> list[RepoFileInfo]:
    """Return only lightweight text/metadata files, never audio or archives."""
    selected: list[RepoFileInfo] = []
    for item in files:
        if item.extension in AUDIO_EXTENSIONS or item.extension in ARCHIVE_EXTENSIONS:
            continue
        if item.extension in METADATA_EXTENSIONS or Path(item.path).name == "README.md":
            selected.append(item)
    return selected


def download_metadata_only(
    repo_id: str,
    files: list[RepoFileInfo],
    cache_dir: str | Path,
    max_total_bytes: int = 50_000_000,
) -> dict[str, Path]:
    """Download only metadata/text files after verifying total byte size <= max_total_bytes."""
    meta_files = filter_metadata_files(files)
    total_bytes = sum(item.size_bytes for item in meta_files)
    if total_bytes > max_total_bytes:
        raise RuntimeError(
            f"Metadata files total {total_bytes} bytes, exceeding safety limit {max_total_bytes}."
        )

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    local_map: dict[str, Path] = {}
    for item in meta_files:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=item.path,
            local_dir=str(cache_path),
        )
        local_map[item.path] = Path(downloaded)
    return local_map


def _detect_csv_delimiter(sample_lines: list[str], fallback: str = "|") -> str:
    for line in sample_lines:
        if "|" in line:
            return "|"
        if "\t" in line:
            return "\t"
    return fallback


def _parse_ljspeech_table(path: Path, speaker: str, rel_path: str) -> list[TranscriptRecord]:
    with path.open("r", encoding="utf-8-sig") as fh:
        lines = [line.rstrip("\r\n") for line in fh if line.strip()]
    if not lines:
        return []

    delimiter = "\t" if path.suffix.lower() == ".tsv" else _detect_csv_delimiter(lines[:5])
    records: list[TranscriptRecord] = []

    if delimiter == "|":
        for idx, line in enumerate(lines):
            parts = line.split("|")
            utt_id = parts[0].strip()
            if idx == 0 and utt_id.lower() in {"id", "utt_id", "file", "filename", "audio_file"}:
                continue
            text = parts[-1].strip() if len(parts) >= 2 else ""
            records.append(
                TranscriptRecord(
                    speaker=speaker,
                    utt_id=Path(utt_id).stem,
                    text=text,
                    source_file=rel_path,
                )
            )
        return records

    reader = csv.reader(lines, delimiter=delimiter)
    for idx, row in enumerate(reader):
        if not row:
            continue
        utt_id = row[0].strip()
        if idx == 0 and utt_id.lower() in {"id", "utt_id", "file", "filename", "audio_file"}:
            continue
        text = row[-1].strip() if len(row) >= 2 else ""
        records.append(
            TranscriptRecord(
                speaker=speaker,
                utt_id=Path(utt_id).stem,
                text=text,
                source_file=rel_path,
            )
        )
    return records


def _extract_speaker_and_key(rel_path: str) -> tuple[str, str]:
    p = Path(rel_path)
    parts = p.parts
    speaker = parts[0] if len(parts) > 1 else "<root>"
    # Normalize relative key within speaker dir (strip optional wavs/ or txt/ subdir)
    subparts = parts[1:] if len(parts) > 1 else parts
    if len(subparts) > 1 and subparts[0].lower() in {"wavs", "wav", "audio", "txt", "text"}:
        subparts = subparts[1:]
    stem_key = str(Path(*subparts).with_suffix("")).replace("\\", "/")
    return speaker, stem_key


def parse_speaker_transcripts(
    repo_files: list[RepoFileInfo],
    local_files: dict[str, Path],
) -> tuple[dict[str, list[TranscriptRecord]], dict[str, dict[str, Any]]]:
    """Parse LJ Speech CSV/TSV or paired .txt transcripts per speaker and cross-check .wavs."""
    wav_keys_by_speaker: dict[str, list[str]] = defaultdict(list)
    table_files_by_speaker: dict[str, list[str]] = defaultdict(list)
    txt_files_by_speaker: dict[str, list[str]] = defaultdict(list)

    for item in repo_files:
        speaker, stem_key = _extract_speaker_and_key(item.path)
        ext = item.extension
        if ext == ".wav":
            wav_keys_by_speaker[speaker].append(stem_key)
        elif ext in {".csv", ".tsv"}:
            table_files_by_speaker[speaker].append(item.path)
        elif ext == ".txt" and item.path in local_files:
            txt_files_by_speaker[speaker].append(item.path)

    all_speakers = sorted(
        set(wav_keys_by_speaker) | set(table_files_by_speaker) | set(txt_files_by_speaker)
    )
    records_by_speaker: dict[str, list[TranscriptRecord]] = {}
    alignment_by_speaker: dict[str, dict[str, Any]] = {}

    for speaker in all_speakers:
        records: list[TranscriptRecord] = []
        metadata_format = "none"

        table_paths = table_files_by_speaker.get(speaker, [])
        txt_paths = txt_files_by_speaker.get(speaker, [])

        if table_paths:
            metadata_format = "ljspeech_table"
            for rel_path in table_paths:
                if rel_path in local_files:
                    records.extend(_parse_ljspeech_table(local_files[rel_path], speaker, rel_path))
        elif txt_paths:
            metadata_format = "paired_txt"
            for rel_path in txt_paths:
                _, stem_key = _extract_speaker_and_key(rel_path)
                content = local_files[rel_path].read_text(encoding="utf-8").strip()
                records.append(
                    TranscriptRecord(
                        speaker=speaker,
                        utt_id=stem_key,
                        text=content,
                        source_file=rel_path,
                    )
                )

        # Normalize utterance keys for cross-check against WAV paths
        wav_keys = wav_keys_by_speaker.get(speaker, [])
        wav_set = set(wav_keys)
        wav_basenames: dict[str, list[str]] = defaultdict(list)
        for wk in wav_keys:
            wav_basenames[Path(wk).name].append(wk)

        transcript_keys: list[str] = []
        duplicate_ids: list[str] = []
        seen_ids: set[str] = set()
        empty_transcripts: list[str] = []
        matched_wav_keys: set[str] = set()
        missing_audio: list[str] = []

        for rec in records:
            if rec.utt_id in seen_ids:
                duplicate_ids.append(rec.utt_id)
            seen_ids.add(rec.utt_id)
            transcript_keys.append(rec.utt_id)

            if not rec.text.strip():
                empty_transcripts.append(rec.utt_id)

            if rec.utt_id in wav_set:
                matched_wav_keys.add(rec.utt_id)
            elif Path(rec.utt_id).name in wav_basenames:
                matched_wav_keys.update(wav_basenames[Path(rec.utt_id).name])
            else:
                missing_audio.append(rec.utt_id)

        orphan_audio = sorted(wav_set - matched_wav_keys)
        records_by_speaker[speaker] = records
        alignment_by_speaker[speaker] = {
            "metadata_format": metadata_format,
            "wav_count": len(wav_keys),
            "transcript_count": len(records),
            "matched_pairs": len(matched_wav_keys),
            "missing_audio_count": len(missing_audio),
            "missing_audio_sample": missing_audio[:10],
            "orphan_audio_count": len(orphan_audio),
            "orphan_audio_sample": orphan_audio[:10],
            "empty_transcripts_count": len(empty_transcripts),
            "duplicate_ids_count": len(duplicate_ids),
        }

    return records_by_speaker, alignment_by_speaker


def analyze_transcripts(
    records: list[TranscriptRecord],
    normalizer: TextNormalizer,
) -> dict[str, Any]:
    """Analyze lengths, Unicode NFC vs NFD, diacritic coverage, and unexpected characters."""
    char_lengths: list[int] = []
    word_lengths: list[int] = []
    non_nfc_count = 0
    diacritic_totals: Counter[str] = Counter({d: 0 for d in normalizer.diacritics})
    raw_unexpected: Counter[str] = Counter()
    raw_examples: dict[str, list[str]] = defaultdict(list)
    norm_unexpected: Counter[str] = Counter()
    norm_examples: dict[str, list[str]] = defaultdict(list)

    for rec in records:
        raw_text = rec.text
        if unicodedata.normalize("NFC", raw_text) != raw_text:
            non_nfc_count += 1

        norm_text = normalizer.normalize(raw_text)
        char_lengths.append(len(norm_text))
        word_lengths.append(len(norm_text.split()))

        for dia, cnt in normalizer.diacritic_counts(norm_text).items():
            diacritic_totals[dia] += cnt

        for ch in normalizer.find_unexpected_chars(raw_text):
            raw_unexpected[ch] += raw_text.count(ch)
            if len(raw_examples[ch]) < 3:
                raw_examples[ch].append(f"{rec.speaker}/{rec.utt_id}: {raw_text[:100]}")

        for ch in normalizer.find_unexpected_chars(norm_text):
            norm_unexpected[ch] += norm_text.count(ch)
            if len(norm_examples[ch]) < 3:
                norm_examples[ch].append(f"{rec.speaker}/{rec.utt_id}: {norm_text[:100]}")

    def _format_unexpected(
        counts: Counter[str],
        examples: dict[str, list[str]],
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ch, count in counts.most_common():
            out.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "unicode_name": unicodedata.name(ch, "<unknown>"),
                    "count": count,
                    "examples": examples[ch],
                }
            )
        return out

    return {
        "utterance_count": len(records),
        "non_nfc_count": non_nfc_count,
        "char_length_stats": _distribution_stats(char_lengths),
        "word_length_stats": _distribution_stats(word_lengths),
        "diacritic_counts": dict(diacritic_totals),
        "raw_unexpected_chars": _format_unexpected(raw_unexpected, raw_examples),
        "normalized_unexpected_chars": _format_unexpected(norm_unexpected, norm_examples),
    }


def inspect_hf_dataset(
    repo_id: str,
    language: str = "hsb",
    cache_dir: str | Path = ".cache/hf_metadata",
) -> dict[str, Any]:
    """Run full metadata-only inspection on a Hugging Face TTS dataset repository."""
    normalizer = get_normalizer(language)
    repo_files = list_dataset_files(repo_id)
    tree_summary = summarize_repo_tree(repo_files)
    meta_files = filter_metadata_files(repo_files)
    local_files = download_metadata_only(repo_id, repo_files, cache_dir=cache_dir)

    records_by_speaker, alignment_by_speaker = parse_speaker_transcripts(repo_files, local_files)
    all_records = [rec for recs in records_by_speaker.values() for rec in recs]

    per_speaker_text = {
        speaker: analyze_transcripts(recs, normalizer)
        for speaker, recs in records_by_speaker.items()
        if recs
    }
    overall_text = analyze_transcripts(all_records, normalizer)

    return {
        "repo_id": repo_id,
        "language": language,
        "tree_summary": tree_summary,
        "metadata_files_downloaded": [asdict(item) for item in meta_files],
        "speaker_alignment": alignment_by_speaker,
        "overall_text_analysis": overall_text,
        "per_speaker_text_analysis": per_speaker_text,
    }


def _print_rich_report(report: dict[str, Any], console: Console) -> None:
    tree = report["tree_summary"]
    console.print(
        f"[bold cyan]Dataset:[/bold cyan] {report['repo_id']} "
        f"| Files: {tree['total_files']} | Total size: {tree['total_mb']} MB"
    )

    folder_table = Table(title="Repository Structure (by top folder & extension)")
    folder_table.add_column("Folder")
    folder_table.add_column("Ext")
    folder_table.add_column("Count", justify="right")
    folder_table.add_column("Total MB", justify="right")
    for folder, exts in tree["folders"].items():
        for ext, stats in exts.items():
            folder_table.add_row(folder, ext, str(stats["count"]), str(stats["total_mb"]))
    console.print(folder_table)

    align_table = Table(title="Speaker Audio <-> Transcript Alignment")
    align_table.add_column("Speaker")
    align_table.add_column("Format")
    align_table.add_column("WAVs", justify="right")
    align_table.add_column("Transcripts", justify="right")
    align_table.add_column("Matched", justify="right")
    align_table.add_column("Missing WAV", justify="right")
    align_table.add_column("Orphan WAV", justify="right")
    for speaker, info in report["speaker_alignment"].items():
        align_table.add_row(
            speaker,
            info["metadata_format"],
            str(info["wav_count"]),
            str(info["transcript_count"]),
            str(info["matched_pairs"]),
            str(info["missing_audio_count"]),
            str(info["orphan_audio_count"]),
        )
    console.print(align_table)

    overall = report["overall_text_analysis"]
    dia_table = Table(title=f"Diacritic Frequencies ({report['language']})")
    dia_table.add_column("Char")
    dia_table.add_column("Count", justify="right")
    for ch, cnt in overall["diacritic_counts"].items():
        dia_table.add_row(ch, str(cnt))
    console.print(dia_table)

    unexpected = overall["normalized_unexpected_chars"]
    if unexpected:
        unexp_table = Table(title="Unexpected Characters After Normalization")
        unexp_table.add_column("Char")
        unexp_table.add_column("Codepoint")
        unexp_table.add_column("Name")
        unexp_table.add_column("Count", justify="right")
        for row in unexpected[:25]:
            unexp_table.add_row(
                row["char"],
                row["codepoint"],
                row["unicode_name"],
                str(row["count"]),
            )
        console.print(unexp_table)
    else:
        console.print("[bold green]No unexpected characters after normalization.[/bold green]")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for inspecting a Hugging Face TTS dataset."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description=(
            "Inspect Korla/nahrawanja-tts metadata and transcripts without downloading WAVs."
        )
    )
    parser.add_argument("--repo-id", default="Korla/nahrawanja-tts")
    parser.add_argument("--language", default="hsb")
    parser.add_argument("--cache-dir", default=".cache/hf_metadata")
    parser.add_argument("--output", default="reports/hsb_inspection.json")
    args = parser.parse_args(argv)

    report = inspect_hf_dataset(
        repo_id=args.repo_id,
        language=args.language,
        cache_dir=args.cache_dir,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    console = Console()
    _print_rich_report(report, console)
    console.print(f"[green]Saved JSON report to:[/green] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
