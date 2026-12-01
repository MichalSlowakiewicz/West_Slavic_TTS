"""Language-agnostic F5-TTS dataset preparation, quality filtering, and deterministic splitting."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from rich.console import Console
from rich.table import Table

from wstts.config import ExperimentConfig, load_config
from wstts.data.audio_utils import analyze_audio, load_audio, preprocess_audio, save_audio
from wstts.text import get_normalizer


@dataclass(frozen=True)
class RawUtterance:
    """Raw audio/transcript pair discovered in a local dataset directory."""

    utt_id: str
    speaker: str
    audio_path: Path
    raw_text: str


@dataclass(frozen=True)
class PreparedSample:
    """Cleaned, quality-verified utterance ready for F5-TTS export."""

    utt_id: str
    speaker: str
    audio_rel_path: str
    text: str
    duration_sec: float
    chars_per_sec: float
    lufs: float | None
    silence_ratio: float
    clip_ratio: float


@dataclass(frozen=True)
class SplitResult:
    """Disjoint train / validation / strict hold-out test splits."""

    train: list[PreparedSample]
    val: list[PreparedSample]
    test: list[PreparedSample]


def build_speaker_allow_patterns(speakers: Sequence[str]) -> list[str]:
    """Build HF snapshot_download allow_patterns targeting only configured speaker folders."""
    if not speakers:
        return ["**/*.csv", "**/*.tsv", "**/*.txt", "**/*.wav", "**/*.flac", "README.md"]

    patterns: list[str] = ["README.md"]
    for spk in speakers:
        clean = spk.strip().strip("/")
        if not clean:
            continue
        variants = {clean, clean.lower(), clean.capitalize()}
        for variant in sorted(variants):
            patterns.append(f"{variant}/*")
            patterns.append(f"{variant}/**/*")
    return patterns


def download_source_speakers(
    cfg: ExperimentConfig,
    local_dir: str | Path,
) -> Path:
    """Download only configured speaker folders from HF Hub (skipping giant root raw WAVs)."""
    target_dir = Path(local_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    patterns = build_speaker_allow_patterns(cfg.dataset.speakers)
    snapshot_download(
        repo_id=cfg.dataset.hf_repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=patterns,
    )
    return target_dir


def _detect_delimiter(lines: Sequence[str]) -> str:
    for line in lines[:5]:
        if "|" in line:
            return "|"
        if "\t" in line:
            return "\t"
    return ","


def _read_metadata_table(csv_path: Path) -> list[tuple[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        lines = [line.rstrip("\r\n") for line in fh if line.strip()]
    if not lines:
        return []

    delimiter = "\t" if csv_path.suffix.lower() == ".tsv" else _detect_delimiter(lines)
    rows: list[tuple[str, str]] = []
    header_tokens = {"id", "utt_id", "file", "filename", "audio_file"}

    if delimiter == "|":
        for idx, line in enumerate(lines):
            parts = line.split("|")
            utt_id = parts[0].strip()
            if idx == 0 and utt_id.lower() in header_tokens:
                continue
            text = parts[-1].strip() if len(parts) >= 2 else ""
            rows.append((Path(utt_id).stem, text))
        return rows

    reader = csv.reader(lines, delimiter=delimiter)
    for idx, row in enumerate(reader):
        if not row:
            continue
        utt_id = row[0].strip()
        if idx == 0 and utt_id.lower() in header_tokens:
            continue
        text = row[-1].strip() if len(row) >= 2 else ""
        rows.append((Path(utt_id).stem, text))
    return rows


def discover_local_utterances(
    source_dir: str | Path,
    speakers: Sequence[str] | None = None,
) -> list[RawUtterance]:
    """Discover LJ Speech CSV or paired TXT+WAV utterances inside speaker directories."""
    root = Path(source_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {root}")

    wanted_lower = {s.lower() for s in speakers} if speakers else None
    subdirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))

    if wanted_lower is not None:
        speaker_dirs = [d for d in subdirs if d.name.lower() in wanted_lower]
    elif subdirs:
        speaker_dirs = subdirs
    else:
        speaker_dirs = [root]

    utterances: list[RawUtterance] = []
    for spk_dir in speaker_dirs:
        speaker = spk_dir.name if spk_dir != root else "default"
        wav_by_stem: dict[str, Path] = {}
        for wav_path in sorted(spk_dir.rglob("*.wav")):
            wav_by_stem[wav_path.stem] = wav_path

        table_files = sorted(
            p for p in spk_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".tsv"}
        )
        if table_files:
            for table_file in table_files:
                for utt_id, text in _read_metadata_table(table_file):
                    matched_wav = wav_by_stem.get(utt_id)
                    if matched_wav is not None:
                        utterances.append(
                            RawUtterance(
                                utt_id=utt_id,
                                speaker=speaker,
                                audio_path=matched_wav,
                                raw_text=text,
                            )
                        )
        else:
            for txt_path in sorted(spk_dir.rglob("*.txt")):
                matched_wav = wav_by_stem.get(txt_path.stem)
                if matched_wav is not None:
                    utterances.append(
                        RawUtterance(
                            utt_id=txt_path.stem,
                            speaker=speaker,
                            audio_path=matched_wav,
                            raw_text=txt_path.read_text(encoding="utf-8").strip(),
                        )
                    )

    utterances.sort(key=lambda u: (u.speaker, u.utt_id))
    return utterances


def filter_and_process_utterances(
    utterances: Sequence[RawUtterance],
    output_dir: str | Path,
    cfg: ExperimentConfig,
) -> tuple[list[PreparedSample], dict[str, int]]:
    """Normalize text & audio, filter by quality thresholds, and save 24 kHz mono WAVs."""
    out_root = Path(output_dir)
    wavs_dir = out_root / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    normalizer = get_normalizer(cfg.text.normalizer, lowercase=cfg.text.lowercase)
    ds_cfg = cfg.dataset
    audio_cfg = cfg.audio

    kept: list[PreparedSample] = []
    rejections: Counter[str] = Counter()

    for utt in utterances:
        text = normalizer.normalize(utt.raw_text)
        if not text:
            rejections["empty_text"] += 1
            continue

        try:
            raw_audio, orig_sr = load_audio(utt.audio_path, mono=False)
        except Exception:
            rejections["audio_read_error"] += 1
            continue

        processed = preprocess_audio(raw_audio, orig_sr=orig_sr, cfg=audio_cfg)
        metrics = analyze_audio(
            processed,
            sample_rate=audio_cfg.sample_rate,
            silence_threshold_db=audio_cfg.silence_threshold_db,
        )

        if metrics.duration_sec < ds_cfg.min_duration_sec:
            rejections["duration_too_short"] += 1
            continue
        if metrics.duration_sec > ds_cfg.max_duration_sec:
            rejections["duration_too_long"] += 1
            continue

        chars_per_sec = len(text) / metrics.duration_sec
        if chars_per_sec < ds_cfg.min_chars_per_sec:
            rejections["chars_per_sec_too_low"] += 1
            continue
        if chars_per_sec > ds_cfg.max_chars_per_sec:
            rejections["chars_per_sec_too_high"] += 1
            continue
        if metrics.silence_ratio > ds_cfg.max_silence_ratio:
            rejections["too_much_silence"] += 1
            continue
        if metrics.clip_ratio > ds_cfg.max_clip_ratio:
            rejections["excessive_clipping"] += 1
            continue

        filename = f"{utt.speaker}_{utt.utt_id}.wav"
        save_audio(
            wavs_dir / filename,
            processed,
            sample_rate=audio_cfg.sample_rate,
            subtype=audio_cfg.subtype,
        )
        kept.append(
            PreparedSample(
                utt_id=utt.utt_id,
                speaker=utt.speaker,
                audio_rel_path=f"wavs/{filename}",
                text=text,
                duration_sec=round(metrics.duration_sec, 4),
                chars_per_sec=round(chars_per_sec, 3),
                lufs=round(metrics.lufs, 3) if metrics.lufs is not None else None,
                silence_ratio=round(metrics.silence_ratio, 4),
                clip_ratio=round(metrics.clip_ratio, 6),
            )
        )

    return kept, dict(rejections)


def _allocate_counts(group_sizes: dict[str, int], total_target: int) -> dict[str, int]:
    """Largest-remainder proportional allocation capped by group availability."""
    if total_target <= 0 or not group_sizes:
        return {k: 0 for k in group_sizes}

    total_available = sum(group_sizes.values())
    if total_target > total_available:
        raise ValueError(
            f"Requested {total_target} samples across groups, but only {total_available} available."
        )

    exact = {k: (v / total_available) * total_target for k, v in group_sizes.items()}
    alloc = {k: min(group_sizes[k], int(math.floor(val))) for k, val in exact.items()}

    # Guarantee >=1 sample for small non-empty groups when feasible
    for k in sorted(group_sizes):
        if alloc[k] == 0 and group_sizes[k] > 0 and sum(alloc.values()) < total_target:
            alloc[k] = 1

    remainder = total_target - sum(alloc.values())
    if remainder > 0:
        ranked = sorted(
            group_sizes,
            key=lambda k: (exact[k] - alloc[k], group_sizes[k], k),
            reverse=True,
        )
        for k in ranked:
            if remainder <= 0:
                break
            if alloc[k] < group_sizes[k]:
                alloc[k] += 1
                remainder -= 1
    elif remainder < 0:
        ranked = sorted(group_sizes, key=lambda k: (alloc[k], k), reverse=True)
        for k in ranked:
            if remainder >= 0:
                break
            if alloc[k] > 1:
                alloc[k] -= 1
                remainder += 1
    return alloc


def _pick_length_stratified(
    items: list[PreparedSample],
    count: int,
    rng: random.Random,
    num_bins: int = 3,
) -> tuple[list[PreparedSample], list[PreparedSample]]:
    """Select `count` items stratified across duration quantile bins."""
    if count <= 0:
        return [], list(items)
    if count >= len(items):
        return list(items), []

    sorted_items = sorted(items, key=lambda s: (s.duration_sec, s.utt_id))
    actual_bins = min(num_bins, len(sorted_items))
    bins: dict[str, list[PreparedSample]] = {}
    for b_idx in range(actual_bins):
        lo = (b_idx * len(sorted_items)) // actual_bins
        hi = ((b_idx + 1) * len(sorted_items)) // actual_bins
        bin_slice = list(sorted_items[lo:hi])
        rng.shuffle(bin_slice)
        bins[f"bin_{b_idx}"] = bin_slice

    bin_alloc = _allocate_counts({k: len(v) for k, v in bins.items()}, count)
    picked: list[PreparedSample] = []
    remaining: list[PreparedSample] = []
    for k in sorted(bins):
        take = bin_alloc[k]
        picked.extend(bins[k][:take])
        remaining.extend(bins[k][take:])
    return picked, remaining


def _sample_diacritics(sample: PreparedSample, target_diacritics: Sequence[str]) -> set[str]:
    lowered = sample.text.lower()
    return {d.lower() for d in target_diacritics if d.lower() in lowered}


def _ensure_diacritic_coverage(
    train: list[PreparedSample],
    test: list[PreparedSample],
    target_diacritics: Sequence[str],
) -> tuple[list[PreparedSample], list[PreparedSample]]:
    """Swap train->test items if any corpus-present diacritic is missing from test."""
    if not target_diacritics or not test or not train:
        return train, test

    corpus_present = {
        d.lower()
        for sample in (*train, *test)
        for d in _sample_diacritics(sample, target_diacritics)
    }
    test_counts: Counter[str] = Counter()
    for s in test:
        for d in _sample_diacritics(s, target_diacritics):
            test_counts[d] += 1

    missing = sorted(d for d in corpus_present if test_counts[d] == 0)
    train_mut = list(train)
    test_mut = list(test)

    for dia in missing:
        if test_counts[dia] > 0:
            continue
        candidate_idx = next(
            (i for i, s in enumerate(train_mut) if dia in _sample_diacritics(s, target_diacritics)),
            None,
        )
        if candidate_idx is None:
            continue
        candidate = train_mut[candidate_idx]

        # Find a replaceable test item (preferring same speaker) that won't zero out any diacritic
        def _is_safe_to_remove(item: PreparedSample) -> bool:
            item_dias = _sample_diacritics(item, target_diacritics)
            return all(test_counts[d] > 1 for d in item_dias)

        swap_idx = next(
            (
                i
                for i, s in enumerate(test_mut)
                if s.speaker == candidate.speaker and _is_safe_to_remove(s)
            ),
            None,
        )
        if swap_idx is None:
            swap_idx = next((i for i, s in enumerate(test_mut) if _is_safe_to_remove(s)), None)
        if swap_idx is None:
            continue

        removed = test_mut[swap_idx]
        test_mut[swap_idx] = candidate
        train_mut[candidate_idx] = removed

        for d in _sample_diacritics(removed, target_diacritics):
            test_counts[d] -= 1
        for d in _sample_diacritics(candidate, target_diacritics):
            test_counts[d] += 1

    return train_mut, test_mut


def stratified_holdout_split(
    samples: Sequence[PreparedSample],
    val_size: int,
    test_size: int,
    seed: int = 42,
    target_diacritics: Sequence[str] = (),
    max_samples: int | None = None,
) -> SplitResult:
    """Create deterministic, speaker- and length-stratified train/val/test splits."""
    if not samples:
        raise ValueError("Cannot split an empty sample list.")

    rng = random.Random(seed)
    pool = sorted(samples, key=lambda s: (s.speaker, s.utt_id))

    if max_samples is not None and max_samples < len(pool):
        by_spk_init: dict[str, list[PreparedSample]] = defaultdict(list)
        for s in pool:
            by_spk_init[s.speaker].append(s)
        sub_alloc = _allocate_counts({k: len(v) for k, v in by_spk_init.items()}, max_samples)
        subsampled: list[PreparedSample] = []
        for spk in sorted(by_spk_init):
            picked, _ = _pick_length_stratified(by_spk_init[spk], sub_alloc[spk], rng)
            subsampled.extend(picked)
        pool = sorted(subsampled, key=lambda s: (s.speaker, s.utt_id))

    if val_size + test_size >= len(pool):
        raise ValueError(
            f"val_size ({val_size}) + test_size ({test_size}) must be < "
            f"total available samples ({len(pool)})."
        )

    by_speaker: dict[str, list[PreparedSample]] = defaultdict(list)
    for sample in pool:
        by_speaker[sample.speaker].append(sample)

    test_alloc = _allocate_counts({k: len(v) for k, v in by_speaker.items()}, test_size)
    test_items: list[PreparedSample] = []
    after_test: dict[str, list[PreparedSample]] = {}
    for spk in sorted(by_speaker):
        picked, rem = _pick_length_stratified(by_speaker[spk], test_alloc[spk], rng)
        test_items.extend(picked)
        after_test[spk] = rem

    val_alloc = _allocate_counts({k: len(v) for k, v in after_test.items()}, val_size)
    val_items: list[PreparedSample] = []
    train_items: list[PreparedSample] = []
    for spk in sorted(after_test):
        picked, rem = _pick_length_stratified(after_test[spk], val_alloc[spk], rng)
        val_items.extend(picked)
        train_items.extend(rem)

    train_items, test_items = _ensure_diacritic_coverage(
        train=train_items,
        test=test_items,
        target_diacritics=target_diacritics,
    )

    return SplitResult(
        train=sorted(train_items, key=lambda s: (s.speaker, s.utt_id)),
        val=sorted(val_items, key=lambda s: (s.speaker, s.utt_id)),
        test=sorted(test_items, key=lambda s: (s.speaker, s.utt_id)),
    )


def _write_f5_csv(path: Path, samples: Sequence[PreparedSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("audio_file|text\n")
        for sample in samples:
            clean_text = sample.text.replace("|", " ").replace("\n", " ").strip()
            fh.write(f"{sample.audio_rel_path}|{clean_text}\n")


def _summarize_split(
    samples: Sequence[PreparedSample],
    target_diacritics: Sequence[str],
) -> dict[str, Any]:
    spk_counts = Counter(s.speaker for s in samples)
    total_sec = sum(s.duration_sec for s in samples)
    dia_counts: Counter[str] = Counter({d.lower(): 0 for d in target_diacritics})
    for s in samples:
        low = s.text.lower()
        for d in target_diacritics:
            dl = d.lower()
            dia_counts[dl] += low.count(dl)
    return {
        "count": len(samples),
        "total_duration_sec": round(total_sec, 2),
        "total_duration_min": round(total_sec / 60.0, 2),
        "speakers": dict(sorted(spk_counts.items())),
        "diacritic_counts": dict(dia_counts),
        "missing_diacritics": sorted(d for d, c in dia_counts.items() if c == 0),
    }


def export_f5_splits(
    splits: SplitResult,
    output_dir: str | Path,
    cfg: ExperimentConfig,
    rejection_counts: dict[str, int],
) -> dict[str, Any]:
    """Write F5-TTS metadata.csv (train), per-split CSVs, manifest, and prep report."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # F5-TTS prepare_csv_wavs.py expects <dataset_dir>/metadata.csv + wavs/*.wav
    _write_f5_csv(out_root / "metadata.csv", splits.train)
    _write_f5_csv(out_root / "splits" / "train.csv", splits.train)
    _write_f5_csv(out_root / "splits" / "val.csv", splits.val)
    _write_f5_csv(out_root / "splits" / "test.csv", splits.test)

    manifest = {
        "experiment_name": cfg.experiment_name,
        "language": cfg.text.language,
        "source_hf_repo": cfg.dataset.hf_repo_id,
        "seed": cfg.dataset.seed,
        "sample_rate": cfg.audio.sample_rate,
        "splits": {
            "train": [asdict(s) for s in splits.train],
            "val": [asdict(s) for s in splits.val],
            "test": [asdict(s) for s in splits.test],
        },
    }
    (out_root / "splits_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "experiment_name": cfg.experiment_name,
        "language": cfg.text.language,
        "seed": cfg.dataset.seed,
        "rejection_counts": rejection_counts,
        "splits": {
            "train": _summarize_split(splits.train, cfg.text.target_diacritics),
            "val": _summarize_split(splits.val, cfg.text.target_diacritics),
            "test": _summarize_split(splits.test, cfg.text.target_diacritics),
        },
    }
    (out_root / "prep_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def push_prepared_dataset_to_hub(
    output_dir: str | Path,
    repo_id: str,
    private: bool = True,
) -> str:
    """Upload prepared 24 kHz WAVs, CSVs, and split manifests to Hugging Face Hub."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(output_dir),
        commit_message="Upload prepared F5-TTS dataset and deterministic hold-out splits",
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def prepare_dataset_pipeline(
    cfg: ExperimentConfig,
    output_dir: str | Path,
    source_dir: str | Path | None = None,
    cache_dir: str | Path = ".cache/hf_raw_speakers",
    push_repo_id: str | None = None,
    private: bool = True,
) -> dict[str, Any]:
    """Run full preparation pipeline: download speakers -> clean -> filter -> split -> export."""
    resolved_source = (
        Path(source_dir)
        if source_dir is not None
        else download_source_speakers(cfg, local_dir=Path(cache_dir) / cfg.experiment_name)
    )
    utterances = discover_local_utterances(resolved_source, speakers=cfg.dataset.speakers)
    samples, rejections = filter_and_process_utterances(
        utterances=utterances,
        output_dir=output_dir,
        cfg=cfg,
    )
    splits = stratified_holdout_split(
        samples=samples,
        val_size=cfg.dataset.val_size,
        test_size=cfg.dataset.test_size,
        seed=cfg.dataset.seed,
        target_diacritics=cfg.text.target_diacritics,
        max_samples=cfg.training.max_samples,
    )
    report = export_f5_splits(
        splits=splits,
        output_dir=output_dir,
        cfg=cfg,
        rejection_counts=rejections,
    )

    target_repo = push_repo_id or cfg.dataset.target_hf_repo_id
    if target_repo:
        report["hf_dataset_url"] = push_prepared_dataset_to_hub(
            output_dir=output_dir,
            repo_id=target_repo,
            private=private,
        )
    return report


def _print_report(report: dict[str, Any], console: Console) -> None:
    table = Table(title=f"Prepared F5-TTS Splits ({report['experiment_name']})")
    table.add_column("Split")
    table.add_column("Samples", justify="right")
    table.add_column("Minutes", justify="right")
    table.add_column("Speakers")
    table.add_column("Missing Diacritics")
    for name in ("train", "val", "test"):
        info = report["splits"][name]
        spk_str = ", ".join(f"{k}:{v}" for k, v in info["speakers"].items())
        miss_str = ", ".join(info["missing_diacritics"]) or "none"
        table.add_row(name, str(info["count"]), str(info["total_duration_min"]), spk_str, miss_str)
    console.print(table)
    if report["rejection_counts"]:
        console.print(f"[yellow]Filtered out:[/yellow] {report['rejection_counts']}")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for preparing an F5-TTS dataset from an ExperimentConfig YAML."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Clean audio, filter, split (train/val/test), and export F5-TTS dataset."
    )
    parser.add_argument("--config", required=True, help="Path to YAML ExperimentConfig")
    parser.add_argument("--output-dir", required=True, help="Directory for prepared F5-TTS output")
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Optional local raw dataset directory (skips HF Hub download when provided)",
    )
    parser.add_argument("--cache-dir", default=".cache/hf_raw_speakers")
    parser.add_argument("--push-to-hub", default=None, help="Optional HF dataset repo ID to upload")
    parser.add_argument("--public", action="store_true", help="Create public HF dataset repo")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    report = prepare_dataset_pipeline(
        cfg=cfg,
        output_dir=args.output_dir,
        source_dir=args.source_dir,
        cache_dir=args.cache_dir,
        push_repo_id=args.push_to_hub,
        private=not args.public,
    )
    _print_report(report, Console())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
