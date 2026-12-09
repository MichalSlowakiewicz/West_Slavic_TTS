"""Retake-safe, leak-free recovery of raw <root> recordings via Silero-VAD + Whisper-HSB."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from wstts.config import ExperimentConfig, load_config
from wstts.data.audio_utils import analyze_audio, load_audio, preprocess_audio, save_audio
from wstts.data.prepare_f5 import (
    PreparedSample,
    SplitResult,
    export_f5_splits,
    push_prepared_dataset_to_hub,
)
from wstts.text import TextNormalizer, get_normalizer

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SpeechSegment:
    """Contiguous speech interval (seconds) with optional ASR transcript."""

    start_sec: float
    end_sec: float
    transcript: str = ""

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass(frozen=True)
class AlignedClip:
    """Quality-verified alignment between a VAD audio segment and a script line."""

    source_file: str
    speaker: str
    line_index: int
    text: str
    start_sec: float
    end_sec: float
    duration_sec: float
    chars_per_sec: float
    whisper_text: str
    cer: float
    is_merged_vad: bool = False


def normalize_for_match(text: str) -> str:
    """Normalize text for fuzzy matching / CER comparison (lowercase, NFC, no punctuation)."""
    nfc = unicodedata.normalize("NFC", text).lower()
    stripped = _PUNCT_STRIP_RE.sub(" ", nfc)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _levenshtein_distance(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein

        return int(Levenshtein.distance(a, b))
    except ImportError:
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]


def char_error_rate(ref: str, hyp: str) -> float:
    """Normalized Character Error Rate between reference script line and Whisper hypothesis."""
    r = normalize_for_match(ref)
    h = normalize_for_match(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return float(_levenshtein_distance(r, h) / len(r))


def fuzzy_ratio(a: str, b: str) -> float:
    """Return normalized string similarity in [0.0, 1.0] using rapidfuzz if installed."""
    na = normalize_for_match(a)
    nb = normalize_for_match(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    try:
        from rapidfuzz import fuzz

        return float(fuzz.ratio(na, nb) / 100.0)
    except ImportError:
        return float(SequenceMatcher(None, na, nb).ratio())


def merge_vad_segments(
    raw_segments: Sequence[SpeechSegment],
    max_gap_sec: float = 0.45,
    max_merged_sec: float = 14.5,
    min_seg_sec: float = 0.4,
) -> list[SpeechSegment]:
    """Merge brief intra-sentence pauses while keeping segments within max_merged_sec."""
    valid = sorted(
        (s for s in raw_segments if s.end_sec > s.start_sec),
        key=lambda s: (s.start_sec, s.end_sec),
    )
    if not valid:
        return []

    merged: list[SpeechSegment] = [
        SpeechSegment(start_sec=valid[0].start_sec, end_sec=valid[0].end_sec)
    ]
    for seg in valid[1:]:
        prev = merged[-1]
        gap = seg.start_sec - prev.end_sec
        combined_dur = seg.end_sec - prev.start_sec
        if gap <= max_gap_sec and combined_dur <= max_merged_sec:
            merged[-1] = SpeechSegment(start_sec=prev.start_sec, end_sec=seg.end_sec)
        else:
            merged.append(SpeechSegment(start_sec=seg.start_sec, end_sec=seg.end_sec))

    return [s for s in merged if s.duration_sec >= min_seg_sec]


def match_segments_to_lines(
    segments: Sequence[SpeechSegment],
    lines: Sequence[str],
    *,
    source_file: str,
    speaker: str,
    normalizer: TextNormalizer,
    max_cer: float = 0.08,
    min_duration_sec: float = 1.5,
    max_duration_sec: float = 15.0,
    min_cps: float = 7.0,
    max_cps: float = 22.0,
    min_prefilter_ratio: float = 0.55,
) -> tuple[list[AlignedClip], dict[str, int]]:
    """Align transcribed VAD segments (single & adjacent pairs) to script lines.

    Deduplicates retakes by keeping strictly the single lowest-CER candidate per line,
    and avoids overlapping audio intervals across accepted clips.
    """
    rejections: Counter[str] = Counter()
    normalized_lines: list[tuple[int, str, str, set[str]]] = []
    for idx, raw_line in enumerate(lines):
        cleaned = normalizer.normalize(raw_line)
        norm_cmp = normalize_for_match(cleaned)
        if not cleaned or not norm_cmp:
            continue
        normalized_lines.append((idx, cleaned, norm_cmp, set(norm_cmp.split())))

    if not normalized_lines or not segments:
        return [], dict(rejections)

    @dataclass
    class _Candidate:
        clip: AlignedClip
        seg_indices: tuple[int, ...]

    raw_candidates: list[_Candidate] = []
    ordered_segs = sorted(segments, key=lambda s: (s.start_sec, s.end_sec))

    def _build_window_candidates() -> list[tuple[tuple[int, ...], float, float, str, bool]]:
        windows: list[tuple[tuple[int, ...], float, float, str, bool]] = []
        for i, seg in enumerate(ordered_segs):
            if seg.transcript.strip():
                windows.append(((i,), seg.start_sec, seg.end_sec, seg.transcript.strip(), False))
            if i + 1 < len(ordered_segs):
                nxt = ordered_segs[i + 1]
                pair_dur = nxt.end_sec - seg.start_sec
                if pair_dur <= max_duration_sec and nxt.transcript.strip():
                    joined = f"{seg.transcript.strip()} {nxt.transcript.strip()}".strip()
                    windows.append(((i, i + 1), seg.start_sec, nxt.end_sec, joined, True))
        return windows

    for seg_ids, start_s, end_s, hyp_text, is_merged in _build_window_candidates():
        dur = end_s - start_s
        if dur < min_duration_sec:
            if not is_merged:
                rejections["duration_too_short"] += 1
            continue
        if dur > max_duration_sec:
            if not is_merged:
                rejections["duration_too_long"] += 1
            continue

        hyp_norm = normalize_for_match(hyp_text)
        if not hyp_norm:
            if not is_merged:
                rejections["empty_transcript"] += 1
            continue
        hyp_words = set(hyp_norm.split())

        best_line: tuple[int, str, str] | None = None
        best_score = 0.0
        for line_idx, cleaned_line, line_norm, line_words in normalized_lines:
            # Fast lexical overlap check before full string matching
            if hyp_words and line_words:
                min_shared = 1 if len(hyp_words) <= 2 or len(line_words) <= 2 else 2
                if len(hyp_words & line_words) < min_shared:
                    continue
            sim = fuzzy_ratio(line_norm, hyp_norm)
            if sim > best_score:
                best_score = sim
                best_line = (line_idx, cleaned_line, line_norm)

        if best_line is None or best_score < min_prefilter_ratio:
            if not is_merged:
                rejections["no_script_match"] += 1
            continue

        line_idx, cleaned_line, _ = best_line
        cer = char_error_rate(cleaned_line, hyp_text)
        if cer > max_cer:
            if not is_merged:
                rejections["cer_above_threshold"] += 1
            continue

        cps = len(cleaned_line) / dur
        if cps < min_cps:
            if not is_merged:
                rejections["chars_per_sec_too_low"] += 1
            continue
        if cps > max_cps:
            if not is_merged:
                rejections["chars_per_sec_too_high"] += 1
            continue

        raw_candidates.append(
            _Candidate(
                clip=AlignedClip(
                    source_file=source_file,
                    speaker=speaker,
                    line_index=line_idx,
                    text=cleaned_line,
                    start_sec=round(start_s, 3),
                    end_sec=round(end_s, 3),
                    duration_sec=round(dur, 4),
                    chars_per_sec=round(cps, 3),
                    whisper_text=hyp_text,
                    cer=round(cer, 5),
                    is_merged_vad=is_merged,
                ),
                seg_indices=seg_ids,
            )
        )

    # Sort globally by quality: lowest CER first, prefer single segment over merged, then pace ~12.4
    raw_candidates.sort(
        key=lambda c: (
            c.clip.cer,
            1 if c.clip.is_merged_vad else 0,
            abs(c.clip.chars_per_sec - 12.4),
            c.clip.start_sec,
        )
    )

    used_lines: set[int] = set()
    used_segs: set[int] = set()
    accepted: list[AlignedClip] = []
    for cand in raw_candidates:
        if any(sid in used_segs for sid in cand.seg_indices):
            continue
        if cand.clip.line_index in used_lines:
            rejections["duplicate_retake_dropped"] += 1
            continue
        used_lines.add(cand.clip.line_index)
        used_segs.update(cand.seg_indices)
        accepted.append(cand.clip)

    accepted.sort(key=lambda c: (c.start_sec, c.line_index))
    return accepted, dict(rejections)


def is_leak_or_duplicate(
    text: str,
    blocklist_norm: Sequence[str],
    fuzzy_threshold: float = 0.75,
) -> bool:
    """Return True if `text` matches any blocklisted sentence exactly, via substring, or fuzzy."""
    norm = normalize_for_match(text)
    if not norm:
        return False
    q_words = set(norm.split())
    for ref_norm in blocklist_norm:
        if not ref_norm:
            continue
        if norm == ref_norm:
            return True
        if len(norm) >= 8 and len(ref_norm) >= 8 and (norm in ref_norm or ref_norm in norm):
            return True
        ref_words = set(ref_norm.split())
        if q_words and ref_words:
            # Skip pairs with negligible word overlap unless both strings are very short
            min_shared = 1 if min(len(q_words), len(ref_words)) <= 3 else 2
            if len(q_words & ref_words) < min_shared:
                continue
        if fuzzy_ratio(norm, ref_norm) >= fuzzy_threshold:
            return True
    return False


def filter_anti_leakage(
    clips: Sequence[AlignedClip],
    *,
    val_texts: Sequence[str],
    test_texts: Sequence[str],
    base_train_texts: Sequence[str],
    fuzzy_threshold: float = 0.75,
) -> tuple[list[AlignedClip], dict[str, int]]:
    """Reject any newly aligned clip colliding with frozen val, test, or base train texts."""
    val_norm = [normalize_for_match(t) for t in val_texts if normalize_for_match(t)]
    test_norm = [normalize_for_match(t) for t in test_texts if normalize_for_match(t)]
    train_norm = [normalize_for_match(t) for t in base_train_texts if normalize_for_match(t)]

    kept: list[AlignedClip] = []
    stats: Counter[str] = Counter()
    seen_new_norm: list[str] = []

    for clip in clips:
        if is_leak_or_duplicate(clip.text, test_norm, fuzzy_threshold=fuzzy_threshold):
            stats["rejected_leak_test"] += 1
            continue
        if is_leak_or_duplicate(clip.text, val_norm, fuzzy_threshold=fuzzy_threshold):
            stats["rejected_leak_val"] += 1
            continue
        if is_leak_or_duplicate(clip.text, train_norm, fuzzy_threshold=fuzzy_threshold):
            stats["rejected_dup_base_train"] += 1
            continue
        if is_leak_or_duplicate(clip.text, seen_new_norm, fuzzy_threshold=0.90):
            stats["rejected_dup_within_root"] += 1
            continue
        seen_new_norm.append(normalize_for_match(clip.text))
        kept.append(clip)

    return kept, dict(stats)


def assert_zero_leakage(
    final_train_texts: Sequence[str],
    val_texts: Sequence[str],
    test_texts: Sequence[str],
    fuzzy_threshold: float = 0.75,
) -> None:
    """Hard verification gate: fail loudly if any train text collides with val or test."""
    val_norm = [normalize_for_match(t) for t in val_texts if normalize_for_match(t)]
    test_norm = [normalize_for_match(t) for t in test_texts if normalize_for_match(t)]

    for text in final_train_texts:
        if is_leak_or_duplicate(text, test_norm, fuzzy_threshold=fuzzy_threshold):
            raise AssertionError(f"Hold-out TEST leakage detected for train text: {text!r}")
        if is_leak_or_duplicate(text, val_norm, fuzzy_threshold=fuzzy_threshold):
            raise AssertionError(f"Hold-out VAL leakage detected for train text: {text!r}")


def _speaker_from_root_filename(path: Path) -> str:
    """Infer lowercase speaker ID (`korla` or `cyril`) from root filename like `Cyril 9.wav`."""
    stem_low = path.stem.strip().lower()
    if stem_low.startswith("cyril"):
        return "cyril"
    if stem_low.startswith("korla"):
        return "korla"
    return stem_low.split()[0]


def _run_silero_vad(wav_path: Path) -> list[SpeechSegment]:
    """Run Silero-VAD on a mono 16 kHz resampled view of `wav_path`."""
    import torch

    from wstts.data.audio_utils import resample_audio

    audio, orig_sr = load_audio(wav_path, mono=True)
    audio_16k = resample_audio(audio, orig_sr=orig_sr, target_sr=16000)

    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]
    wav_tensor = torch.from_numpy(audio_16k)
    raw_ts = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=16000,
        threshold=0.45,
        min_speech_duration_ms=350,
        min_silence_duration_ms=250,
    )
    return [
        SpeechSegment(start_sec=float(ts["start"]) / 16000.0, end_sec=float(ts["end"]) / 16000.0)
        for ts in raw_ts
    ]


def _load_whisper_asr_pipeline(cfg: ExperimentConfig) -> Any:
    """Load the Upper Sorbian Whisper ASR pipeline on CUDA when available."""
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model_ids = [cfg.eval.asr_model_id]
    if cfg.eval.asr_fallback_model_id:
        model_ids.append(cfg.eval.asr_fallback_model_id)

    last_exc: Exception | None = None
    for model_id in model_ids:
        try:
            print(f"[align_root] Loading ASR model: {model_id}", flush=True)
            return pipeline(
                task="automatic-speech-recognition",
                model=model_id,
                device=device,
                torch_dtype=dtype,
            )
        except Exception as exc:
            last_exc = exc
            print(f"[align_root] Warning: failed to load {model_id}: {exc}", flush=True)
    raise RuntimeError(f"Could not load any HSB Whisper ASR model: {last_exc}")


def _transcribe_vad_segments(
    wav_path: Path,
    segments: Sequence[SpeechSegment],
    asr_pipe: Any,
    batch_size: int = 16,
) -> list[SpeechSegment]:
    """Transcribe merged VAD intervals using Whisper-HSB in batches."""
    from wstts.data.audio_utils import resample_audio

    audio, orig_sr = load_audio(wav_path, mono=True)
    audio_16k = resample_audio(audio, orig_sr=orig_sr, target_sr=16000)

    inputs: list[dict[str, Any]] = []
    valid_segs: list[SpeechSegment] = []
    for seg in segments:
        s_idx = max(0, int(round(seg.start_sec * 16000)))
        e_idx = min(audio_16k.size, int(round(seg.end_sec * 16000)))
        if e_idx <= s_idx + 1600:
            continue
        inputs.append({"array": audio_16k[s_idx:e_idx], "sampling_rate": 16000})
        valid_segs.append(seg)

    if not inputs:
        return []

    outputs = asr_pipe(inputs, batch_size=batch_size, return_timestamps=False)
    transcribed: list[SpeechSegment] = []
    for seg, out in zip(valid_segs, outputs, strict=True):
        txt = str(out.get("text", "")).strip() if isinstance(out, dict) else str(out).strip()
        transcribed.append(
            SpeechSegment(start_sec=seg.start_sec, end_sec=seg.end_sec, transcript=txt)
        )
    return transcribed


def _slice_and_save_clip(
    full_audio: Any,
    orig_sr: int,
    clip: AlignedClip,
    out_wav: Path,
    cfg: ExperimentConfig,
    edge_pad_sec: float = 0.06,
) -> PreparedSample | None:
    """Slice [start-pad, end+pad] from raw audio, preprocess (normalize -> trim), and validate."""
    s_idx = max(0, int(round((clip.start_sec - edge_pad_sec) * orig_sr)))
    e_idx = min(full_audio.size, int(round((clip.end_sec + edge_pad_sec) * orig_sr)))
    if e_idx <= s_idx:
        return None

    segment = full_audio[s_idx:e_idx]
    processed = preprocess_audio(segment, orig_sr=orig_sr, cfg=cfg.audio)
    metrics = analyze_audio(
        processed,
        sample_rate=cfg.audio.sample_rate,
        silence_threshold_db=cfg.audio.silence_threshold_db,
    )
    ds = cfg.dataset
    if metrics.duration_sec < ds.min_duration_sec or metrics.duration_sec > ds.max_duration_sec:
        return None
    if metrics.silence_ratio > ds.max_silence_ratio or metrics.clip_ratio > ds.max_clip_ratio:
        return None

    cps = len(clip.text) / metrics.duration_sec
    if cps < ds.min_chars_per_sec or cps > ds.max_chars_per_sec:
        return None

    save_audio(out_wav, processed, sample_rate=cfg.audio.sample_rate, subtype=cfg.audio.subtype)
    utt_id = out_wav.stem.split("_", 1)[1] if "_" in out_wav.stem else out_wav.stem
    return PreparedSample(
        utt_id=utt_id,
        speaker=clip.speaker,
        audio_rel_path=f"wavs/{out_wav.name}",
        text=clip.text,
        duration_sec=round(metrics.duration_sec, 4),
        chars_per_sec=round(cps, 3),
        lufs=round(metrics.lufs, 3) if metrics.lufs is not None else None,
        silence_ratio=round(metrics.silence_ratio, 4),
        clip_ratio=round(metrics.clip_ratio, 6),
    )


def run_root_alignment_pipeline(
    cfg: ExperimentConfig,
    *,
    base_prepared_hf_repo: str = "MichalSlowakiewicz/hsb-f5-prepared",
    output_dir: str | Path = "/content/work/prepared_v2",
    raw_cache_dir: str | Path = "/content/work/raw_root_cache",
    output_hf_repo: str | None = None,
    max_cer: float = 0.08,
    fuzzy_leak_threshold: float = 0.75,
    only_untouched: bool = False,
    private: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build v2 prepared dataset: frozen v1 val/test + clean base train + aligned <root> clips."""
    api = HfApi()
    root_items = list(
        api.list_repo_tree(cfg.dataset.hf_repo_id, repo_type="dataset", recursive=False)
    )
    root_files = {
        getattr(it, "path", ""): getattr(it, "size", 0)
        for it in root_items
        if type(it).__name__ == "RepoFile"
    }
    wav_stems = {Path(p).stem for p in root_files if p.lower().endswith(".wav")}
    txt_stems = {Path(p).stem for p in root_files if p.lower().endswith(".txt")}
    paired_stems = sorted(wav_stems & txt_stems)

    untouched_stems = {"Cyril 9", "Cyril 11", "Korla 10", "Korla 12"}
    if only_untouched:
        paired_stems = [s for s in paired_stems if s in untouched_stems]

    if dry_run:
        return {
            "dry_run": True,
            "source_hf_repo": cfg.dataset.hf_repo_id,
            "base_prepared_hf_repo": base_prepared_hf_repo,
            "output_hf_repo": output_hf_repo or cfg.dataset.target_hf_repo_id,
            "paired_root_stems": paired_stems,
            "max_cer": max_cer,
            "fuzzy_leak_threshold": fuzzy_leak_threshold,
            "min_duration_sec": cfg.dataset.min_duration_sec,
            "max_duration_sec": cfg.dataset.max_duration_sec,
            "min_chars_per_sec": cfg.dataset.min_chars_per_sec,
            "max_chars_per_sec": cfg.dataset.max_chars_per_sec,
        }

    out_root = Path(output_dir)
    if out_root.exists():
        shutil.rmtree(out_root)
    wavs_out = out_root / "wavs"
    wavs_out.mkdir(parents=True, exist_ok=True)

    base_dir = Path(raw_cache_dir) / "base_prepared"
    print(f"[align_root] Downloading base prepared dataset: {base_prepared_hf_repo}", flush=True)
    snapshot_download(
        repo_id=base_prepared_hf_repo,
        repo_type="dataset",
        local_dir=str(base_dir),
    )
    base_manifest = json.loads((base_dir / "splits_manifest.json").read_text(encoding="utf-8"))
    normalizer = get_normalizer(cfg.text.normalizer, lowercase=cfg.text.lowercase)

    def _copy_frozen_split(records: Sequence[dict[str, Any]]) -> list[PreparedSample]:
        copied: list[PreparedSample] = []
        for rec in records:
            src_wav = base_dir / rec["audio_rel_path"]
            dst_wav = out_root / rec["audio_rel_path"]
            dst_wav.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_wav, dst_wav)
            copied.append(
                PreparedSample(
                    utt_id=str(rec["utt_id"]),
                    speaker=str(rec["speaker"]),
                    audio_rel_path=str(rec["audio_rel_path"]),
                    text=str(rec["text"]),
                    duration_sec=float(rec["duration_sec"]),
                    chars_per_sec=float(rec["chars_per_sec"]),
                    lufs=rec.get("lufs"),
                    silence_ratio=float(rec["silence_ratio"]),
                    clip_ratio=float(rec["clip_ratio"]),
                )
            )
        return copied

    # Preserve v1 val (50) and test (80) 1:1 untouched for direct apple-to-apple benchmarking
    frozen_val = _copy_frozen_split(base_manifest["splits"]["val"])
    frozen_test = _copy_frozen_split(base_manifest["splits"]["test"])
    val_texts = [s.text for s in frozen_val]
    test_texts = [s.text for s in frozen_test]

    # Reprocess curated v1 train clips with normalize->trim and v2 min_duration_sec filter
    base_train_samples: list[PreparedSample] = []
    base_train_texts_raw: list[str] = []
    base_reproc_dropped: Counter[str] = Counter()
    for rec in base_manifest["splits"]["train"]:
        base_train_texts_raw.append(str(rec["text"]))
        src_wav = base_dir / rec["audio_rel_path"]
        audio, orig_sr = load_audio(src_wav, mono=True)
        processed = preprocess_audio(audio, orig_sr=orig_sr, cfg=cfg.audio)
        metrics = analyze_audio(
            processed,
            sample_rate=cfg.audio.sample_rate,
            silence_threshold_db=cfg.audio.silence_threshold_db,
        )
        if metrics.duration_sec < cfg.dataset.min_duration_sec:
            base_reproc_dropped["base_train_too_short"] += 1
            continue
        cleaned_text = normalizer.normalize(str(rec["text"]))
        cps = len(cleaned_text) / metrics.duration_sec if metrics.duration_sec > 0 else 0.0
        dst_wav = out_root / rec["audio_rel_path"]
        save_audio(
            dst_wav,
            processed,
            sample_rate=cfg.audio.sample_rate,
            subtype=cfg.audio.subtype,
        )
        base_train_samples.append(
            PreparedSample(
                utt_id=str(rec["utt_id"]),
                speaker=str(rec["speaker"]),
                audio_rel_path=str(rec["audio_rel_path"]),
                text=cleaned_text,
                duration_sec=round(metrics.duration_sec, 4),
                chars_per_sec=round(cps, 3),
                lufs=round(metrics.lufs, 3) if metrics.lufs is not None else None,
                silence_ratio=round(metrics.silence_ratio, 4),
                clip_ratio=round(metrics.clip_ratio, 6),
            )
        )

    asr_pipe = _load_whisper_asr_pipeline(cfg)
    raw_dir = Path(raw_cache_dir) / "root_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    per_file_stats: dict[str, Any] = {}
    new_root_samples: list[PreparedSample] = []
    total_rejections: Counter[str] = Counter(base_reproc_dropped)

    for stem in paired_stems:
        wav_name = f"{stem}.wav"
        txt_name = f"{stem}.txt"
        speaker = _speaker_from_root_filename(Path(wav_name))
        print(f"[align_root] Processing '{stem}' (speaker={speaker})...", flush=True)

        wav_local = Path(
            hf_hub_download(
                repo_id=cfg.dataset.hf_repo_id,
                repo_type="dataset",
                filename=wav_name,
                local_dir=str(raw_dir),
            )
        )
        txt_local = Path(
            hf_hub_download(
                repo_id=cfg.dataset.hf_repo_id,
                repo_type="dataset",
                filename=txt_name,
                local_dir=str(raw_dir),
            )
        )
        lines = [
            ln.strip()
            for ln in txt_local.read_text(encoding="utf-8", errors="replace").splitlines()
            if ln.strip()
        ]

        vad_raw = _run_silero_vad(wav_local)
        vad_merged = merge_vad_segments(
            vad_raw, max_gap_sec=0.45, max_merged_sec=cfg.dataset.max_duration_sec - 0.5
        )
        transcribed = _transcribe_vad_segments(wav_local, vad_merged, asr_pipe=asr_pipe)
        aligned_clips, align_rej = match_segments_to_lines(
            segments=transcribed,
            lines=lines,
            source_file=stem,
            speaker=speaker,
            normalizer=normalizer,
            max_cer=max_cer,
            min_duration_sec=cfg.dataset.min_duration_sec,
            max_duration_sec=cfg.dataset.max_duration_sec,
            min_cps=cfg.dataset.min_chars_per_sec,
            max_cps=cfg.dataset.max_chars_per_sec,
        )
        safe_clips, leak_stats = filter_anti_leakage(
            aligned_clips,
            val_texts=val_texts,
            test_texts=test_texts,
            base_train_texts=base_train_texts_raw + [s.text for s in new_root_samples],
            fuzzy_threshold=fuzzy_leak_threshold,
        )
        total_rejections.update(align_rej)
        total_rejections.update(leak_stats)

        full_audio, orig_sr = load_audio(wav_local, mono=True)
        slug = re.sub(r"[^a-z0-9]+", "", stem.lower())
        file_samples: list[PreparedSample] = []
        for idx, clip in enumerate(safe_clips, start=1):
            out_wav = wavs_out / f"{speaker}_root_{slug}_{idx:04d}.wav"
            sample = _slice_and_save_clip(full_audio, orig_sr, clip, out_wav, cfg)
            if sample is None:
                total_rejections["post_trim_filter_rejected"] += 1
                continue
            file_samples.append(sample)
            new_root_samples.append(sample)

        added_sec = sum(s.duration_sec for s in file_samples)
        per_file_stats[stem] = {
            "speaker": speaker,
            "script_lines": len(lines),
            "vad_segments_merged": len(vad_merged),
            "cer_aligned_candidates": len(aligned_clips),
            "accepted_after_antileak": len(file_samples),
            "added_duration_min": round(added_sec / 60.0, 2),
            "leak_stats": leak_stats,
        }
        print(
            f"[align_root]   {stem}: +{len(file_samples)} clips (+{added_sec / 60.0:.2f} min)",
            flush=True,
        )

    final_train = sorted(
        [*base_train_samples, *new_root_samples], key=lambda s: (s.speaker, s.utt_id)
    )
    assert_zero_leakage(
        final_train_texts=[s.text for s in final_train],
        val_texts=val_texts,
        test_texts=test_texts,
        fuzzy_threshold=fuzzy_leak_threshold,
    )

    splits = SplitResult(train=final_train, val=frozen_val, test=frozen_test)
    prep_report = export_f5_splits(
        splits=splits,
        output_dir=out_root,
        cfg=cfg,
        rejection_counts=dict(total_rejections),
    )

    spk_dur: Counter[str] = Counter()
    spk_cnt: Counter[str] = Counter()
    for s in final_train:
        spk_dur[s.speaker] += int(round(s.duration_sec))
        spk_cnt[s.speaker] += 1

    korla_cnt = spk_cnt.get("korla", 0)
    cyril_cnt = spk_cnt.get("cyril", 0)
    ratio_str = f"{korla_cnt / max(cyril_cnt, 1):.2f}:1"

    alignment_report = {
        "base_prepared_hf_repo": base_prepared_hf_repo,
        "output_hf_repo": output_hf_repo or cfg.dataset.target_hf_repo_id,
        "base_train_kept": len(base_train_samples),
        "new_root_clips_added": len(new_root_samples),
        "new_root_duration_min": round(sum(s.duration_sec for s in new_root_samples) / 60.0, 2),
        "final_train_clips": len(final_train),
        "final_train_duration_min": prep_report["splits"]["train"]["total_duration_min"],
        "final_train_speakers": prep_report["splits"]["train"]["speakers"],
        "korla_to_cyril_clip_ratio": ratio_str,
        "train_diacritic_counts": prep_report["splits"]["train"]["diacritic_counts"],
        "frozen_val_clips": len(frozen_val),
        "frozen_test_clips": len(frozen_test),
        "zero_leakage_verified": True,
        "rejection_counts": dict(total_rejections),
        "per_file": per_file_stats,
        "samples_preview": [asdict(s) for s in new_root_samples[:10]],
    }
    (out_root / "alignment_report.json").write_text(
        json.dumps(alignment_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    target_repo = output_hf_repo or cfg.dataset.target_hf_repo_id
    if target_repo:
        alignment_report["hf_dataset_url"] = push_prepared_dataset_to_hub(
            output_dir=out_root,
            repo_id=target_repo,
            private=private,
        )
    return alignment_report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for recovering aligned <root> utterances into a clean v2 HF dataset."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Align <root> Korla/nahrawanja-tts WAV+TXT pairs into leak-free v2 dataset."
    )
    parser.add_argument("--config", default="configs/hsb_v2_full.yaml")
    parser.add_argument(
        "--base-prepared-hf-repo", default="MichalSlowakiewicz/hsb-f5-prepared"
    )
    parser.add_argument("--output-dir", default="/content/work/prepared_v2")
    parser.add_argument("--raw-cache-dir", default="/content/work/raw_root_cache")
    parser.add_argument("--output-hf-repo", default=None)
    parser.add_argument("--max-cer", type=float, default=0.08)
    parser.add_argument("--fuzzy-leak-threshold", type=float, default=0.75)
    parser.add_argument("--only-untouched", action="store_true")
    parser.add_argument("--public", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    report = run_root_alignment_pipeline(
        cfg=cfg,
        base_prepared_hf_repo=args.base_prepared_hf_repo,
        output_dir=args.output_dir,
        raw_cache_dir=args.raw_cache_dir,
        output_hf_repo=args.output_hf_repo,
        max_cer=args.max_cer,
        fuzzy_leak_threshold=args.fuzzy_leak_threshold,
        only_untouched=args.only_untouched,
        private=not args.public,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
