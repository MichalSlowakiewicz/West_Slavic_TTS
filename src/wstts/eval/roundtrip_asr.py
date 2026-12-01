"""Round-trip ASR intelligibility evaluation (WER, CER, and aligned Diacritic Error Rate)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from wstts.config import ExperimentConfig, load_config
from wstts.data.audio_utils import load_audio, resample_audio
from wstts.text import TextNormalizer, get_normalizer

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class DiacriticBreakdown:
    """Alignment-based error statistics for target diacritics."""

    ref_total: int
    correct: int
    errors: int
    false_insertions: int
    error_rate: float | None
    per_diacritic: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class UtteranceASRResult:
    """Round-trip ASR metrics for a single utterance."""

    utt_id: str
    speaker: str
    ref_text: str
    hyp_text: str
    ref_norm: str
    hyp_norm: str
    wer: float
    cer: float
    diacritic_error_rate: float | None
    diacritic_ref_count: int
    diacritic_errors: int


def normalize_for_asr_eval(text: str, normalizer: TextNormalizer) -> str:
    """Normalize text for fair ASR scoring: NFC, lowercase, strip punctuation, collapse space."""
    cleaned = normalizer.normalize(text).lower()
    cleaned = _PUNCT_STRIP_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("_", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance between two token sequences."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # match / substitution
            )
        prev, curr = curr, prev
    return prev[m]


def _align_sequences(
    ref: Sequence[str],
    hyp: Sequence[str],
) -> list[tuple[str, str | None, str | None]]:
    """Backtrace minimum-edit-distance alignment yielding (op, ref_tok, hyp_tok)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j - 1] + cost,
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )

    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                op = "eq" if cost == 0 else "sub"
                ops.append((op, ref[i - 1], hyp[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1

    ops.reverse()
    return ops


def compute_wer(ref: str, hyp: str) -> tuple[float, int, int]:
    """Compute Word Error Rate and return (wer, word_edits, ref_word_count)."""
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words:
        return (0.0 if not hyp_words else 1.0), len(hyp_words), 0
    edits = _levenshtein_distance(ref_words, hyp_words)
    return float(edits / len(ref_words)), edits, len(ref_words)


def compute_cer(ref: str, hyp: str) -> tuple[float, int, int]:
    """Compute Character Error Rate and return (cer, char_edits, ref_char_count)."""
    ref_chars = list(ref)
    hyp_chars = list(hyp)
    if not ref_chars:
        return (0.0 if not hyp_chars else 1.0), len(hyp_chars), 0
    edits = _levenshtein_distance(ref_chars, hyp_chars)
    return float(edits / len(ref_chars)), edits, len(ref_chars)


def compute_diacritic_error_rate(
    ref: str,
    hyp: str,
    target_diacritics: Sequence[str],
) -> DiacriticBreakdown:
    """Compute alignment-based Diacritic Error Rate across target diacritics.

    For every character position in `ref` that contains a target diacritic:
      - exact match (`eq`) counts as `correct`,
      - substitution (e.g. `č -> c`) or deletion counts as an error.
    Spurious insertions of a target diacritic in `hyp` are tracked in `false_insertions`.
    """
    target_lower = [d.lower() for d in target_diacritics]
    target_set = set(target_lower)
    per_char: dict[str, dict[str, int]] = {
        d: {"ref_count": 0, "correct": 0, "errors": 0, "false_insertions": 0}
        for d in target_lower
    }

    ops = _align_sequences(list(ref.lower()), list(hyp.lower()))
    for op, r_ch, h_ch in ops:
        if r_ch is not None and r_ch in target_set:
            per_char[r_ch]["ref_count"] += 1
            if op == "eq":
                per_char[r_ch]["correct"] += 1
            else:
                per_char[r_ch]["errors"] += 1
        elif op == "ins" and h_ch is not None and h_ch in target_set:
            per_char[h_ch]["false_insertions"] += 1

    ref_total = sum(v["ref_count"] for v in per_char.values())
    correct_total = sum(v["correct"] for v in per_char.values())
    errors_total = sum(v["errors"] for v in per_char.values())
    false_ins_total = sum(v["false_insertions"] for v in per_char.values())
    der = float(errors_total / ref_total) if ref_total > 0 else None

    formatted_per_char: dict[str, dict[str, Any]] = {}
    for ch, stats in per_char.items():
        ch_rate = float(stats["errors"] / stats["ref_count"]) if stats["ref_count"] > 0 else None
        formatted_per_char[ch] = {
            **stats,
            "error_rate": round(ch_rate, 4) if ch_rate is not None else None,
        }

    return DiacriticBreakdown(
        ref_total=ref_total,
        correct=correct_total,
        errors=errors_total,
        false_insertions=false_ins_total,
        error_rate=round(der, 4) if der is not None else None,
        per_diacritic=formatted_per_char,
    )


def evaluate_transcript_pairs(
    items: Sequence[dict[str, str]],
    normalizer: TextNormalizer,
    target_diacritics: Sequence[str],
) -> dict[str, Any]:
    """Score a batch of `{utt_id, speaker, ref_text, hyp_text}` records."""
    total_word_edits = 0
    total_ref_words = 0
    total_char_edits = 0
    total_ref_chars = 0
    agg_dia_ref = 0
    agg_dia_correct = 0
    agg_dia_errors = 0
    agg_dia_ins = 0

    target_lower = [d.lower() for d in target_diacritics]
    per_char_totals: dict[str, dict[str, int]] = {
        d: {"ref_count": 0, "correct": 0, "errors": 0, "false_insertions": 0}
        for d in target_lower
    }
    utterances: list[UtteranceASRResult] = []

    for item in items:
        ref_raw = item["ref_text"]
        hyp_raw = item["hyp_text"]
        ref_norm = normalize_for_asr_eval(ref_raw, normalizer)
        hyp_norm = normalize_for_asr_eval(hyp_raw, normalizer)

        wer, w_edits, w_ref = compute_wer(ref_norm, hyp_norm)
        cer, c_edits, c_ref = compute_cer(ref_norm, hyp_norm)
        dia = compute_diacritic_error_rate(ref_norm, hyp_norm, target_diacritics)

        total_word_edits += w_edits
        total_ref_words += w_ref
        total_char_edits += c_edits
        total_ref_chars += c_ref
        agg_dia_ref += dia.ref_total
        agg_dia_correct += dia.correct
        agg_dia_errors += dia.errors
        agg_dia_ins += dia.false_insertions

        for ch, stats in dia.per_diacritic.items():
            per_char_totals[ch]["ref_count"] += int(stats["ref_count"])
            per_char_totals[ch]["correct"] += int(stats["correct"])
            per_char_totals[ch]["errors"] += int(stats["errors"])
            per_char_totals[ch]["false_insertions"] += int(stats["false_insertions"])

        utterances.append(
            UtteranceASRResult(
                utt_id=item["utt_id"],
                speaker=item.get("speaker", "unknown"),
                ref_text=ref_raw,
                hyp_text=hyp_raw,
                ref_norm=ref_norm,
                hyp_norm=hyp_norm,
                wer=round(wer, 4),
                cer=round(cer, 4),
                diacritic_error_rate=dia.error_rate,
                diacritic_ref_count=dia.ref_total,
                diacritic_errors=dia.errors,
            )
        )

    corpus_wer = float(total_word_edits / total_ref_words) if total_ref_words > 0 else 0.0
    corpus_cer = float(total_char_edits / total_ref_chars) if total_ref_chars > 0 else 0.0
    corpus_der = float(agg_dia_errors / agg_dia_ref) if agg_dia_ref > 0 else None

    per_diacritic_summary: dict[str, dict[str, Any]] = {}
    for ch, stats in per_char_totals.items():
        rate = float(stats["errors"] / stats["ref_count"]) if stats["ref_count"] > 0 else None
        per_diacritic_summary[ch] = {
            **stats,
            "error_rate": round(rate, 4) if rate is not None else None,
        }

    return {
        "utterance_count": len(utterances),
        "corpus_wer": round(corpus_wer, 4),
        "corpus_cer": round(corpus_cer, 4),
        "corpus_diacritic_error_rate": round(corpus_der, 4) if corpus_der is not None else None,
        "diacritic_ref_total": agg_dia_ref,
        "diacritic_correct": agg_dia_correct,
        "diacritic_errors": agg_dia_errors,
        "diacritic_false_insertions": agg_dia_ins,
        "per_diacritic": per_diacritic_summary,
        "utterances": [asdict(u) for u in utterances],
    }


class WhisperRoundTripEvaluator:
    """Hugging Face Whisper ASR wrapper with primary + fallback model loading."""

    def __init__(
        self,
        primary_model_id: str,
        fallback_model_id: str | None = None,
        device: str | None = None,
    ) -> None:
        self.primary_model_id = primary_model_id
        self.fallback_model_id = fallback_model_id
        self.device = device
        self.loaded_model_id: str | None = None
        self._pipe: Any = None

    def load(self) -> str:
        """Lazily load Whisper ASR pipeline on CUDA if available (else CPU)."""
        import torch
        from transformers import pipeline

        resolved_device = self.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if resolved_device.startswith("cuda") else torch.float32

        candidates = [self.primary_model_id]
        if self.fallback_model_id:
            candidates.append(self.fallback_model_id)

        last_err: Exception | None = None
        for model_id in candidates:
            try:
                self._pipe = pipeline(
                    task="automatic-speech-recognition",
                    model=model_id,
                    device=resolved_device,
                    torch_dtype=dtype,
                )
                self.loaded_model_id = model_id
                return model_id
            except Exception as exc:
                last_err = exc
        raise RuntimeError(
            f"Failed to load ASR model(s): {candidates}"
        ) from last_err

    def transcribe_file(self, audio_path: str | Path) -> str:
        """Transcribe a WAV file after resampling to Whisper's 16 kHz mono input."""
        if self._pipe is None:
            self.load()
        audio, sr = load_audio(audio_path, mono=True)
        audio_16k = resample_audio(audio, orig_sr=sr, target_sr=16000)
        result = self._pipe({"array": audio_16k, "sampling_rate": 16000})
        return str(result.get("text", "")).strip()


def run_roundtrip_asr_eval(
    cfg: ExperimentConfig,
    manifest_path: str | Path,
    synth_dir: str | Path,
    split_name: str = "test",
    device: str | None = None,
) -> dict[str, Any]:
    """Run Whisper round-trip ASR over synthesized hold-out test WAVs."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    split_records = manifest["splits"][split_name]
    synth_root = Path(synth_dir)

    evaluator = WhisperRoundTripEvaluator(
        primary_model_id=cfg.eval.asr_model_id,
        fallback_model_id=cfg.eval.asr_fallback_model_id,
        device=device,
    )
    loaded_model = evaluator.load()

    pairs: list[dict[str, str]] = []
    missing_synth: list[str] = []
    for rec in split_records:
        speaker = rec["speaker"]
        utt_id = rec["utt_id"]
        candidates = [
            synth_root / f"{speaker}_{utt_id}.wav",
            synth_root / f"{utt_id}.wav",
            synth_root / Path(rec["audio_rel_path"]).name,
        ]
        wav_path = next((p for p in candidates if p.is_file()), None)
        if wav_path is None:
            missing_synth.append(f"{speaker}_{utt_id}")
            continue
        hyp_text = evaluator.transcribe_file(wav_path)
        pairs.append(
            {
                "utt_id": utt_id,
                "speaker": speaker,
                "ref_text": rec["text"],
                "hyp_text": hyp_text,
            }
        )

    normalizer = get_normalizer(cfg.text.normalizer)
    results = evaluate_transcript_pairs(
        items=pairs,
        normalizer=normalizer,
        target_diacritics=cfg.text.target_diacritics,
    )
    results["asr_model_id"] = loaded_model
    results["split"] = split_name
    results["missing_synth_count"] = len(missing_synth)
    results["missing_synth_sample"] = missing_synth[:10]
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for round-trip ASR evaluation."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Evaluate synthesized TTS audio via round-trip Whisper ASR."
    )
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML")
    parser.add_argument("--manifest", required=True, help="Path to splits_manifest.json")
    parser.add_argument("--synth-dir", required=True, help="Directory with synthesized WAV clips")
    parser.add_argument("--split", default="test", help="Split name in manifest (default: test)")
    parser.add_argument("--device", default=None, help="Optional torch device override")
    parser.add_argument("--output", required=True, help="Output JSON results path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    results = run_roundtrip_asr_eval(
        cfg=cfg,
        manifest_path=args.manifest,
        synth_dir=args.synth_dir,
        split_name=args.split,
        device=args.device,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "asr_model_id": results["asr_model_id"],
                "utterance_count": results["utterance_count"],
                "corpus_wer": results["corpus_wer"],
                "corpus_cer": results["corpus_cer"],
                "corpus_diacritic_error_rate": results["corpus_diacritic_error_rate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
