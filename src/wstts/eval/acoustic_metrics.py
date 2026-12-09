"""Acoustic quality evaluation: UTMOS naturalness, WavLM speaker similarity, and RTF."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from wstts.config import ExperimentConfig, load_config
from wstts.data.audio_utils import load_audio, resample_audio


@dataclass(frozen=True)
class UtteranceAcousticResult:
    """Acoustic evaluation metrics for a single synthesized utterance."""

    utt_id: str
    speaker: str
    ref_audio_path: str
    synth_audio_path: str
    synth_duration_sec: float
    utmos: float | None
    speaker_similarity: float | None
    rtf: float | None


def cosine_similarity(
    vec_a: NDArray[np.floating],
    vec_b: NDArray[np.floating],
) -> float:
    """Compute cosine similarity in [-1, 1] between two 1D speaker embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float64).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Incompatible embedding shapes: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(-1.0, min(1.0, sim))


def compute_rtf(inference_time_sec: float, audio_duration_sec: float) -> float:
    """Compute Real-Time Factor = inference_time / audio_duration (< 1.0 is faster)."""
    if inference_time_sec < 0.0:
        raise ValueError(f"inference_time_sec must be non-negative, got {inference_time_sec}")
    if audio_duration_sec <= 0.0:
        raise ValueError(f"audio_duration_sec must be positive, got {audio_duration_sec}")
    return float(inference_time_sec / audio_duration_sec)


def _metric_summary(values: Sequence[float | None]) -> dict[str, float | None]:
    valid = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not valid:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    std = float(statistics.stdev(valid)) if len(valid) > 1 else 0.0
    return {
        "count": len(valid),
        "mean": round(float(statistics.mean(valid)), 4),
        "median": round(float(statistics.median(valid)), 4),
        "std": round(std, 4),
        "min": round(min(valid), 4),
        "max": round(max(valid), 4),
    }


def aggregate_acoustic_metrics(
    records: Sequence[UtteranceAcousticResult],
) -> dict[str, Any]:
    """Aggregate corpus-level summary statistics for UTMOS, Speaker Similarity, and RTF."""
    return {
        "utterance_count": len(records),
        "utmos": _metric_summary([r.utmos for r in records]),
        "speaker_similarity": _metric_summary([r.speaker_similarity for r in records]),
        "rtf": _metric_summary([r.rtf for r in records]),
        "utterances": [asdict(r) for r in records],
    }


class AcousticMetricsEvaluator:
    """GPU/CPU evaluator for UTMOS (1-5 MOS) and WavLM speaker verification cosine similarity."""

    def __init__(
        self,
        speaker_encoder_model: str = "microsoft/wavlm-base-plus-sv",
        enable_utmos: bool = True,
        enable_speaker_sim: bool = True,
        device: str | None = None,
    ) -> None:
        self.speaker_encoder_model = speaker_encoder_model
        self.enable_utmos = enable_utmos
        self.enable_speaker_sim = enable_speaker_sim
        self.device = device
        self._resolved_device: str | None = None
        self._utmos_model: Any = None
        self._spk_extractor: Any = None
        self._spk_model: Any = None

    def _get_device(self) -> str:
        if self._resolved_device is None:
            import torch

            self._resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        return self._resolved_device

    def _load_utmos(self) -> Any:
        if self._utmos_model is None:
            import torch

            self._utmos_model = torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0",
                "utmos22_strong",
                trust_repo=True,
            )
            self._utmos_model.to(self._get_device())
            self._utmos_model.eval()
        return self._utmos_model

    def _load_speaker_encoder(self) -> tuple[Any, Any]:
        if self._spk_model is None or self._spk_extractor is None:
            from transformers import AutoFeatureExtractor, AutoModelForAudioXVector

            self._spk_extractor = AutoFeatureExtractor.from_pretrained(self.speaker_encoder_model)
            self._spk_model = AutoModelForAudioXVector.from_pretrained(self.speaker_encoder_model)
            self._spk_model.to(self._get_device())
            self._spk_model.eval()
        return self._spk_extractor, self._spk_model

    def score_utmos(self, audio_path: str | Path) -> float | None:
        """Predict UTMOS naturalness score (1-5) for a WAV clip (graceful None on hub error)."""
        if not self.enable_utmos:
            return None
        import torch

        audio, sr = load_audio(audio_path, mono=True)
        audio_16k = resample_audio(audio, orig_sr=sr, target_sr=16000)
        if audio_16k.size == 0:
            return None
        try:
            model = self._load_utmos()
            wav_tensor = torch.from_numpy(audio_16k).unsqueeze(0).to(self._get_device())
            with torch.no_grad():
                score = model(wav_tensor, 16000)
            return round(float(score.squeeze().item()), 4)
        except Exception as exc:
            print(f"[acoustic_metrics] Warning: UTMOS unavailable ({exc}); skipping.", flush=True)
            self.enable_utmos = False
            return None

    def extract_speaker_embedding(self, audio_path: str | Path) -> NDArray[np.float32]:
        """Extract L2-normalized WavLM speaker embedding from a WAV clip."""
        import torch

        audio, sr = load_audio(audio_path, mono=True)
        audio_16k = resample_audio(audio, orig_sr=sr, target_sr=16000)
        extractor, model = self._load_speaker_encoder()
        inputs = extractor(
            audio_16k,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self._get_device()) for k, v in inputs.items()}
        with torch.no_grad():
            emb = model(**inputs).embeddings
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return np.asarray(emb.squeeze(0).detach().cpu().numpy(), dtype=np.float32)

    def score_speaker_similarity(
        self,
        ref_audio_path: str | Path,
        synth_audio_path: str | Path,
    ) -> float | None:
        """Compute cosine similarity between reference and synthesized speaker embeddings."""
        if not self.enable_speaker_sim:
            return None
        ref_emb = self.extract_speaker_embedding(ref_audio_path)
        synth_emb = self.extract_speaker_embedding(synth_audio_path)
        return round(cosine_similarity(ref_emb, synth_emb), 4)


def run_acoustic_eval(
    cfg: ExperimentConfig,
    manifest_path: str | Path,
    prepared_dir: str | Path,
    synth_dir: str | Path,
    timings_json: str | Path | None = None,
    split_name: str = "test",
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate UTMOS, WavLM speaker similarity, and RTF across synthesized hold-out WAVs."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    split_records = manifest["splits"][split_name]
    prep_root = Path(prepared_dir)
    synth_root = Path(synth_dir)

    timings: dict[str, float] = {}
    if timings_json is not None and Path(timings_json).is_file():
        raw_timings = json.loads(Path(timings_json).read_text(encoding="utf-8"))
        timings = {str(k): float(v) for k, v in raw_timings.items()}

    evaluator = AcousticMetricsEvaluator(
        speaker_encoder_model=cfg.eval.speaker_encoder_model,
        device=device,
    )

    results: list[UtteranceAcousticResult] = []
    for rec in split_records:
        speaker = rec["speaker"]
        utt_id = rec["utt_id"]
        ref_wav = prep_root / rec["audio_rel_path"]
        candidates = [
            synth_root / f"{speaker}_{utt_id}.wav",
            synth_root / f"{utt_id}.wav",
            synth_root / Path(rec["audio_rel_path"]).name,
        ]
        synth_wav = next((p for p in candidates if p.is_file()), None)
        if synth_wav is None or not ref_wav.is_file():
            continue

        synth_audio, synth_sr = load_audio(synth_wav, mono=True)
        duration_sec = float(synth_audio.size / synth_sr) if synth_sr > 0 else 0.0
        utmos_score = evaluator.score_utmos(synth_wav)
        spk_sim = evaluator.score_speaker_similarity(ref_wav, synth_wav)

        infer_sec = timings.get(f"{speaker}_{utt_id}")
        if infer_sec is None:
            infer_sec = timings.get(utt_id)
        rtf = (
            round(compute_rtf(infer_sec, duration_sec), 4)
            if infer_sec is not None and duration_sec > 0.0
            else None
        )

        results.append(
            UtteranceAcousticResult(
                utt_id=utt_id,
                speaker=speaker,
                ref_audio_path=str(ref_wav),
                synth_audio_path=str(synth_wav),
                synth_duration_sec=round(duration_sec, 4),
                utmos=utmos_score,
                speaker_similarity=spk_sim,
                rtf=rtf,
            )
        )

    summary = aggregate_acoustic_metrics(results)
    summary["speaker_encoder_model"] = cfg.eval.speaker_encoder_model
    summary["split"] = split_name
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for acoustic evaluation (UTMOS, WavLM Speaker Similarity, RTF)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Compute UTMOS, WavLM speaker similarity, and RTF on synthesized TTS clips."
    )
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML")
    parser.add_argument("--manifest", required=True, help="Path to splits_manifest.json")
    parser.add_argument("--prepared-dir", required=True, help="Prepared dataset dir with GT WAVs")
    parser.add_argument("--synth-dir", required=True, help="Directory with synthesized WAV clips")
    parser.add_argument("--timings-json", default=None, help="Optional JSON mapping id -> sec")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True, help="Output JSON metrics path")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    summary = run_acoustic_eval(
        cfg=cfg,
        manifest_path=args.manifest,
        prepared_dir=args.prepared_dir,
        synth_dir=args.synth_dir,
        timings_json=args.timings_json,
        split_name=args.split,
        device=args.device,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "utterance_count": summary["utterance_count"],
                "utmos": summary["utmos"],
                "speaker_similarity": summary["speaker_similarity"],
                "rtf": summary["rtf"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
