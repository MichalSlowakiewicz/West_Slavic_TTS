"""CPU-lightweight audio loading, resampling, loudness normalization, and quality checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import resample_poly

from wstts.config import AudioConfig

AudioArray = NDArray[np.float32]
_EPS = 1e-12


@dataclass(frozen=True)
class AudioQualityMetrics:
    """Acoustic quality summary for an audio clip."""

    sample_rate: int
    num_samples: int
    duration_sec: float
    peak_abs: float
    peak_dbfs: float
    rms_dbfs: float
    lufs: float | None
    clip_count: int
    clip_ratio: float
    silence_ratio: float
    leading_silence_sec: float
    trailing_silence_sec: float


def _amp_to_db(amp: float) -> float:
    return float(20.0 * math.log10(max(amp, _EPS)))


def _db_to_amp(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def to_mono(audio: NDArray[np.floating]) -> AudioArray:
    """Convert 1D or 2D (N, C) audio array to float32 mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return np.mean(arr, axis=1, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def load_audio(path: str | Path, mono: bool = True) -> tuple[AudioArray, int]:
    """Load an audio file as float32 samples and sample rate."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = to_mono(data) if mono else np.asarray(data, dtype=np.float32)
    return arr, int(sr)


def save_audio(
    path: str | Path,
    audio: NDArray[np.floating],
    sample_rate: int = 24000,
    subtype: str = "PCM_16",
) -> Path:
    """Save audio array to disk (default 24 kHz 16-bit PCM WAV), clipping safely to [-1, 1]."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    sf.write(str(out_path), arr, sample_rate, subtype=subtype)
    return out_path


def resample_audio(
    audio: NDArray[np.floating],
    orig_sr: int,
    target_sr: int = 24000,
) -> AudioArray:
    """Resample 1D mono audio using rational polyphase filtering."""
    arr = to_mono(audio)
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Sample rates must be positive: orig={orig_sr}, target={target_sr}")
    if orig_sr == target_sr or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    divisor = math.gcd(orig_sr, target_sr)
    up = target_sr // divisor
    down = orig_sr // divisor
    resampled = resample_poly(arr.astype(np.float64), up=up, down=down)
    return np.asarray(resampled, dtype=np.float32)


def measure_lufs(audio: NDArray[np.floating], sample_rate: int) -> float | None:
    """Measure integrated LUFS; returns None for digital silence or clips under 0.4s."""
    arr = to_mono(audio)
    if arr.size == 0 or sample_rate <= 0:
        return None
    min_samples = int(math.ceil(0.4 * sample_rate))
    if arr.size < min_samples:
        return None
    if float(np.max(np.abs(arr))) < 1e-8:
        return None
    meter = pyln.Meter(sample_rate)
    loudness = float(meter.integrated_loudness(arr.astype(np.float64)))
    if not math.isfinite(loudness):
        return None
    return loudness


def normalize_loudness(
    audio: NDArray[np.floating],
    sample_rate: int,
    target_lufs: float = -23.0,
    peak_limit_dbfs: float = -1.0,
) -> AudioArray:
    """Normalize integrated loudness to target_lufs with a linear peak ceiling."""
    arr = to_mono(audio)
    current_lufs = measure_lufs(arr, sample_rate)
    if current_lufs is None:
        return arr.astype(np.float32, copy=True)

    gain_db = target_lufs - current_lufs
    scaled = arr.astype(np.float64) * _db_to_amp(gain_db)

    peak = float(np.max(np.abs(scaled)))
    peak_ceiling = _db_to_amp(peak_limit_dbfs)
    if peak > peak_ceiling and peak > 0.0:
        scaled = scaled * (peak_ceiling / peak)

    return np.asarray(scaled, dtype=np.float32)


def detect_clipping(audio: NDArray[np.floating], threshold: float = 0.99) -> tuple[int, float]:
    """Count samples exceeding |threshold| and return (clip_count, clip_ratio)."""
    arr = to_mono(audio)
    if arr.size == 0:
        return 0, 0.0
    clipped = int(np.sum(np.abs(arr) >= threshold))
    return clipped, float(clipped / arr.size)


def _frame_rms_db(
    arr: AudioArray,
    sample_rate: int,
    frame_ms: float = 20.0,
) -> tuple[NDArray[np.float32], int]:
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    if arr.size == 0:
        return np.empty(0, dtype=np.float32), frame_len
    n_frames = int(math.ceil(arr.size / frame_len))
    padded_len = n_frames * frame_len
    padded = np.pad(arr, (0, padded_len - arr.size), mode="constant")
    frames = padded.reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + _EPS)
    rms_db = 20.0 * np.log10(rms)
    return rms_db.astype(np.float32), frame_len


def detect_silence(
    audio: NDArray[np.floating],
    sample_rate: int,
    threshold_db: float = -45.0,
    frame_ms: float = 20.0,
) -> tuple[float, float, float]:
    """Compute (silence_ratio, leading_silence_sec, trailing_silence_sec)."""
    arr = to_mono(audio)
    if arr.size == 0 or sample_rate <= 0:
        return 1.0, 0.0, 0.0

    rms_db, frame_len = _frame_rms_db(arr, sample_rate, frame_ms=frame_ms)
    silent_mask = rms_db < threshold_db
    silence_ratio = float(np.mean(silent_mask))

    active_indices = np.flatnonzero(~silent_mask)
    if active_indices.size == 0:
        total_sec = float(arr.size / sample_rate)
        return 1.0, total_sec, total_sec

    first_active = int(active_indices[0])
    last_active = int(active_indices[-1])
    leading_sec = float(min(first_active * frame_len, arr.size) / sample_rate)
    trailing_samples = max(0, arr.size - (last_active + 1) * frame_len)
    trailing_sec = float(trailing_samples / sample_rate)
    return silence_ratio, leading_sec, trailing_sec


def trim_silence(
    audio: NDArray[np.floating],
    sample_rate: int,
    threshold_db: float = -45.0,
    pad_ms: int = 80,
    frame_ms: float = 20.0,
) -> AudioArray:
    """Trim leading and trailing silence while retaining pad_ms of context on each edge."""
    arr = to_mono(audio)
    if arr.size == 0 or sample_rate <= 0:
        return arr

    rms_db, frame_len = _frame_rms_db(arr, sample_rate, frame_ms=frame_ms)
    active_indices = np.flatnonzero(rms_db >= threshold_db)
    if active_indices.size == 0:
        return arr

    pad_samples = int(round(sample_rate * pad_ms / 1000.0))
    start = max(0, int(active_indices[0]) * frame_len - pad_samples)
    end = min(arr.size, (int(active_indices[-1]) + 1) * frame_len + pad_samples)
    return arr[start:end].astype(np.float32, copy=True)


def analyze_audio(
    audio: NDArray[np.floating],
    sample_rate: int,
    silence_threshold_db: float = -45.0,
) -> AudioQualityMetrics:
    """Compute acoustic quality metrics for a clip."""
    arr = to_mono(audio)
    num_samples = int(arr.size)
    duration_sec = float(num_samples / sample_rate) if sample_rate > 0 else 0.0
    if num_samples == 0:
        return AudioQualityMetrics(
            sample_rate=sample_rate,
            num_samples=0,
            duration_sec=0.0,
            peak_abs=0.0,
            peak_dbfs=-120.0,
            rms_dbfs=-120.0,
            lufs=None,
            clip_count=0,
            clip_ratio=0.0,
            silence_ratio=1.0,
            leading_silence_sec=0.0,
            trailing_silence_sec=0.0,
        )

    peak_abs = float(np.max(np.abs(arr)))
    rms_amp = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    clip_count, clip_ratio = detect_clipping(arr)
    silence_ratio, leading_sec, trailing_sec = detect_silence(
        arr, sample_rate, threshold_db=silence_threshold_db
    )
    lufs = measure_lufs(arr, sample_rate)

    return AudioQualityMetrics(
        sample_rate=sample_rate,
        num_samples=num_samples,
        duration_sec=duration_sec,
        peak_abs=peak_abs,
        peak_dbfs=_amp_to_db(peak_abs),
        rms_dbfs=_amp_to_db(rms_amp),
        lufs=lufs,
        clip_count=clip_count,
        clip_ratio=clip_ratio,
        silence_ratio=silence_ratio,
        leading_silence_sec=leading_sec,
        trailing_silence_sec=trailing_sec,
    )


def preprocess_audio(
    audio: NDArray[np.floating],
    orig_sr: int,
    cfg: AudioConfig,
) -> AudioArray:
    """Apply mono downmix, resampling, optional silence trim, and loudness normalization."""
    arr = to_mono(audio)
    arr = resample_audio(arr, orig_sr=orig_sr, target_sr=cfg.sample_rate)
    if cfg.trim_silence:
        arr = trim_silence(
            arr,
            sample_rate=cfg.sample_rate,
            threshold_db=cfg.silence_threshold_db,
            pad_ms=cfg.silence_pad_ms,
        )
    arr = normalize_loudness(
        arr,
        sample_rate=cfg.sample_rate,
        target_lufs=cfg.target_lufs,
        peak_limit_dbfs=cfg.peak_limit_dbfs,
    )
    return arr
