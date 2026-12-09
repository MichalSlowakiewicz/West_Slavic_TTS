"""Tests for CPU audio utilities using synthetic in-memory waveforms."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wstts.config import AudioConfig
from wstts.data.audio_utils import (
    analyze_audio,
    detect_clipping,
    detect_silence,
    load_audio,
    measure_lufs,
    normalize_loudness,
    preprocess_audio,
    resample_audio,
    save_audio,
    to_mono,
    trim_silence,
)


def _make_synthetic_speech_like_stereo(
    sr: int = 48000,
    active_sec: float = 1.4,
    lead_sil_sec: float = 0.3,
    trail_sil_sec: float = 0.3,
) -> np.ndarray:
    """Create a 2-second 48 kHz stereo waveform with leading/trailing silence."""
    t = np.linspace(0.0, active_sec, int(sr * active_sec), endpoint=False, dtype=np.float32)
    tone = (
        0.22 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 880.0 * t)
    ).astype(np.float32)
    lead = np.zeros(int(sr * lead_sil_sec), dtype=np.float32)
    trail = np.zeros(int(sr * trail_sil_sec), dtype=np.float32)
    mono = np.concatenate([lead, tone, trail])
    return np.stack([mono, mono * 0.9], axis=1).astype(np.float32)


def test_to_mono_and_resample_exact_length() -> None:
    stereo = _make_synthetic_speech_like_stereo(sr=48000)
    assert stereo.shape == (96000, 2)

    mono = to_mono(stereo)
    assert mono.ndim == 1
    assert mono.shape == (96000,)

    resampled = resample_audio(mono, orig_sr=48000, target_sr=24000)
    assert resampled.dtype == np.float32
    assert resampled.shape == (48000,)


def test_loudness_normalization_and_peak_limit() -> None:
    stereo = _make_synthetic_speech_like_stereo(sr=24000)
    mono = to_mono(stereo)
    normed = normalize_loudness(mono, sample_rate=24000, target_lufs=-23.0, peak_limit_dbfs=-1.0)
    lufs = measure_lufs(normed, sample_rate=24000)
    assert lufs is not None
    assert abs(lufs - (-23.0)) < 0.6

    peak_dbfs = 20.0 * np.log10(np.max(np.abs(normed)))
    assert peak_dbfs <= -1.0 + 1e-4


def test_silent_and_short_audio_edge_cases() -> None:
    silence = np.zeros(24000, dtype=np.float32)
    assert measure_lufs(silence, 24000) is None
    assert np.allclose(normalize_loudness(silence, 24000), 0.0)

    short = 0.2 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0, 0.1, 2400, endpoint=False))
    assert measure_lufs(short.astype(np.float32), 24000) is None


def test_clipping_and_silence_trim() -> None:
    sr = 24000
    stereo = _make_synthetic_speech_like_stereo(
        sr=sr, active_sec=1.2, lead_sil_sec=0.4, trail_sil_sec=0.4
    )
    mono = to_mono(stereo)

    sil_ratio, lead_sec, trail_sec = detect_silence(mono, sr, threshold_db=-45.0)
    assert 0.3 < sil_ratio < 0.5
    assert lead_sec >= 0.35
    assert trail_sec >= 0.35

    trimmed = trim_silence(mono, sr, threshold_db=-45.0, pad_ms=80)
    assert trimmed.size < mono.size
    _, new_lead, new_trail = detect_silence(trimmed, sr, threshold_db=-45.0)
    assert new_lead <= 0.12
    assert new_trail <= 0.12

    clipped_wave = mono.copy()
    clipped_wave[:100] = 1.0
    clip_count, clip_ratio = detect_clipping(clipped_wave, threshold=0.99)
    assert clip_count == 100
    assert clip_ratio > 0.0


def test_preprocess_and_pcm16_roundtrip(tmp_path: Path) -> None:
    cfg = AudioConfig()
    stereo_48k = _make_synthetic_speech_like_stereo(sr=48000)
    processed = preprocess_audio(stereo_48k, orig_sr=48000, cfg=cfg)
    metrics = analyze_audio(processed, sample_rate=cfg.sample_rate)

    assert metrics.sample_rate == 24000
    assert metrics.lufs is not None
    assert abs(metrics.lufs - (-23.0)) < 0.8
    assert metrics.clip_count == 0

    wav_path = save_audio(
        tmp_path / "sample.wav", processed, sample_rate=cfg.sample_rate, subtype="PCM_16"
    )
    loaded, loaded_sr = load_audio(wav_path, mono=True)
    assert loaded_sr == 24000
    assert loaded.shape == processed.shape
    assert np.allclose(loaded, processed, atol=1e-4)


def test_preprocess_normalizes_loudness_before_trim_silence() -> None:
    # A very quiet speech-like clip (~-52 dBFS, below -45 dB trim threshold) with silence edges:
    # if trim ran BEFORE normalize, speech would stay silent/untrimmed or get clipped;
    # normalizing FIRST lifts speech to ~-23 LUFS so trim keeps speech and drops edges.
    sr = 24000
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    quiet_speech = (0.0025 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    silence = np.zeros(int(0.5 * sr), dtype=np.float32)
    wave = np.concatenate([silence, quiet_speech, silence])

    cfg = AudioConfig(trim_silence=True, silence_threshold_db=-45.0, silence_pad_ms=80)
    processed = preprocess_audio(wave, orig_sr=sr, cfg=cfg)
    # Edges (0.5s + 0.5s = 1.0s) should be trimmed down to ~0.16s padding -> ~1.16s total
    assert processed.size < int(1.3 * sr)
    _, lead_sec, trail_sec = detect_silence(processed, sr, threshold_db=-45.0)
    assert lead_sec <= 0.12
    assert trail_sec <= 0.12
