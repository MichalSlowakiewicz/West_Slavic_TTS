"""Unit tests for deterministic hold-out splitting and F5-TTS data preparation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from wstts.config import load_config
from wstts.data.prepare_f5 import (
    PreparedSample,
    build_speaker_allow_patterns,
    prepare_dataset_pipeline,
    stratified_holdout_split,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _make_mock_samples() -> list[PreparedSample]:
    """Create 100 synthetic samples mimicking Korla (~86%) and Cyril (~14%) proportions."""
    samples: list[PreparedSample] = []
    # Put rare diacritics (ń, ř) in only a few specific samples to test coverage swap
    for i in range(86):
        dur = 1.5 + (i % 10) * 0.8
        extra = ""
        if i == 3:
            extra = " ń"
        if i == 7:
            extra = " ř"
        text = f"Dźěćo čita šulu w łódźi ó ž ć ě{extra}."
        samples.append(
            PreparedSample(
                utt_id=f"k{i:03d}",
                speaker="korla",
                audio_rel_path=f"wavs/korla_k{i:03d}.wav",
                text=text,
                duration_sec=dur,
                chars_per_sec=len(text) / dur,
                lufs=-23.0,
                silence_ratio=0.1,
                clip_ratio=0.0,
            )
        )
    for i in range(14):
        dur = 1.2 + (i % 5) * 1.1
        text = "Witajće do swěta dźensa."
        samples.append(
            PreparedSample(
                utt_id=f"c{i:03d}",
                speaker="cyril",
                audio_rel_path=f"wavs/cyril_c{i:03d}.wav",
                text=text,
                duration_sec=dur,
                chars_per_sec=len(text) / dur,
                lufs=-23.0,
                silence_ratio=0.1,
                clip_ratio=0.0,
            )
        )
    return samples


def test_speaker_allow_patterns_exclude_root_wavs() -> None:
    patterns = build_speaker_allow_patterns(["korla", "cyril"])
    assert "korla/*" in patterns
    assert "cyril/*" in patterns
    assert "*.wav" not in patterns
    assert "**/*.wav" not in patterns


def test_stratified_holdout_split_deterministic_disjoint_and_diacritics() -> None:
    samples = _make_mock_samples()
    diacritics = ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž")

    split_a = stratified_holdout_split(
        samples, val_size=10, test_size=20, seed=42, target_diacritics=diacritics
    )
    split_b = stratified_holdout_split(
        samples, val_size=10, test_size=20, seed=42, target_diacritics=diacritics
    )
    assert split_a == split_b

    train_ids = {(s.speaker, s.utt_id) for s in split_a.train}
    val_ids = {(s.speaker, s.utt_id) for s in split_a.val}
    test_ids = {(s.speaker, s.utt_id) for s in split_a.test}
    assert len(train_ids) == 70
    assert len(val_ids) == 10
    assert len(test_ids) == 20
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Both speakers present in val and test proportionally
    test_speakers = {s.speaker for s in split_a.test}
    assert test_speakers == {"korla", "cyril"}
    cyril_in_test = sum(1 for s in split_a.test if s.speaker == "cyril")
    assert 2 <= cyril_in_test <= 4

    # All 10 Upper Sorbian diacritics (including rare ń and ř) covered in hold-out test split
    test_corpus = " ".join(s.text.lower() for s in split_a.test)
    for ch in diacritics:
        assert ch in test_corpus, f"Missing diacritic '{ch}' in hold-out test split"


def test_stratified_split_max_samples_and_invalid_sizes() -> None:
    samples = _make_mock_samples()
    tiny = stratified_holdout_split(samples, val_size=4, test_size=4, seed=42, max_samples=20)
    assert len(tiny.train) == 12
    assert len(tiny.val) == 4
    assert len(tiny.test) == 4

    with pytest.raises(ValueError):
        stratified_holdout_split(samples[:5], val_size=3, test_size=3, seed=42)


def test_prepare_dataset_pipeline_end_to_end_synthetic(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "prepared"
    (raw_dir / "korla").mkdir(parents=True)
    (raw_dir / "cyril").mkdir(parents=True)

    sr = 48000
    t_good = np.linspace(0.0, 2.0, 2 * sr, endpoint=False, dtype=np.float32)
    good_wave = (0.2 * np.sin(2.0 * np.pi * 240.0 * t_good)).astype(np.float32)
    short_wave = (0.2 * np.sin(2.0 * np.pi * 240.0 * t_good[: sr // 4])).astype(np.float32)

    korla_lines: list[str] = []
    korla_sent = "Dźěćo čita knihu w šuli łódź řěč ń ó ž."
    for i in range(10):
        utt_id = f"k{i:02d}"
        sf.write(raw_dir / "korla" / f"{utt_id}.wav", good_wave, sr)
        korla_lines.append(f"{utt_id}|{korla_sent}|{korla_sent}")
    # Inject 2 bad utterances: too short and empty text
    sf.write(raw_dir / "korla" / "bad_short.wav", short_wave, sr)
    korla_lines.append("bad_short|Krótki.|Krótki.")
    sf.write(raw_dir / "korla" / "bad_empty.wav", good_wave, sr)
    korla_lines.append("bad_empty|   |   ")
    (raw_dir / "korla" / "metadata.csv").write_text("\n".join(korla_lines) + "\n", encoding="utf-8")

    cyril_lines: list[str] = []
    cyril_sent = "Witajće dźensa na zahrodźe w nalěću."
    for i in range(4):
        utt_id = f"c{i:02d}"
        sf.write(raw_dir / "cyril" / f"{utt_id}.wav", good_wave, sr)
        cyril_lines.append(f"{utt_id}|{cyril_sent}|{cyril_sent}")
    (raw_dir / "cyril" / "metadata.csv").write_text("\n".join(cyril_lines) + "\n", encoding="utf-8")

    cfg = load_config(CONFIG_DIR / "hsb_sanity.yaml")
    report = prepare_dataset_pipeline(cfg=cfg, output_dir=out_dir, source_dir=raw_dir)

    assert report["rejection_counts"]["duration_too_short"] == 1
    assert report["rejection_counts"]["empty_text"] == 1
    assert report["splits"]["train"]["count"] == 6
    assert report["splits"]["val"]["count"] == 4
    assert report["splits"]["test"]["count"] == 4

    # Verify exported F5-TTS metadata.csv and 24 kHz PCM_16 WAVs
    meta_lines = (out_dir / "metadata.csv").read_text(encoding="utf-8").splitlines()
    assert meta_lines[0] == "audio_file|text"
    assert len(meta_lines) == 7  # header + 6 train items

    first_wav = out_dir / meta_lines[1].split("|")[0]
    info = sf.info(str(first_wav))
    assert info.samplerate == 24000
    assert info.channels == 1
    assert info.subtype == "PCM_16"

    manifest = json.loads((out_dir / "splits_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["splits"]["test"]) == 4
