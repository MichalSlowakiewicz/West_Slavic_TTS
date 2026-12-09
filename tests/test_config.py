"""Tests for configuration loading and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from wstts.config import DatasetConfig, load_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_load_hsb_pilot_config() -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    assert cfg.text.language == "hsb"
    assert cfg.text.normalizer == "hsb"
    assert cfg.dataset.hf_repo_id == "Korla/nahrawanja-tts"
    assert cfg.dataset.speakers == ["korla", "cyril"]
    assert cfg.training.gpu_target == "L4"
    assert cfg.training.precision == "bf16"
    assert cfg.training.batch_size_type == "frame"
    assert cfg.training.batch_size_per_gpu == 3200
    assert cfg.audio.sample_rate == 24000
    assert cfg.audio.channels == 1
    assert cfg.audio.subtype == "PCM_16"
    assert "ź" in cfg.text.target_diacritics
    assert len(cfg.text.target_diacritics) == 10


def test_load_hsb_sanity_and_szl_configs() -> None:
    sanity = load_config(CONFIG_DIR / "hsb_sanity.yaml")
    assert sanity.training.max_samples == 20
    assert sanity.training.wandb_enabled is False
    assert sanity.training.max_steps is not None
    assert sanity.training.use_ema_after_updates > sanity.training.max_steps

    szl = load_config(CONFIG_DIR / "szl_flagship.yaml")
    assert szl.text.language == "szl"
    assert szl.text.normalizer == "szl"
    for ch in ("ã", "ŏ", "ō", "ô", "õ"):
        assert ch in szl.text.target_diacritics
        assert ch in szl.text.diacritic_init_map


def test_dataset_config_rejects_inverted_ranges() -> None:
    with pytest.raises(ValidationError):
        DatasetConfig(hf_repo_id="x/y", min_duration_sec=10.0, max_duration_sec=5.0)
    with pytest.raises(ValidationError):
        DatasetConfig(hf_repo_id="x/y", min_chars_per_sec=20.0, max_chars_per_sec=10.0)


def test_load_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_hsb_v2_full_config() -> None:
    cfg = load_config(CONFIG_DIR / "hsb_v2_full.yaml")
    assert cfg.experiment_name == "hsb_v2_full_f5_l4"
    assert cfg.dataset.target_hf_repo_id == "MichalSlowakiewicz/hsb-f5-prepared-v2"
    assert cfg.dataset.min_duration_sec == 1.5
    assert cfg.dataset.min_chars_per_sec == 7.0
    assert cfg.dataset.max_chars_per_sec == 22.0
    assert cfg.model.checkpoint_hf_repo == "MichalSlowakiewicz/hsb-f5-v2"
    assert cfg.training.batch_size_per_gpu == 6400
    assert cfg.training.grad_accumulation_steps == 2
    assert cfg.training.learning_rate == pytest.approx(4e-5)
    assert cfg.training.keep_last_n == 8
    assert cfg.training.export_lightweight_safetensors is True
    for ch in ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž"):
        assert ch in cfg.text.force_reinit_tokens
        assert ch.upper() in cfg.text.force_reinit_tokens
