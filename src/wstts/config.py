"""Typed configuration schemas and YAML loader for West-Slavic TTS experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

LanguageCode = Literal["hsb", "szl"]


class DatasetConfig(BaseModel):
    """Dataset source, splitting, and quality filtering parameters."""

    hf_repo_id: str
    speakers: list[str] = Field(default_factory=list)
    target_hf_repo_id: str | None = None
    val_size: int = Field(default=50, ge=0)
    test_size: int = Field(default=80, ge=0)
    seed: int = 42
    min_duration_sec: float = Field(default=0.8, gt=0.0)
    max_duration_sec: float = Field(default=15.0, gt=0.0)
    min_chars_per_sec: float = Field(default=4.0, gt=0.0)
    max_chars_per_sec: float = Field(default=28.0, gt=0.0)
    max_silence_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    max_clip_ratio: float = Field(default=0.001, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_ranges(self) -> DatasetConfig:
        """Ensure minimum thresholds are strictly smaller than maximum thresholds."""
        if self.min_duration_sec >= self.max_duration_sec:
            raise ValueError(
                f"min_duration_sec ({self.min_duration_sec}) must be < "
                f"max_duration_sec ({self.max_duration_sec})"
            )
        if self.min_chars_per_sec >= self.max_chars_per_sec:
            raise ValueError(
                f"min_chars_per_sec ({self.min_chars_per_sec}) must be < "
                f"max_chars_per_sec ({self.max_chars_per_sec})"
            )
        return self


class AudioConfig(BaseModel):
    """Target audio format and preprocessing parameters."""

    sample_rate: int = Field(default=24000, gt=0)
    channels: int = Field(default=1, ge=1, le=2)
    subtype: Literal["PCM_16", "PCM_24", "FLOAT"] = "PCM_16"
    target_lufs: float = Field(default=-23.0, ge=-60.0, le=-5.0)
    peak_limit_dbfs: float = Field(default=-1.0, ge=-12.0, le=0.0)
    trim_silence: bool = True
    silence_threshold_db: float = Field(default=-45.0, ge=-90.0, le=-5.0)
    silence_pad_ms: int = Field(default=80, ge=0, le=1000)


class TextConfig(BaseModel):
    """Language-specific text normalization and vocabulary extension settings."""

    language: LanguageCode
    normalizer: str
    unicode_form: Literal["NFC", "NFD", "NFKC", "NFKD"] = "NFC"
    lowercase: bool = False
    target_diacritics: list[str] = Field(default_factory=list)
    force_reinit_tokens: list[str] = Field(default_factory=list)
    diacritic_init_map: dict[str, str] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """Base TTS model and vocoder configuration."""

    base_model_name: str = "F5TTS_v1_Base"
    hf_base_repo: str = "SWivid/F5-TTS"
    base_ckpt_file: str = "F5TTS_v1_Base/model_1250000.safetensors"
    base_vocab_file: str = "F5TTS_v1_Base/vocab.txt"
    vocoder: Literal["vocos", "bigvgan"] = "vocos"
    extend_vocab: bool = True
    vocab_init_noise_std: float = Field(default=1e-3, ge=0.0)
    checkpoint_hf_repo: str | None = None


class TrainingConfig(BaseModel):
    """GPU training hyperparameters optimized for NVIDIA L4 (24 GB VRAM)."""

    gpu_target: Literal["T4", "L4", "A100"] = "L4"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    batch_size_type: Literal["frame", "sample"] = "frame"
    batch_size_per_gpu: int = Field(default=3200, gt=0)
    grad_accumulation_steps: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-5, gt=0.0)
    num_warmup_updates: int = Field(default=500, ge=0)
    epochs: int = Field(default=50, ge=1)
    max_steps: int | None = Field(default=None, gt=0)
    save_per_updates: int = Field(default=500, ge=1)
    last_per_updates: int | None = Field(default=None, ge=1)
    keep_last_n: int = Field(default=3, ge=1)
    export_lightweight_safetensors: bool = True
    export_dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    live_hf_sync: bool = True
    # Inference/metadata hint saved in run_metadata.json
    use_ema_after_updates: int = Field(default=2000, ge=0)
    workdir: str = "/content/work"
    wandb_project: str = "west-slavic-tts"
    wandb_enabled: bool = True
    max_samples: int | None = Field(default=None, gt=0)


class EvalConfig(BaseModel):
    """Automated intelligibility and acoustic evaluation configuration."""

    asr_model_id: str
    asr_fallback_model_id: str | None = None
    speaker_encoder_model: str = "microsoft/wavlm-base-plus-sv"
    ab_report_samples: int = Field(default=20, ge=1)


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    experiment_name: str
    dataset: DatasetConfig
    audio: AudioConfig = Field(default_factory=AudioConfig)
    text: TextConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    eval: EvalConfig


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at root of {cfg_path}")
    return ExperimentConfig.model_validate(raw)
