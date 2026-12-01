"""Unit tests for F5-TTS trainer wrapper command generation and dry-run paths."""

from __future__ import annotations

from pathlib import Path

from wstts.config import load_config
from wstts.model.trainer_wrapper import (
    TrainerPaths,
    build_finetune_command,
    build_prepare_arrow_command,
    run_training,
    select_checkpoints_for_upload,
    sync_prepared_dataset_to_ssd,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_build_finetune_command_hsb_pilot_l4(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path)
    cmd = build_finetune_command(
        cfg=cfg,
        paths=paths,
        finetune_script=Path("f5_tts/train/finetune_cli.py"),
        pretrain_ckpt=paths.extended_ckpt_path,
    )
    assert cmd[:6] == [
        "accelerate",
        "launch",
        "--num_processes",
        "1",
        "--mixed_precision",
        "bf16",
    ]
    assert "--batch_size_type" in cmd
    assert cmd[cmd.index("--batch_size_type") + 1] == "frame"
    assert cmd[cmd.index("--batch_size_per_gpu") + 1] == "3200"
    assert cmd[cmd.index("--grad_accumulation_steps") + 1] == "2"
    assert cmd[cmd.index("--num_warmup_updates") + 1] == "200"
    assert cmd[cmd.index("--learning_rate") + 1] == "1e-05"
    assert cmd[cmd.index("--tokenizer") + 1] == "custom"
    assert cmd[cmd.index("--tokenizer_path") + 1] == str(paths.extended_vocab_path)
    assert cmd[cmd.index("--logger") + 1] == "wandb"
    assert "--finetune" in cmd
    # Disabled under bf16 because upstream Vocos fails on BComplex32 during sample decode
    assert "--log_samples" not in cmd


def test_build_finetune_command_hsb_sanity_t4(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_sanity.yaml")
    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path)
    cmd = build_finetune_command(
        cfg=cfg,
        paths=paths,
        finetune_script=Path("f5_tts/train/finetune_cli.py"),
        pretrain_ckpt=paths.extended_ckpt_path,
    )
    assert cmd[cmd.index("--mixed_precision") + 1] == "fp16"
    assert cmd[cmd.index("--batch_size_per_gpu") + 1] == "1600"
    assert cmd[cmd.index("--grad_accumulation_steps") + 1] == "1"
    assert cmd[cmd.index("--save_per_updates") + 1] == "100"
    assert "--logger" not in cmd


def test_prepare_arrow_cmd_and_dry_run(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path)
    prep_cmd = build_prepare_arrow_command(
        prepare_script=Path("prepare_csv_wavs.py"),
        prepared_data_dir=paths.prepared_data_dir,
        f5_data_dir=paths.f5_data_dir,
    )
    assert prep_cmd[2].endswith("metadata_abs.csv")
    assert prep_cmd[-1] == "--pretrain"
    assert "--tokenizer" not in prep_cmd

    summary = run_training(cfg=cfg, workdir_override=tmp_path, dry_run=True)
    assert summary["dry_run"] is True
    assert summary["experiment_name"] == "hsb_pilot_f5_l4"
    assert "--finetune" in summary["finetune_command"]


def test_sync_prepared_slices_and_absolutizes_metadata_for_sanity(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_sanity.yaml")
    src_dir = tmp_path / "full_prepared"
    src_dir.mkdir(parents=True)
    rows = ["audio_file|text"] + [f"wavs/korla_{i:03d}.wav|Tekst {i}." for i in range(50)]
    (src_dir / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path / "work")
    paths.ensure_dirs()
    out_dir = sync_prepared_dataset_to_ssd(cfg=cfg, paths=paths, local_prepared_dir=src_dir)
    abs_lines = (out_dir / "metadata_abs.csv").read_text(encoding="utf-8").splitlines()
    assert abs_lines[0] == "audio_file|text"
    assert len(abs_lines) == 21  # header + 20 sanity samples
    first_audio = Path(abs_lines[1].split("|")[0])
    assert first_audio.is_absolute()
    assert first_audio.name == "korla_000.wav"


def test_select_checkpoints_skips_pretrained_and_keeps_last_n(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    for name in (
        "pretrained_model_extended.safetensors",
        "model_500.pt",
        "model_1000.pt",
        "model_2000.pt",
        "model_3000.pt",
        "model_last.pt",
    ):
        (ckpt_dir / name).write_bytes(b"stub")

    selected = [p.name for p in select_checkpoints_for_upload(ckpt_dir, keep_last_n=3)]
    assert "pretrained_model_extended.safetensors" not in selected
    assert "model_500.pt" not in selected
    assert selected == ["model_1000.pt", "model_2000.pt", "model_3000.pt", "model_last.pt"]


def test_wandb_active_override_disables_logger_when_key_missing(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path)
    cmd = build_finetune_command(
        cfg=cfg,
        paths=paths,
        finetune_script=Path("finetune_cli.py"),
        pretrain_ckpt=paths.extended_ckpt_path,
        wandb_active=False,
    )
    assert "--logger" not in cmd
    assert cmd[cmd.index("--save_per_updates") + 1] == "1000"

