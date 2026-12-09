"""Unit tests for F5-TTS trainer wrapper command generation and dry-run paths."""

from __future__ import annotations

from pathlib import Path

from wstts.config import load_config
from wstts.model.trainer_wrapper import (
    CheckpointSyncWatcher,
    TrainerPaths,
    _CheckpointStabilityTracker,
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


def test_build_finetune_command_hsb_v2_separate_last_per_updates(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_v2_full.yaml")
    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path)
    cmd = build_finetune_command(
        cfg=cfg,
        paths=paths,
        finetune_script=Path("finetune_cli.py"),
        pretrain_ckpt=paths.extended_ckpt_path,
        wandb_active=False,
    )
    assert cmd[cmd.index("--save_per_updates") + 1] == "2000"
    assert cmd[cmd.index("--last_per_updates") + 1] == "1000"
    assert cfg.training.live_hf_sync is True


def test_checkpoint_stability_tracker_waits_and_detects_overwrites(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    # Pre-existing restored checkpoint and pretrained file should be ignored initially
    restored = ckpt_dir / "model_last.pt"
    restored.write_bytes(b"restored_v0")
    (ckpt_dir / "pretrained_model_extended.safetensors").write_bytes(b"base")

    tracker = _CheckpointStabilityTracker(
        ckpt_dir=ckpt_dir,
        stability_wait_sec=5.0,
        initial_synced=_CheckpointStabilityTracker.snapshot_existing(ckpt_dir),
    )
    assert tracker.poll_ready(now=0.0) == []

    # Write a new checkpoint and verify stability wait before ready
    step_ckpt = ckpt_dir / "model_2000.pt"
    step_ckpt.write_bytes(b"step2000_data")
    assert tracker.poll_ready(now=10.0) == []
    assert tracker.poll_ready(now=14.0) == []
    ready = tracker.poll_ready(now=15.5)
    assert [p.name for p, _ in ready] == ["model_2000.pt"]

    # Mark synced -> no longer returned
    tracker.mark_synced(ready[0][0].name, ready[0][1])
    assert tracker.poll_ready(now=20.0) == []

    # Overwriting model_last.pt with new content triggers a new sync after stability wait
    restored.write_bytes(b"updated_step_2000_weights_and_optimizer")
    assert tracker.poll_ready(now=30.0) == []
    ready2 = tracker.poll_ready(now=36.0)
    assert [p.name for p, _ in ready2] == ["model_last.pt"]


def test_checkpoint_sync_watcher_uploads_and_squashes_history(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_v2_full.yaml")
    cfg.training.export_lightweight_safetensors = False
    paths = TrainerPaths.from_config(cfg, workdir_override=tmp_path)
    paths.ensure_dirs()
    paths.extended_vocab_path.write_text(" \na\nb\n", encoding="utf-8")

    class _MockHfApi:
        def __init__(self) -> None:
            self.uploads: list[tuple[str, list[str]]] = []
            self.squashes: list[str] = []

        def create_repo(self, **kwargs: object) -> None:
            return None

        def upload_folder(
            self,
            *,
            repo_id: str,
            folder_path: str,
            **kwargs: object,
        ) -> None:
            files = sorted(p.name for p in Path(folder_path).iterdir() if p.is_file())
            self.uploads.append((repo_id, files))

        def super_squash_history(self, *, repo_id: str, **kwargs: object) -> None:
            self.squashes.append(repo_id)

    mock_api = _MockHfApi()
    watcher = CheckpointSyncWatcher(
        cfg=cfg,
        paths=paths,
        checkpoint_repo_id="user/hsb-f5-v2",
        stability_wait_sec=2.0,
        api=mock_api,
    )

    # First save: model_last.pt -> uploaded (no squash needed on very first commit)
    last_ckpt = paths.ckpt_dir / "model_last.pt"
    last_ckpt.write_bytes(b"step_1000_payload")
    assert watcher.sync_once(now=0.0) is False
    assert watcher.sync_once(now=3.0) is True
    assert len(mock_api.uploads) == 1
    assert "model_last.pt" in mock_api.uploads[0][1]
    assert len(mock_api.squashes) == 0

    # No change -> no duplicate upload
    assert watcher.sync_once(now=10.0) is False
    assert len(mock_api.uploads) == 1

    # Second save (overwrite model_last.pt at step 2000) -> uploaded AND history squashed
    last_ckpt.write_bytes(b"step_2000_larger_payload")
    assert watcher.sync_once(now=20.0) is False
    assert watcher.sync_once(now=23.0) is True
    assert len(mock_api.uploads) == 2
    assert mock_api.squashes == ["user/hsb-f5-v2"]

