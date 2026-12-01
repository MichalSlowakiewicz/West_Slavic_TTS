"""F5-TTS fine-tuning orchestration wrapper for Colab L4/T4 SSD with HF Hub sync."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from wstts.config import ExperimentConfig, load_config
from wstts.data.prepare_f5 import prepare_dataset_pipeline
from wstts.model.vocab_extend import download_base_f5_assets, extend_vocab_and_checkpoint


@dataclass(frozen=True)
class TrainerPaths:
    """Fast local SSD workspace paths (never Google Drive)."""

    root: Path
    prepared_data_dir: Path
    f5_data_dir: Path
    base_assets_dir: Path
    extended_vocab_path: Path
    extended_ckpt_path: Path
    ckpt_dir: Path

    @classmethod
    def from_config(
        cls,
        cfg: ExperimentConfig,
        workdir_override: str | Path | None = None,
    ) -> TrainerPaths:
        base_workdir = (
            Path(workdir_override) if workdir_override is not None else Path(cfg.training.workdir)
        )
        root = base_workdir / cfg.experiment_name
        return cls(
            root=root,
            prepared_data_dir=root / "prepared_data",
            f5_data_dir=root / "f5_dataset",
            base_assets_dir=root / "f5_base",
            extended_vocab_path=root / "f5_dataset" / "vocab.txt",
            extended_ckpt_path=root / "f5_base" / "model_extended.safetensors",
            ckpt_dir=root / "ckpts",
        )

    def ensure_dirs(self) -> None:
        for path in (
            self.root,
            self.prepared_data_dir,
            self.f5_data_dir,
            self.base_assets_dir,
            self.ckpt_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def resolve_f5_package_dir() -> Path:
    """Locate the installed f5_tts package directory."""
    spec = importlib.util.find_spec("f5_tts")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(
            "Package 'f5_tts' is not installed. Install GPU dependencies with "
            "`uv sync --extra train` or `pip install -e '.[train]'` on Colab."
        )
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def resolve_f5_script(rel_path: str) -> Path:
    """Locate a training/dataset script inside the installed f5_tts package."""
    pkg_dir = resolve_f5_package_dir()
    script = pkg_dir / rel_path
    if not script.is_file():
        raise FileNotFoundError(f"Expected F5-TTS script not found: {script}")
    return script


def _run_streaming(cmd: list[str], env: dict[str, str] | None = None) -> None:
    """Run a child command streaming stdout+stderr live to sys.stdout."""
    print(f"[trainer_wrapper] $ {' '.join(cmd)}", flush=True)
    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        retcode = proc.wait()
    if retcode != 0:
        raise subprocess.CalledProcessError(retcode, cmd)


def build_prepare_arrow_command(
    prepare_script: Path,
    prepared_data_dir: Path,
    f5_data_dir: Path,
) -> list[str]:
    """Build F5-TTS `prepare_csv_wavs.py` command converting absolute metadata CSV + WAVs to Arrow.

    Latest `f5-tts` requires the first positional argument to be a `.csv` file path AND
    every `audio_file` entry inside it to be an absolute path (`metadata_abs.csv`).
    Uses `--pretrain` so it skips copying a hardcoded pretrained vocab path before we
    write our extended vocab.txt immediately after.
    """
    return [
        sys.executable,
        str(prepare_script),
        str(prepared_data_dir / "metadata_abs.csv"),
        str(f5_data_dir),
        "--pretrain",
    ]


def _precision_to_accelerate(precision: str) -> str:
    return {"bf16": "bf16", "fp16": "fp16", "fp32": "no"}[precision]


def build_finetune_command(
    cfg: ExperimentConfig,
    paths: TrainerPaths,
    finetune_script: Path,
    pretrain_ckpt: Path,
    use_accelerate: bool = True,
) -> list[str]:
    """Build the F5-TTS fine-tuning CLI command optimized for single NVIDIA L4/T4 GPU."""
    tr = cfg.training
    cmd: list[str] = []
    if use_accelerate:
        cmd.extend(
            [
                "accelerate",
                "launch",
                "--num_processes",
                "1",
                "--mixed_precision",
                _precision_to_accelerate(tr.precision),
                str(finetune_script),
            ]
        )
    else:
        cmd.extend([sys.executable, str(finetune_script)])

    tokenizer_mode = "custom" if cfg.model.extend_vocab else "char"

    cmd.extend(
        [
            "--exp_name",
            cfg.model.base_model_name,
            "--dataset_name",
            cfg.experiment_name,
            "--learning_rate",
            f"{tr.learning_rate:g}",
            "--batch_size_per_gpu",
            str(tr.batch_size_per_gpu),
            "--batch_size_type",
            tr.batch_size_type,
            "--grad_accumulation_steps",
            str(tr.grad_accumulation_steps),
            "--num_warmup_updates",
            str(tr.num_warmup_updates),
            "--epochs",
            str(tr.epochs),
            "--save_per_updates",
            str(tr.save_per_updates),
            "--last_per_updates",
            str(tr.save_per_updates),
            "--finetune",
            "--pretrain",
            str(pretrain_ckpt),
            "--tokenizer",
            tokenizer_mode,
            "--log_samples",
        ]
    )
    if tr.wandb_enabled:
        cmd.extend(["--logger", "wandb"])
    if cfg.model.extend_vocab:
        cmd.extend(["--tokenizer_path", str(paths.extended_vocab_path)])
    return cmd


def _parse_metadata_rows(
    metadata_csv: Path,
    max_samples: int | None = None,
) -> list[tuple[str, str]]:
    """Read (audio_file, text) rows from F5 metadata.csv, optionally capped to max_samples."""
    lines = [line for line in metadata_csv.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return []
    body = lines[1:] if lines[0].lower().startswith("audio_file|") else lines
    if max_samples is not None and len(body) > max_samples:
        body = body[:max_samples]
    rows: list[tuple[str, str]] = []
    for line in body:
        if "|" not in line:
            continue
        audio_col, text_col = line.split("|", 1)
        rows.append((audio_col.strip(), text_col.strip()))
    return rows


def materialize_absolute_metadata_csv(
    prepared_data_dir: Path,
    max_samples: int | None = None,
) -> Path:
    """Write `metadata_abs.csv` with absolute POSIX audio paths required by latest f5-tts."""
    src_csv = prepared_data_dir / "metadata.csv"
    rows = _parse_metadata_rows(src_csv, max_samples=max_samples)
    out_lines = ["audio_file|text"]
    for audio_col, text_col in rows:
        audio_path = Path(audio_col)
        resolved = audio_path if audio_path.is_absolute() else (prepared_data_dir / audio_path)
        out_lines.append(f"{resolved.resolve().as_posix()}|{text_col}")
    abs_csv = prepared_data_dir / "metadata_abs.csv"
    abs_csv.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return abs_csv


def sync_prepared_dataset_to_ssd(
    cfg: ExperimentConfig,
    paths: TrainerPaths,
    local_prepared_dir: str | Path | None = None,
    dataset_hf_repo: str | None = None,
) -> Path:
    """Populate fast local SSD with prepared 24 kHz WAVs, metadata.csv, and metadata_abs.csv."""
    if local_prepared_dir is not None:
        src = Path(local_prepared_dir)
        if not (src / "metadata.csv").is_file():
            raise FileNotFoundError(f"Prepared metadata.csv missing in {src}")
        if src.resolve() != paths.prepared_data_dir.resolve():
            shutil.copytree(src, paths.prepared_data_dir, dirs_exist_ok=True)
        materialize_absolute_metadata_csv(
            paths.prepared_data_dir, max_samples=cfg.training.max_samples
        )
        return paths.prepared_data_dir

    hf_repo = dataset_hf_repo or cfg.dataset.target_hf_repo_id
    if hf_repo:
        if cfg.training.max_samples is not None:
            # Fast path for sanity checks: fetch metadata.csv first, then ONLY the needed WAVs
            meta_local = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    repo_type="dataset",
                    filename="metadata.csv",
                    local_dir=str(paths.prepared_data_dir),
                )
            )
            rows = _parse_metadata_rows(meta_local, max_samples=cfg.training.max_samples)
            needed_wavs = [audio_col for audio_col, _ in rows]
            snapshot_download(
                repo_id=hf_repo,
                repo_type="dataset",
                local_dir=str(paths.prepared_data_dir),
                allow_patterns=["metadata.csv", "splits_manifest.json", *needed_wavs],
            )
        else:
            snapshot_download(
                repo_id=hf_repo,
                repo_type="dataset",
                local_dir=str(paths.prepared_data_dir),
            )

        if (paths.prepared_data_dir / "metadata.csv").is_file():
            materialize_absolute_metadata_csv(
                paths.prepared_data_dir, max_samples=cfg.training.max_samples
            )
            return paths.prepared_data_dir

    # Fallback: download only configured speaker folders directly to Colab SSD and prepare in place
    prepare_dataset_pipeline(
        cfg=cfg,
        output_dir=paths.prepared_data_dir,
        cache_dir=paths.root / "raw_cache",
    )
    materialize_absolute_metadata_csv(
        paths.prepared_data_dir, max_samples=cfg.training.max_samples
    )
    return paths.prepared_data_dir


def restore_checkpoints_from_hub(
    checkpoint_repo_id: str | None,
    ckpt_dir: Path,
) -> bool:
    """Download existing checkpoints from HF Hub into local SSD ckpt_dir for resume."""
    if not checkpoint_repo_id:
        return False
    api = HfApi()
    try:
        files = api.list_repo_files(repo_id=checkpoint_repo_id, repo_type="model")
    except Exception:
        return False

    ckpt_files = [f for f in files if f.endswith((".pt", ".pth", ".safetensors"))]
    if not ckpt_files:
        return False

    snapshot_download(
        repo_id=checkpoint_repo_id,
        repo_type="model",
        local_dir=str(ckpt_dir),
        allow_patterns=["*.pt", "*.pth", "*.safetensors", "vocab.txt", "run_metadata.json"],
    )
    return True


def push_checkpoints_to_hub(
    cfg: ExperimentConfig,
    paths: TrainerPaths,
    checkpoint_repo_id: str | None = None,
    private: bool = True,
    commit_message: str = "Sync F5-TTS checkpoints and extended vocab",
) -> str | None:
    """Push local SSD checkpoints, extended vocab.txt, and run metadata to HF Hub."""
    repo_id = checkpoint_repo_id or cfg.model.checkpoint_hf_repo
    if not repo_id:
        return None

    stage_dir = paths.ckpt_dir
    stage_dir.mkdir(parents=True, exist_ok=True)
    if paths.extended_vocab_path.is_file():
        shutil.copy2(paths.extended_vocab_path, stage_dir / "vocab.txt")

    metadata = {
        "experiment_name": cfg.experiment_name,
        "language": cfg.text.language,
        "base_model_name": cfg.model.base_model_name,
        "use_ema_after_updates": cfg.training.use_ema_after_updates,
        "early_checkpoint_note": (
            "Evaluate early checkpoints (< use_ema_after_updates) with use_ema=False."
        ),
        "config": cfg.model_dump(),
    }
    (stage_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(stage_dir),
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"


def _link_dir(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.is_file():
        link_path.unlink()
    elif link_path.is_dir():
        shutil.rmtree(link_path)
    link_path.symlink_to(target.resolve(), target_is_directory=True)


def wire_f5_runtime_directories(cfg: ExperimentConfig, paths: TrainerPaths) -> None:
    """Link F5-TTS package-relative data/ and ckpts/ directories to our local SSD paths."""
    pkg_dir = resolve_f5_package_dir()
    # F5-TTS finetune_cli.py resolves ../../data/<dataset>_<tokenizer> and ../../ckpts/<dataset>
    f5_root = pkg_dir.parent.parent
    for suffix in ("custom", "char", "pinyin"):
        _link_dir(paths.f5_data_dir, f5_root / "data" / f"{cfg.experiment_name}_{suffix}")
    _link_dir(paths.ckpt_dir, f5_root / "ckpts" / cfg.experiment_name)


def run_training(
    cfg: ExperimentConfig,
    workdir_override: str | Path | None = None,
    local_prepared_dir: str | Path | None = None,
    dataset_hf_repo: str | None = None,
    checkpoint_hf_repo: str | None = None,
    resume: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Full fine-tuning lifecycle: SSD sync -> Arrow prep -> vocab extend -> train -> HF push."""
    paths = TrainerPaths.from_config(cfg, workdir_override=workdir_override)
    paths.ensure_dirs()

    ckpt_repo = checkpoint_hf_repo or cfg.model.checkpoint_hf_repo
    summary: dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "workdir": str(paths.root),
        "resumed": False,
        "dry_run": dry_run,
    }

    if dry_run:
        fake_script = Path("f5_tts/train/finetune_cli.py")
        cmd = build_finetune_command(
            cfg=cfg,
            paths=paths,
            finetune_script=fake_script,
            pretrain_ckpt=paths.extended_ckpt_path,
        )
        summary["finetune_command"] = cmd
        return summary

    # 1. Sync clean 24 kHz data onto fast local SSD
    sync_prepared_dataset_to_ssd(
        cfg=cfg,
        paths=paths,
        local_prepared_dir=local_prepared_dir,
        dataset_hf_repo=dataset_hf_repo,
    )

    # 2. Restore prior checkpoints from HF Hub if resuming
    if resume and ckpt_repo:
        summary["resumed"] = restore_checkpoints_from_hub(ckpt_repo, paths.ckpt_dir)

    # 3. Compile CSV+WAVs into F5-TTS Arrow format
    prepare_script = resolve_f5_script("train/datasets/prepare_csv_wavs.py")
    prep_cmd = build_prepare_arrow_command(
        prepare_script=prepare_script,
        prepared_data_dir=paths.prepared_data_dir,
        f5_data_dir=paths.f5_data_dir,
    )
    _run_streaming(prep_cmd)

    # 4. Download F5TTS_v1_Base & extend vocab.txt + smart phonetic embeddings
    base_vocab, base_ckpt = download_base_f5_assets(
        cfg=cfg,
        cache_dir=paths.base_assets_dir,
        include_ckpt=True,
    )
    assert base_ckpt is not None

    if cfg.model.extend_vocab:
        vocab_summary = extend_vocab_and_checkpoint(
            cfg=cfg,
            base_vocab_path=base_vocab,
            output_vocab_path=paths.extended_vocab_path,
            base_ckpt_path=base_ckpt,
            output_ckpt_path=paths.extended_ckpt_path,
        )
        summary["vocab_extension"] = vocab_summary
        pretrain_ckpt = paths.extended_ckpt_path
    else:
        shutil.copy2(base_vocab, paths.extended_vocab_path)
        pretrain_ckpt = base_ckpt

    # 5. Wire F5-TTS runtime dirs and launch training with guaranteed HF checkpoint push
    wire_f5_runtime_directories(cfg, paths)
    finetune_script = resolve_f5_script("train/finetune_cli.py")
    finetune_cmd = build_finetune_command(
        cfg=cfg,
        paths=paths,
        finetune_script=finetune_script,
        pretrain_ckpt=pretrain_ckpt,
    )
    summary["finetune_command"] = finetune_cmd

    env = os.environ.copy()
    env.setdefault("WANDB_PROJECT", cfg.training.wandb_project)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")

    try:
        _run_streaming(finetune_cmd, env=env)
    finally:
        if ckpt_repo:
            summary["hf_checkpoint_url"] = push_checkpoints_to_hub(
                cfg=cfg,
                paths=paths,
                checkpoint_repo_id=ckpt_repo,
            )

    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching F5-TTS fine-tuning via trainer_wrapper."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Run F5-TTS fine-tuning with SSD & HF Hub sync.")
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML")
    parser.add_argument("--workdir", default=None, help="Override local SSD workdir")
    parser.add_argument("--prepared-dir", default=None, help="Optional local prepared dataset dir")
    parser.add_argument(
        "--dataset-hf-repo", default=None, help="HF dataset repo with prepared data"
    )
    parser.add_argument("--checkpoint-hf-repo", default=None, help="HF model repo for checkpoints")
    parser.add_argument("--no-resume", action="store_true", help="Disable resuming from HF Hub")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command and exit")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    summary = run_training(
        cfg=cfg,
        workdir_override=args.workdir,
        local_prepared_dir=args.prepared_dir,
        dataset_hf_repo=args.dataset_hf_repo,
        checkpoint_hf_repo=args.checkpoint_hf_repo,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
