"""F5-TTS fine-tuning orchestration wrapper for Colab L4/T4 SSD with HF Hub sync."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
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
    wandb_active: bool | None = None,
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
    enable_wandb = tr.wandb_enabled if wandb_active is None else wandb_active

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
            str(tr.last_per_updates if tr.last_per_updates is not None else tr.save_per_updates),
            "--finetune",
            "--pretrain",
            str(pretrain_ckpt),
            "--tokenizer",
            tokenizer_mode,
        ]
    )
    if enable_wandb:
        cmd.extend(["--logger", "wandb"])
    # Upstream Vocos throws NotImplementedError ("mul_cuda" not implemented for 'BComplex32')
    # when decoding sample audio inside bf16 autocast during training.
    if enable_wandb and tr.precision != "bf16":
        cmd.append("--log_samples")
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

    has_model_last = any(
        Path(f).name in {"model_last.pt", "model_last.safetensors"} for f in ckpt_files
    )
    patterns = (
        ["model_last.pt", "model_last.safetensors", "vocab.txt", "run_metadata.json"]
        if has_model_last
        else ["*.pt", "*.pth", "*.safetensors", "vocab.txt", "run_metadata.json"]
    )
    print(
        f"[trainer_wrapper] Resuming from HF Hub '{checkpoint_repo_id}' (patterns={patterns})",
        flush=True,
    )
    snapshot_download(
        repo_id=checkpoint_repo_id,
        repo_type="model",
        local_dir=str(ckpt_dir),
        allow_patterns=patterns,
    )
    return True


def _strip_optimizer_state_fp32(src_ckpt: Path, dst_ckpt: Path) -> Path:
    """Drop optimizer/scheduler buffers from intermediate `.pt` without altering any weights.

    Keeps BOTH `model_state_dict` (for early `use_ema=False` eval) and
    `ema_model_state_dict` (for `use_ema=True` eval) in exact original FP32 precision
    (~2.7 GB vs ~5.4 GB), so inference output is 100% bit-for-bit identical.
    """
    if src_ckpt.suffix.lower() == ".safetensors":
        shutil.copy2(src_ckpt, dst_ckpt)
        return dst_ckpt

    import torch

    payload = torch.load(str(src_ckpt), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        shutil.copy2(src_ckpt, dst_ckpt)
        return dst_ckpt

    stripped = {
        key: val
        for key, val in payload.items()
        if key not in {"optimizer_state_dict", "scheduler_state_dict"}
    }
    torch.save(stripped, str(dst_ckpt))
    return dst_ckpt


def _step_prefix_from_ckpt(ckpt_path: Path) -> str:
    """Map `model_2000.pt` -> `step_002000` and `model_last.pt` -> `model_last`."""
    if ckpt_path.stem in {"model_last", "model_infer"}:
        return ckpt_path.stem
    digits = "".join(ch for ch in ckpt_path.stem if ch.isdigit())
    if digits:
        return f"step_{int(digits):06d}"
    return ckpt_path.stem


def _normalize_safetensors_state(
    state_dict: dict[str, Any],
    target_dtype: Any,
    strip_prefixes: tuple[str, ...] = ("module.", "model."),
) -> dict[str, Any]:
    """Convert weights to `target_dtype` and normalize keys under `ema_model.` for F5TTS."""
    import torch

    out: dict[str, Any] = {}
    skip_keys = {"initted", "step"}
    for raw_key, val in state_dict.items():
        if not isinstance(val, torch.Tensor):
            continue
        key = raw_key
        if key in skip_keys or key.endswith(".initted") or key.endswith(".step"):
            continue
        for pref in strip_prefixes:
            if key.startswith(pref):
                key = key[len(pref) :]
        if key.startswith("ema_model."):
            norm_key = key
        elif key.startswith(("transformer.", "mel_spec.")):
            norm_key = f"ema_model.{key}"
        else:
            norm_key = f"ema_model.transformer.{key}"
        tensor = val.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=target_dtype)
        out[norm_key] = tensor.contiguous()
    return out


def export_lightweight_safetensors(
    src_ckpt: Path,
    dst_dir: Path,
    prefix: str,
    dtype: str = "bf16",
) -> list[Path]:
    """Export lightweight weights-only `_ema.safetensors` and `_raw.safetensors` from `.pt`.

    Both files use the `ema_model.` prefix convention expected by upstream F5TTS's
    `.safetensors` loader so `_raw.safetensors` also loads cleanly via `use_ema=True`.
    """
    import torch
    from safetensors.torch import save_file

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    target_dtype = dtype_map[dtype]
    dst_dir.mkdir(parents=True, exist_ok=True)

    if src_ckpt.suffix.lower() == ".safetensors":
        out = dst_dir / f"{prefix}.safetensors"
        shutil.copy2(src_ckpt, out)
        return [out]

    payload = torch.load(str(src_ckpt), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return []

    exported: list[Path] = []
    variant_specs = (
        ("ema_model_state_dict", f"{prefix}_ema.safetensors", ("module.",)),
        ("model_state_dict", f"{prefix}_raw.safetensors", ("module.", "model.")),
    )
    for dict_key, out_name, strip_prefs in variant_specs:
        raw_state = payload.get(dict_key)
        if not isinstance(raw_state, dict) or not raw_state:
            continue
        tensors = _normalize_safetensors_state(
            raw_state, target_dtype=target_dtype, strip_prefixes=strip_prefs
        )
        if not tensors:
            continue
        out_path = dst_dir / out_name
        save_file(tensors, str(out_path))
        exported.append(out_path)

    if not exported:
        # Fallback: single flat state_dict checkpoint
        tensors = _normalize_safetensors_state(payload, target_dtype=target_dtype)
        if tensors:
            out_path = dst_dir / f"{prefix}.safetensors"
            save_file(tensors, str(out_path))
            exported.append(out_path)

    return exported


def select_checkpoints_for_upload(
    ckpt_dir: Path,
    keep_last_n: int = 3,
) -> list[Path]:
    """Select trained checkpoints to upload, excluding redundant `pretrained_*` base copies."""
    if not ckpt_dir.is_dir():
        return []

    model_last: list[Path] = []
    numbered: list[Path] = []
    for path in sorted(ckpt_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".pt", ".pth", ".safetensors"}:
            continue
        if path.name.startswith("pretrained_"):
            continue
        if path.name in {"model_last.pt", "model_last.safetensors"}:
            model_last.append(path)
        else:
            numbered.append(path)

    # Sort numbered checkpoints by numeric step if present (e.g. model_1000.pt), else mtime
    def _sort_key(p: Path) -> tuple[int, float]:
        digits = "".join(ch for ch in p.stem if ch.isdigit())
        return (int(digits) if digits else 0, p.stat().st_mtime)

    numbered.sort(key=_sort_key)
    selected_numbered = numbered[-keep_last_n:] if keep_last_n > 0 else []
    return selected_numbered + model_last


def _file_signature(path: Path) -> tuple[int, int]:
    """Return `(size_bytes, mtime_ns)` signature for checkpoint change detection."""
    st = path.stat()
    return (st.st_size, st.st_mtime_ns)


def _squash_repo_history_safe(
    api: Any,
    repo_id: str,
    commit_message: str = "Squash checkpoint history to reclaim LFS storage",
) -> bool:
    """Squash HF Hub git history so overwritten 5 GB `model_last.pt` blobs free quota."""
    try:
        api.super_squash_history(
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
        print(
            f"[trainer_wrapper] Squashed HF Hub history for '{repo_id}' to reclaim storage.",
            flush=True,
        )
        return True
    except Exception as exc:
        print(
            f"[trainer_wrapper] Warning: could not squash HF history ({exc}); continuing.",
            flush=True,
        )
        return False


def push_checkpoints_to_hub(
    cfg: ExperimentConfig,
    paths: TrainerPaths,
    checkpoint_repo_id: str | None = None,
    private: bool = True,
    commit_message: str = "Sync F5-TTS checkpoints (full model_last + lightweight safetensors)",
    strip_intermediate_optimizer: bool = True,
    keep_last_n: int | None = None,
    vocab_extension_summary: dict[str, Any] | None = None,
    only_files: list[Path] | None = None,
    already_synced_signatures: dict[str, tuple[int, int]] | None = None,
    squash_history: bool = True,
    stage_subdir_name: str = "hf_upload_stage",
    api: Any | None = None,
) -> str | None:
    """Stage checkpoints + vocab.txt + run_metadata.json and push to HF Hub.

    - `model_last.pt` is uploaded 100% untouched (full FP32 + AdamW optimizer for lossless resume).
    - When `cfg.training.export_lightweight_safetensors` is enabled (default), each checkpoint
      also exports lightweight weights-only `_ema.safetensors` and `_raw.safetensors` files
      (intermediate `.pt` files are skipped to save storage, keeping 6-8+ checkpoints cleanly).
    - When `squash_history=True` and `model_last.pt` is uploaded, squashes git history on HF Hub
      so overwritten 5 GB `model_last.pt` blobs do not accumulate against private storage quota.
    - Redundant `pretrained_*` base copies are never re-uploaded.
    """
    repo_id = checkpoint_repo_id or cfg.model.checkpoint_hf_repo
    if not repo_id:
        return None

    effective_keep = cfg.training.keep_last_n if keep_last_n is None else keep_last_n
    if only_files is not None:
        selected_ckpts = [p for p in only_files if p.is_file()]
    else:
        selected_ckpts = select_checkpoints_for_upload(paths.ckpt_dir, keep_last_n=effective_keep)

    if already_synced_signatures is not None:
        pending_ckpts = [
            p
            for p in selected_ckpts
            if already_synced_signatures.get(p.name) != _file_signature(p)
        ]
        if not pending_ckpts:
            print(
                f"[trainer_wrapper] All checkpoints already synced to HF Hub '{repo_id}'.",
                flush=True,
            )
            return f"https://huggingface.co/{repo_id}"
        selected_ckpts = pending_ckpts

    if not selected_ckpts:
        print(f"[trainer_wrapper] No new checkpoints found to upload to '{repo_id}'.", flush=True)
        return None

    stage_dir = paths.root / stage_subdir_name
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    if paths.extended_vocab_path.is_file():
        shutil.copy2(paths.extended_vocab_path, stage_dir / "vocab.txt")

    exported_names: list[str] = []
    uploaded_model_last = False

    try:
        for src in selected_ckpts:
            dst = stage_dir / src.name
            is_last = src.name in {"model_last.pt", "model_last.safetensors"}
            if is_last:
                uploaded_model_last = True
            if (
                cfg.training.export_lightweight_safetensors
                and src.suffix.lower() in {".pt", ".pth"}
            ):
                prefix = _step_prefix_from_ckpt(src)
                print(
                    f"[trainer_wrapper] Exporting lightweight {cfg.training.export_dtype} "
                    f"safetensors ({prefix}_ema / {prefix}_raw) from {src.name}",
                    flush=True,
                )
                exported = export_lightweight_safetensors(
                    src_ckpt=src,
                    dst_dir=stage_dir,
                    prefix=prefix,
                    dtype=cfg.training.export_dtype,
                )
                exported_names.extend(p.name for p in exported)
                if is_last:
                    print(
                        f"[trainer_wrapper] Staging full resumable checkpoint: {src.name}",
                        flush=True,
                    )
                    shutil.copy2(src, dst)
            elif (
                not is_last
                and strip_intermediate_optimizer
                and src.suffix.lower() in {".pt", ".pth"}
            ):
                print(
                    f"[trainer_wrapper] Stripping optimizer state (lossless FP32): {src.name}",
                    flush=True,
                )
                _strip_optimizer_state_fp32(src, dst)
            else:
                print(f"[trainer_wrapper] Staging full checkpoint: {src.name}", flush=True)
                shutil.copy2(src, dst)

        metadata: dict[str, Any] = {
            "experiment_name": cfg.experiment_name,
            "language": cfg.text.language,
            "base_model_name": cfg.model.base_model_name,
            "use_ema_after_updates": cfg.training.use_ema_after_updates,
            "full_resumable_model_last": True,
            "intermediate_optimizer_stripped": strip_intermediate_optimizer,
            "export_lightweight_safetensors": cfg.training.export_lightweight_safetensors,
            "export_dtype": cfg.training.export_dtype,
            "uploaded_checkpoints": [p.name for p in selected_ckpts],
            "exported_safetensors": exported_names,
            "early_checkpoint_note": (
                "Evaluate early checkpoints (< use_ema_after_updates) with use_ema=False "
                "or use the *_raw.safetensors variant."
            ),
            "config": cfg.model_dump(),
        }
        if vocab_extension_summary is not None:
            metadata["vocab_extension"] = vocab_extension_summary
            metadata["reinitialized_tokens"] = vocab_extension_summary.get(
                "reinitialized_tokens", []
            )
        (stage_dir / "run_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        staged_files = sorted(p for p in stage_dir.iterdir() if p.is_file())
        total_gb = sum(p.stat().st_size for p in staged_files) / (1024**3)
        file_summary = ", ".join(
            f"{p.name} ({p.stat().st_size / (1024**2):.1f} MB)" for p in staged_files
        )
        print(
            f"[trainer_wrapper] Uploading {len(staged_files)} files ({total_gb:.2f} GB) "
            f"to HF Hub '{repo_id}': {file_summary}",
            flush=True,
        )

        hub_api = api if api is not None else HfApi()
        hub_api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        hub_api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(stage_dir),
            commit_message=commit_message,
        )
        print(f"[trainer_wrapper] Upload complete: https://huggingface.co/{repo_id}", flush=True)
        if squash_history and uploaded_model_last:
            _squash_repo_history_safe(hub_api, repo_id=repo_id)
        return f"https://huggingface.co/{repo_id}"
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


class _CheckpointStabilityTracker:
    """Detect newly written checkpoint files only after size & mtime stabilize."""

    def __init__(
        self,
        ckpt_dir: Path,
        stability_wait_sec: float = 6.0,
        initial_synced: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.ckpt_dir = ckpt_dir
        self.stability_wait_sec = stability_wait_sec
        self.synced_signatures: dict[str, tuple[int, int]] = dict(initial_synced or {})
        self._observed: dict[str, tuple[int, int, float]] = {}

    @classmethod
    def snapshot_existing(cls, ckpt_dir: Path) -> dict[str, tuple[int, int]]:
        """Capture initial signatures of restored checkpoints so they are not re-uploaded."""
        sigs: dict[str, tuple[int, int]] = {}
        if not ckpt_dir.is_dir():
            return sigs
        for path in ckpt_dir.iterdir():
            if (
                path.is_file()
                and path.suffix.lower() in {".pt", ".pth", ".safetensors"}
                and not path.name.startswith("pretrained_")
            ):
                sigs[path.name] = _file_signature(path)
        return sigs

    def poll_ready(self, now: float | None = None) -> list[tuple[Path, tuple[int, int]]]:
        """Return `(path, signature)` entries whose size+mtime have stabilized."""
        ts = time.monotonic() if now is None else now
        if not self.ckpt_dir.is_dir():
            return []

        ready: list[tuple[Path, tuple[int, int]]] = []
        for path in sorted(self.ckpt_dir.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".pt", ".pth", ".safetensors"}:
                continue
            if path.name.startswith("pretrained_"):
                continue
            try:
                sig = _file_signature(path)
            except OSError:
                continue
            size_bytes, mtime_ns = sig
            if size_bytes <= 0:
                continue
            if self.synced_signatures.get(path.name) == sig:
                self._observed.pop(path.name, None)
                continue

            prev = self._observed.get(path.name)
            if prev is None or prev[0] != size_bytes or prev[1] != mtime_ns:
                self._observed[path.name] = (size_bytes, mtime_ns, ts)
                continue

            if ts - prev[2] >= self.stability_wait_sec:
                ready.append((path, sig))
        return ready

    def mark_synced(self, name: str, sig: tuple[int, int]) -> None:
        self.synced_signatures[name] = sig
        self._observed.pop(name, None)


class CheckpointSyncWatcher:
    """Background daemon that uploads checkpoints to HF Hub live during training."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        paths: TrainerPaths,
        checkpoint_repo_id: str,
        vocab_extension_summary: dict[str, Any] | None = None,
        poll_interval_sec: float = 20.0,
        stability_wait_sec: float = 6.0,
        api: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.checkpoint_repo_id = checkpoint_repo_id
        self.vocab_extension_summary = vocab_extension_summary
        self.poll_interval_sec = poll_interval_sec
        self.api = api
        self._tracker = _CheckpointStabilityTracker(
            ckpt_dir=paths.ckpt_dir,
            stability_wait_sec=stability_wait_sec,
            initial_synced=_CheckpointStabilityTracker.snapshot_existing(paths.ckpt_dir),
        )
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.upload_count: int = 0

    @property
    def synced_signatures(self) -> dict[str, tuple[int, int]]:
        with self._lock:
            return dict(self._tracker.synced_signatures)

    def sync_once(self, now: float | None = None) -> bool:
        """Check for stable new checkpoints and upload them once. Returns True if uploaded."""
        with self._lock:
            ready = self._tracker.poll_ready(now=now)
            if not ready:
                return False
            files = [p for p, _ in ready]
            names = ", ".join(p.name for p in files)
            print(
                f"[trainer_wrapper] Live HF sync triggered for: {names}",
                flush=True,
            )
            try:
                push_checkpoints_to_hub(
                    cfg=self.cfg,
                    paths=self.paths,
                    checkpoint_repo_id=self.checkpoint_repo_id,
                    commit_message=f"Live checkpoint sync ({names})",
                    vocab_extension_summary=self.vocab_extension_summary,
                    only_files=files,
                    squash_history=self.upload_count >= 1,
                    stage_subdir_name="hf_live_sync_stage",
                    api=self.api,
                )
            except Exception as exc:
                print(
                    f"[trainer_wrapper] Warning: live HF sync failed ({exc}); will retry.",
                    flush=True,
                )
                return False

            for path, sig in ready:
                self._tracker.mark_synced(path.name, sig)
            self.upload_count += 1
            return True

    def _loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_sec):
            self.sync_once()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop,
            name="wstts-hf-live-sync",
            daemon=True,
        )
        self._thread.start()
        print(
            f"[trainer_wrapper] Live HF checkpoint sync active (poll={self.poll_interval_sec:.0f}s"
            f", repo='{self.checkpoint_repo_id}').",
            flush=True,
        )

    def stop(self, timeout: float = 600.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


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
        if summary["resumed"]:
            restored = sorted(p.name for p in paths.ckpt_dir.iterdir() if p.is_file())
            print(
                f"[trainer_wrapper] Restored checkpoint(s) in {paths.ckpt_dir}: {restored}. "
                "F5-TTS will resume from saved update.",
                flush=True,
            )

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

    wandb_active = cfg.training.wandb_enabled
    env = os.environ.copy()
    env.setdefault("WANDB_PROJECT", cfg.training.wandb_project)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    if wandb_active and not env.get("WANDB_API_KEY"):
        print(
            "[trainer_wrapper] WARNING: wandb_enabled=True in config, but WANDB_API_KEY is not "
            "set. Disabling W&B logging to avoid an interactive login hang on headless Colab.",
            flush=True,
        )
        wandb_active = False
        env["WANDB_MODE"] = "disabled"

    finetune_cmd = build_finetune_command(
        cfg=cfg,
        paths=paths,
        finetune_script=finetune_script,
        pretrain_ckpt=pretrain_ckpt,
        wandb_active=wandb_active,
    )
    summary["finetune_command"] = finetune_cmd

    watcher: CheckpointSyncWatcher | None = None
    if ckpt_repo and cfg.training.live_hf_sync:
        watcher = CheckpointSyncWatcher(
            cfg=cfg,
            paths=paths,
            checkpoint_repo_id=ckpt_repo,
            vocab_extension_summary=summary.get("vocab_extension"),
        )
        watcher.start()

    try:
        _run_streaming(finetune_cmd, env=env)
    finally:
        synced_sigs: dict[str, tuple[int, int]] | None = None
        if watcher is not None:
            watcher.stop()
            synced_sigs = watcher.synced_signatures
        if ckpt_repo:
            summary["hf_checkpoint_url"] = push_checkpoints_to_hub(
                cfg=cfg,
                paths=paths,
                checkpoint_repo_id=ckpt_repo,
                vocab_extension_summary=summary.get("vocab_extension"),
                already_synced_signatures=synced_sigs,
                squash_history=True,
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
