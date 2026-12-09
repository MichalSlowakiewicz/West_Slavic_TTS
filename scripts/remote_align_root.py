#!/usr/bin/env python3
"""Remote Google Colab L4 runner for leak-free <root> dataset alignment (hsb-f5-prepared-v2).

Intended invocation:
    colab run --gpu L4 --timeout 0 --env "HF_TOKEN=$env:HF_TOKEN" `
        scripts/remote_align_root.py `
        --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git `
        --config configs/hsb_v2_full.yaml `
        --base-prepared-hf-repo MichalSlowakiewicz/hsb-f5-prepared `
        --output-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_WORKDIR = Path("/content/work")


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run subprocess while streaming stdout+stderr through sys.stdout (visible in colab run)."""
    print(f"[remote_align_root] $ {' '.join(cmd)}", flush=True)
    with subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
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


def check_gpu_or_fail(allow_cpu: bool = False) -> None:
    """Verify CUDA GPU is allocated before installing dependencies or burning units."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[remote_align_root] Allocated GPU: {res.stdout.strip()}", flush=True)
    except Exception as exc:
        if allow_cpu:
            print("[remote_align_root] Running without GPU (--dry-run / CPU allowed).", flush=True)
            return
        raise RuntimeError(
            "No NVIDIA GPU detected on Colab VM. Aborting immediately to save compute units."
        ) from exc


def bootstrap_repository(repo_url: str | None, branch: str | None, workdir: Path) -> Path:
    """Ensure the repository exists on local Colab SSD and install [train] dependencies."""
    if (Path.cwd() / "pyproject.toml").is_file() and (Path.cwd() / "src" / "wstts").is_dir():
        repo_dir = Path.cwd()
        print(f"[remote_align_root] Using existing local checkout: {repo_dir}", flush=True)
    else:
        url = repo_url or os.environ.get("WSTTS_REPO_URL")
        if not url:
            raise ValueError(
                "Repository not found in CWD. Pass --repo-url or set WSTTS_REPO_URL."
            )
        repo_dir = workdir / "repo"
        workdir.mkdir(parents=True, exist_ok=True)
        if (repo_dir / ".git").is_dir():
            if branch:
                _run(["git", "fetch", "origin", branch], cwd=repo_dir)
                _run(["git", "checkout", branch], cwd=repo_dir)
                _run(["git", "pull", "--ff-only", "origin", branch], cwd=repo_dir)
            else:
                _run(["git", "pull", "--ff-only"], cwd=repo_dir)
        else:
            clone_cmd = ["git", "clone", "--depth", "1"]
            if branch:
                clone_cmd.extend(["--branch", branch])
            clone_cmd.extend([url, str(repo_dir)])
            _run(clone_cmd)

    _run([sys.executable, "-m", "pip", "install", "-e", ".[train]"], cwd=repo_dir)
    return repo_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Align <root> Korla/nahrawanja-tts WAV+TXT pairs on Colab L4."
    )
    parser.add_argument("--config", default="configs/hsb_v2_full.yaml")
    parser.add_argument("--repo-url", default=None)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument(
        "--base-prepared-hf-repo", default="MichalSlowakiewicz/hsb-f5-prepared"
    )
    parser.add_argument("--output-hf-repo", default="MichalSlowakiewicz/hsb-f5-prepared-v2")
    parser.add_argument("--max-cer", type=float, default=0.08)
    parser.add_argument("--fuzzy-leak-threshold", type=float, default=0.75)
    parser.add_argument("--only-untouched", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    start_ts = time.monotonic()
    args = parse_args(argv)
    workdir = Path(args.workdir)

    try:
        hf_state = "set" if os.environ.get("HF_TOKEN") else "MISSING"
        print(f"[remote_align_root] Auth env: HF_TOKEN={hf_state}", flush=True)
        check_gpu_or_fail(allow_cpu=args.dry_run)

        if args.skip_install or args.dry_run:
            repo_dir = Path.cwd()
        else:
            repo_dir = bootstrap_repository(args.repo_url, args.branch, workdir)
            src_dir = repo_dir / "src"
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            importlib.invalidate_caches()

        cmd = [
            sys.executable,
            "-m",
            "wstts.data.align_root",
            "--config",
            str(repo_dir / args.config),
            "--base-prepared-hf-repo",
            args.base_prepared_hf_repo,
            "--output-dir",
            str(workdir / "prepared_v2"),
            "--raw-cache-dir",
            str(workdir / "raw_root_cache"),
            "--max-cer",
            str(args.max_cer),
            "--fuzzy-leak-threshold",
            str(args.fuzzy_leak_threshold),
        ]
        if args.output_hf_repo:
            cmd.extend(["--output-hf-repo", args.output_hf_repo])
        if args.only_untouched:
            cmd.append("--only-untouched")
        if args.dry_run:
            cmd.append("--dry-run")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        _run(cmd, cwd=repo_dir, env=env)
        return 0
    finally:
        elapsed_min = (time.monotonic() - start_ts) / 60.0
        print(
            f"[remote_align_root] Completed in {elapsed_min:.2f} min. Releasing Colab runtime.",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
