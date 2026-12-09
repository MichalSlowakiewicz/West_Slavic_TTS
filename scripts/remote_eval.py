#!/usr/bin/env python3
"""Standalone Google Colab CLI evaluation runner for West-Slavic TTS (NVIDIA L4/T4).

Runs full automated hold-out evaluation on local Colab SSD (/content/work):
  1. Syncs prepared dataset (splits_manifest.json + GT WAVs) and fine-tuned checkpoint from HF Hub
  2. Synthesizes all hold-out `test` utterances via F5-TTS using clean speaker reference clips
     selected strictly from `train` (zero test leakage) and records per-clip inference timings
  3. Evaluates Round-Trip ASR intelligibility (WER, CER, aligned Diacritic-ER)
  4. Evaluates Acoustic metrics (UTMOS, WavLM Speaker Similarity, RTF)
  5. Builds a portable static HTML A/B listening report (`ab_report.html`)
  6. Uploads all eval reports to Hugging Face Hub in `finally` before Colab releases the GPU

Intended invocation:
    colab run --gpu L4 --timeout 0 --env "HF_TOKEN=$env:HF_TOKEN" \
        scripts/remote_eval.py \
        --repo-url https://github.com/<user>/West_Slavic_TTS.git \
        --config configs/hsb_pilot.yaml \
        --dataset-hf-repo <user>/hsb-f5-prepared \
        --checkpoint-hf-repo <user>/hsb-f5-pilot \
        --ckpt-filename model_last.pt
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_WORKDIR = Path("/content/work")


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run subprocess while streaming stdout+stderr through sys.stdout (visible in colab run)."""
    print(f"[remote_eval] $ {' '.join(cmd)}", flush=True)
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
    """Verify CUDA GPU is allocated before installing packages or spending compute units."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[remote_eval] Allocated GPU: {res.stdout.strip()}", flush=True)
    except Exception as exc:
        if allow_cpu:
            print("[remote_eval] Running without GPU (--dry-run / CPU allowed).", flush=True)
            return
        raise RuntimeError(
            "No NVIDIA GPU detected on Colab VM. Aborting immediately to save compute units."
        ) from exc


def bootstrap_repository(repo_url: str | None, branch: str | None, workdir: Path) -> Path:
    """Clone or reuse repository on local Colab SSD and install [train] dependencies."""
    if (Path.cwd() / "pyproject.toml").is_file() and (Path.cwd() / "src" / "wstts").is_dir():
        repo_dir = Path.cwd()
        print(f"[remote_eval] Using existing local checkout: {repo_dir}", flush=True)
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


def pick_speaker_reference_clips(
    manifest: dict[str, Any],
    preferred_min_sec: float = 4.0,
    preferred_max_sec: float = 8.0,
) -> dict[str, dict[str, Any]]:
    """Deterministically pick one clean `train` reference clip per speaker (zero test leakage)."""
    train_items: list[dict[str, Any]] = manifest["splits"]["train"]
    by_speaker: dict[str, list[dict[str, Any]]] = {}
    for rec in train_items:
        by_speaker.setdefault(str(rec["speaker"]), []).append(rec)

    refs: dict[str, dict[str, Any]] = {}
    target_mid = 0.5 * (preferred_min_sec + preferred_max_sec)
    for speaker, recs in sorted(by_speaker.items()):
        in_window = [
            r
            for r in recs
            if preferred_min_sec <= float(r.get("duration_sec", 0.0)) <= preferred_max_sec
        ]
        pool = in_window or recs
        best = min(
            pool,
            key=lambda r: (abs(float(r.get("duration_sec", target_mid)) - target_mid), r["utt_id"]),
        )
        refs[speaker] = best
    return refs


def synthesize_holdout_split(
    cfg_path: Path,
    manifest_path: Path,
    prepared_dir: Path,
    ckpt_path: Path,
    vocab_path: Path,
    synth_dir: Path,
    timings_path: Path,
    split_name: str = "test",
    use_ema: bool = True,
    speed: float = 1.0,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Synthesize hold-out utterances using F5TTSBackend and save WAVs + timings.json."""
    from wstts.app.gradio_demo import F5TTSBackend, TTSService
    from wstts.config import load_config
    from wstts.data.audio_utils import save_audio
    from wstts.text import get_normalizer

    cfg = load_config(cfg_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref_by_speaker = pick_speaker_reference_clips(manifest)
    test_items: list[dict[str, Any]] = manifest["splits"][split_name]
    if max_samples is not None:
        test_items = test_items[:max_samples]

    normalizer = get_normalizer(cfg.text.normalizer, lowercase=cfg.text.lowercase)
    backend = F5TTSBackend(
        model_name=cfg.model.base_model_name,
        ckpt_file=ckpt_path,
        vocab_file=vocab_path,
    )
    service = TTSService(backend=backend, normalizer=normalizer)

    # Pre-load weights and run 1 explicit warmup pass before timed RTF measurement
    backend.ensure_loaded(use_ema=use_ema)
    if ref_by_speaker:
        warm_ref = next(iter(ref_by_speaker.values()))
        warm_t0 = time.perf_counter()
        backend.warmup(
            ref_audio_path=prepared_dir / warm_ref["audio_rel_path"],
            ref_text=normalizer.normalize(str(warm_ref["text"])),
            use_ema=use_ema,
        )
        print(
            f"[remote_eval] Warmup complete in {time.perf_counter() - warm_t0:.2f}s",
            flush=True,
        )

    synth_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    synthesized = 0

    for rec in test_items:
        speaker = str(rec["speaker"])
        utt_id = str(rec["utt_id"])
        ref_rec = ref_by_speaker.get(speaker) or next(iter(ref_by_speaker.values()))
        ref_wav = prepared_dir / ref_rec["audio_rel_path"]
        ref_text = str(ref_rec["text"])

        result = service.run(
            text=str(rec["text"]),
            ref_audio_path=ref_wav,
            ref_text=ref_text,
            speed=speed,
            use_ema=use_ema,
        )
        key = f"{speaker}_{utt_id}"
        save_audio(
            synth_dir / f"{key}.wav",
            result.audio,
            sample_rate=result.sample_rate,
            subtype=cfg.audio.subtype,
        )
        timings[key] = result.inference_sec
        synthesized += 1

    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"synthesized_count": synthesized, "use_ema": use_ema, "split": split_name}


def resolve_checkpoint_file(ckpt_dir: Path, preferred_filename: str | None) -> Path:
    """Resolve explicit or newest checkpoint file inside ckpt_dir."""
    if preferred_filename:
        candidate = ckpt_dir / preferred_filename
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Requested checkpoint not found: {candidate}")

    for default_name in ("model_last.pt", "model_last.safetensors"):
        candidate = ckpt_dir / default_name
        if candidate.is_file():
            return candidate

    candidates = sorted(
        (p for p in ckpt_dir.rglob("*") if p.suffix.lower() in {".pt", ".pth", ".safetensors"}),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")
    return candidates[0]


def upload_eval_artifacts(
    eval_dir: Path,
    repo_id: str,
    run_tag: str,
    upload_synth_wavs: bool = False,
) -> str:
    """Upload evaluation JSONs and HTML A/B report to HF Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    ignore_patterns = [] if upload_synth_wavs else ["synth_test/*"]
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(eval_dir),
        path_in_repo=f"eval/{run_tag}",
        ignore_patterns=ignore_patterns,
        commit_message=f"Upload automated TTS eval & A/B report ({run_tag})",
    )
    return f"https://huggingface.co/{repo_id}/tree/main/eval/{run_tag}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run batch F5-TTS synthesis, Whisper ASR, UTMOS/WavLM, and HTML A/B report."
    )
    parser.add_argument("--config", default="configs/hsb_pilot.yaml")
    parser.add_argument("--repo-url", default=None)
    parser.add_argument(
        "--branch",
        default=None,
        help="Optional git branch (defaults to repository's default branch, e.g. master/main)",
    )
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--dataset-hf-repo", default=None)
    parser.add_argument("--checkpoint-hf-repo", default=None)
    parser.add_argument("--ckpt-filename", default="model_last.pt")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Evaluate pretrained F5TTS_v1_Base (0 training steps) as before-vs-after baseline.",
    )
    parser.add_argument(
        "--gt-ceiling",
        action="store_true",
        help="Run Whisper ASR + UTMOS directly on real human GT WAVs (oracle upper bound).",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=("val", "test"),
        help="Dataset split to evaluate ('val' for checkpoint selection, 'test' for final report).",
    )
    parser.add_argument("--run-tag", default=None, help="Subfolder tag for HF eval upload")
    parser.add_argument("--no-ema", action="store_true", help="Evaluate with use_ema=False")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--upload-synth-wavs", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    start_ts = time.monotonic()
    args = parse_args(argv)
    workdir = Path(args.workdir)
    if args.gt_ceiling:
        default_tag = f"gt_ceiling_{args.split}" if args.split != "test" else "gt_ceiling"
    elif args.baseline:
        default_tag = (
            f"baseline_f5_v1_base_{args.split}"
            if args.split != "test"
            else "baseline_f5_v1_base"
        )
    else:
        default_tag = time.strftime(f"eval_{args.split}_%Y%m%d_%H%M%S")
    run_tag = args.run_tag or default_tag
    eval_dir = workdir / "eval" / run_tag
    ckpt_repo: str | None = args.checkpoint_hf_repo

    try:
        hf_state = "set" if os.environ.get("HF_TOKEN") else "MISSING"
        print(f"[remote_eval] Auth env: HF_TOKEN={hf_state}", flush=True)
        check_gpu_or_fail(allow_cpu=args.dry_run)
        if args.skip_install or args.dry_run:
            repo_dir = Path.cwd()
        else:
            repo_dir = bootstrap_repository(args.repo_url, args.branch, workdir)
            src_dir = repo_dir / "src"
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            importlib.invalidate_caches()

        cfg_path = repo_dir / args.config
        if args.dry_run:
            mode_label = (
                "gt_ceiling"
                if args.gt_ceiling
                else ("baseline" if args.baseline else "finetuned")
            )
            plan = {
                "dry_run": True,
                "mode": mode_label,
                "baseline": args.baseline,
                "gt_ceiling": args.gt_ceiling,
                "config": str(cfg_path),
                "workdir": str(workdir),
                "eval_dir": str(eval_dir),
                "split": args.split,
                "use_ema": not args.no_ema,
                "steps": (
                    [
                        "sync prepared GT dataset from HF Hub to local SSD",
                        "run wstts.eval.roundtrip_asr on real human GT WAVs (ASR ceiling)",
                        "run wstts.eval.acoustic_metrics on real human GT WAVs (UTMOS ceiling)",
                        "upload oracle ceiling JSONs to HF Hub in finally",
                    ]
                    if args.gt_ceiling
                    else [
                        (
                            "download pretrained F5TTS_v1_Base (0 steps) + prepared dataset to SSD"
                            if args.baseline
                            else "sync prepared dataset & fine-tuned checkpoint from HF Hub to SSD"
                        ),
                        "synthesize hold-out test split (ref clips from train only)",
                        "run wstts.eval.roundtrip_asr (WER, CER, Diacritic-ER)",
                        "run wstts.eval.acoustic_metrics (UTMOS, WavLM SpkSim, RTF)",
                        "run wstts.eval.build_ab_report (portable HTML A/B report)",
                        "upload eval artifacts to HF Hub in finally",
                    ]
                ),
            }
            print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
            return 0

        from huggingface_hub import snapshot_download

        from wstts.config import load_config
        from wstts.model.vocab_extend import download_base_f5_assets

        cfg = load_config(cfg_path)
        dataset_repo = args.dataset_hf_repo or cfg.dataset.target_hf_repo_id
        ckpt_repo = args.checkpoint_hf_repo or cfg.model.checkpoint_hf_repo
        if not dataset_repo:
            raise ValueError("Specify --dataset-hf-repo or set dataset.target_hf_repo_id.")
        if not args.baseline and not args.gt_ceiling and not ckpt_repo:
            raise ValueError("Specify --checkpoint-hf-repo or set model.checkpoint_hf_repo.")

        prepared_dir = workdir / "eval_data" / cfg.experiment_name
        ckpt_dir = workdir / "eval_ckpts" / (
            "baseline_f5_v1_base" if args.baseline else cfg.experiment_name
        )
        eval_dir.mkdir(parents=True, exist_ok=True)
        synth_dir = eval_dir / "synth_test"
        timings_path = eval_dir / "timings.json"
        asr_json = eval_dir / "roundtrip_asr.json"
        acoustic_json = eval_dir / "acoustic_metrics.json"
        ab_html = eval_dir / "ab_report.html"

        snapshot_download(repo_id=dataset_repo, repo_type="dataset", local_dir=str(prepared_dir))
        manifest_path = prepared_dir / "splits_manifest.json"

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        if args.gt_ceiling:
            gt_wavs_dir = prepared_dir / "wavs"
            print(
                f"[remote_eval] GT ceiling mode: evaluating real human WAVs in {gt_wavs_dir}",
                flush=True,
            )
            _run(
                [
                    sys.executable,
                    "-m",
                    "wstts.eval.roundtrip_asr",
                    "--config",
                    str(cfg_path),
                    "--manifest",
                    str(manifest_path),
                    "--synth-dir",
                    str(gt_wavs_dir),
                    "--split",
                    args.split,
                    "--output",
                    str(asr_json),
                ],
                cwd=repo_dir,
                env=env,
            )
            _run(
                [
                    sys.executable,
                    "-m",
                    "wstts.eval.acoustic_metrics",
                    "--config",
                    str(cfg_path),
                    "--manifest",
                    str(manifest_path),
                    "--prepared-dir",
                    str(prepared_dir),
                    "--synth-dir",
                    str(gt_wavs_dir),
                    "--split",
                    args.split,
                    "--output",
                    str(acoustic_json),
                ],
                cwd=repo_dir,
                env=env,
            )
            return 0

        if args.baseline:
            print(
                f"[remote_eval] Baseline mode: fetching {cfg.model.hf_base_repo}/"
                f"{cfg.model.base_ckpt_file}",
                flush=True,
            )
            vocab_path, downloaded_ckpt = download_base_f5_assets(
                cfg, cache_dir=ckpt_dir, include_ckpt=True
            )
            assert downloaded_ckpt is not None
            ckpt_path = downloaded_ckpt
        else:
            assert ckpt_repo is not None
            ckpt_patterns = (
                [
                    args.ckpt_filename,
                    f"*{Path(args.ckpt_filename).name}",
                    "vocab.txt",
                    "run_metadata.json",
                ]
                if args.ckpt_filename
                else ["*.safetensors", "*.pt", "*.pth", "vocab.txt", "run_metadata.json"]
            )
            snapshot_download(
                repo_id=ckpt_repo,
                repo_type="model",
                local_dir=str(ckpt_dir),
                allow_patterns=ckpt_patterns,
            )
            ckpt_path = resolve_checkpoint_file(ckpt_dir, args.ckpt_filename)
            vocab_path = ckpt_dir / "vocab.txt"
            if not vocab_path.is_file():
                raise FileNotFoundError(f"Extended vocab.txt missing in {ckpt_dir}")

        synth_summary = synthesize_holdout_split(
            cfg_path=cfg_path,
            manifest_path=manifest_path,
            prepared_dir=prepared_dir,
            ckpt_path=ckpt_path,
            vocab_path=vocab_path,
            synth_dir=synth_dir,
            timings_path=timings_path,
            split_name=args.split,
            use_ema=not args.no_ema,
            speed=args.speed,
            max_samples=args.max_samples,
        )
        print(f"[remote_eval] Synthesis summary: {synth_summary}", flush=True)

        _run(
            [
                sys.executable,
                "-m",
                "wstts.eval.roundtrip_asr",
                "--config",
                str(cfg_path),
                "--manifest",
                str(manifest_path),
                "--synth-dir",
                str(synth_dir),
                "--split",
                args.split,
                "--output",
                str(asr_json),
            ],
            cwd=repo_dir,
            env=env,
        )
        _run(
            [
                sys.executable,
                "-m",
                "wstts.eval.acoustic_metrics",
                "--config",
                str(cfg_path),
                "--manifest",
                str(manifest_path),
                "--prepared-dir",
                str(prepared_dir),
                "--synth-dir",
                str(synth_dir),
                "--timings-json",
                str(timings_path),
                "--split",
                args.split,
                "--output",
                str(acoustic_json),
            ],
            cwd=repo_dir,
            env=env,
        )
        _run(
            [
                sys.executable,
                "-m",
                "wstts.eval.build_ab_report",
                "--config",
                str(cfg_path),
                "--manifest",
                str(manifest_path),
                "--prepared-dir",
                str(prepared_dir),
                "--synth-dir",
                str(synth_dir),
                "--asr-json",
                str(asr_json),
                "--acoustic-json",
                str(acoustic_json),
                "--split",
                args.split,
                "--output",
                str(ab_html),
            ],
            cwd=repo_dir,
            env=env,
        )
        return 0
    finally:
        if not args.dry_run and ckpt_repo and eval_dir.is_dir() and any(eval_dir.iterdir()):
            try:
                url = upload_eval_artifacts(
                    eval_dir=eval_dir,
                    repo_id=ckpt_repo,
                    run_tag=run_tag,
                    upload_synth_wavs=args.upload_synth_wavs,
                )
                print(f"[remote_eval] Uploaded eval artifacts to: {url}", flush=True)
            except Exception as upload_exc:
                print(f"[remote_eval] Warning: HF upload failed: {upload_exc}", flush=True)

        elapsed_min = (time.monotonic() - start_ts) / 60.0
        print(
            f"[remote_eval] Completed in {elapsed_min:.2f} min. Releasing Colab runtime.",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
