#!/usr/bin/env python3
"""Remote Colab runner to benchmark external Korla/tts-modele (Coqui VITS) on our hold-out split.

Evaluates the existing Upper Sorbian Coqui VITS voices (`korla` and `cyril`) from
`Korla/tts-modele` using the EXACT same hold-out utterances, round-trip Whisper-HSB ASR,
UTMOS, WavLM speaker similarity, and RTF methodology as `scripts/remote_eval.py`.

Intended invocation (internal benchmark):
    colab run --gpu L4 --timeout 0 --env "HF_TOKEN=$env:HF_TOKEN" `
        scripts/remote_eval_external.py `
        --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git `
        --config configs/hsb_v2_full.yaml `
        --dataset-hf-repo MichalSlowakiewicz/hsb-f5-prepared-v2 `
        --output-hf-repo MichalSlowakiewicz/hsb-f5-v2 `
        --split test `
        --upload-synth-wavs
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
DEFAULT_EXTERNAL_REPO = "Korla/tts-modele"

# Default per-speaker file mapping inside Korla/tts-modele
DEFAULT_SPEAKER_ASSETS: dict[str, dict[str, str]] = {
    "korla": {
        "model": "korla/model.pth",
        "config": "korla/config.json",
        "speakers": "korla/speakers.pth",
    },
    "cyril": {
        "model": "cyril/model.pth",
        "config": "cyril/config.json",
        "speakers": "cyril/speakers.pth",
    },
}


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run subprocess while streaming stdout+stderr through sys.stdout (visible in colab run)."""
    print(f"[remote_eval_external] $ {' '.join(cmd)}", flush=True)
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
        print(f"[remote_eval_external] Allocated GPU: {res.stdout.strip()}", flush=True)
    except Exception as exc:
        if allow_cpu:
            print(
                "[remote_eval_external] Running without GPU (--dry-run / CPU allowed).",
                flush=True,
            )
            return
        raise RuntimeError(
            "No NVIDIA GPU detected on Colab VM. Aborting immediately to save compute units."
        ) from exc


def bootstrap_repository(repo_url: str | None, branch: str | None, workdir: Path) -> Path:
    """Clone or reuse repo on Colab SSD and install our [train] deps + coqui-tts."""
    if (Path.cwd() / "pyproject.toml").is_file() and (Path.cwd() / "src" / "wstts").is_dir():
        repo_dir = Path.cwd()
        print(f"[remote_eval_external] Using existing local checkout: {repo_dir}", flush=True)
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
    _run([sys.executable, "-m", "pip", "install", "coqui-tts"], cwd=repo_dir)
    return repo_dir


def patch_coqui_config_speakers(
    config_path: Path,
    speakers_path: Path,
    output_path: Path,
) -> Path:
    """Rewrite hardcoded relative `speakers_file` paths in Coqui VITS config.json to local paths."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    resolved_spk = str(speakers_path.resolve())
    if "speakers_file" in raw and raw["speakers_file"]:
        raw["speakers_file"] = resolved_spk
    model_args = raw.get("model_args")
    if isinstance(model_args, dict) and model_args.get("speakers_file"):
        model_args["speakers_file"] = resolved_spk
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _cuda_sync() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def synthesize_with_korla_coqui(
    *,
    external_repo_id: str,
    manifest_path: Path,
    models_dir: Path,
    synth_dir: Path,
    timings_path: Path,
    split_name: str = "test",
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Download Korla/tts-modele Coqui VITS voices and synthesize all hold-out utterances."""
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from TTS.utils.synthesizer import Synthesizer

    from wstts.data.audio_utils import save_audio

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["splits"][split_name]
    if max_samples is not None:
        records = records[:max_samples]

    needed_speakers = sorted({str(r["speaker"]).lower() for r in records})
    use_cuda = torch.cuda.is_available()

    synthesizers: dict[str, tuple[Any, str | None]] = {}
    for spk in needed_speakers:
        assets = DEFAULT_SPEAKER_ASSETS.get(spk) or DEFAULT_SPEAKER_ASSETS["korla"]
        print(
            f"[remote_eval_external] Downloading Coqui VITS assets for '{spk}' "
            f"from '{external_repo_id}'...",
            flush=True,
        )
        model_path = Path(
            hf_hub_download(
                repo_id=external_repo_id,
                repo_type="model",
                filename=assets["model"],
                local_dir=str(models_dir),
            )
        )
        cfg_path = Path(
            hf_hub_download(
                repo_id=external_repo_id,
                repo_type="model",
                filename=assets["config"],
                local_dir=str(models_dir),
            )
        )
        spk_path = Path(
            hf_hub_download(
                repo_id=external_repo_id,
                repo_type="model",
                filename=assets["speakers"],
                local_dir=str(models_dir),
            )
        )
        patched_cfg = patch_coqui_config_speakers(
            config_path=cfg_path,
            speakers_path=spk_path,
            output_path=models_dir / f"{spk}_config_patched.json",
        )

        synth = Synthesizer(
            tts_checkpoint=str(model_path),
            tts_config_path=str(patched_cfg),
            use_cuda=use_cuda,
        )
        speaker_name: str | None = None
        spk_mgr = getattr(synth.tts_model, "speaker_manager", None)
        if spk_mgr is not None and getattr(spk_mgr, "speaker_names", None):
            speaker_name = str(spk_mgr.speaker_names[0])

        # Explicit 1-sentence warmup before RTF measurement
        warm_t0 = time.perf_counter()
        _ = synth.tts(text="Witajće k nam.", speaker_name=speaker_name)
        _cuda_sync()
        print(
            f"[remote_eval_external] Coqui VITS '{spk}' ready (speaker_name={speaker_name}, "
            f"warmup={time.perf_counter() - warm_t0:.2f}s)",
            flush=True,
        )
        synthesizers[spk] = (synth, speaker_name)

    synth_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    synthesized = 0

    for rec in records:
        speaker = str(rec["speaker"]).lower()
        utt_id = str(rec["utt_id"])
        text = str(rec["text"]).strip()
        synth, speaker_name = synthesizers[speaker]

        _cuda_sync()
        t0 = time.perf_counter()
        wav = synth.tts(text=text, speaker_name=speaker_name)
        _cuda_sync()
        elapsed = max(time.perf_counter() - t0, 1e-6)

        arr = np.asarray(wav, dtype=np.float32)
        sr = int(getattr(synth, "output_sample_rate", 22050))
        key = f"{speaker}_{utt_id}"
        save_audio(synth_dir / f"{key}.wav", arr, sample_rate=sr, subtype="PCM_16")
        timings[key] = round(elapsed, 4)
        synthesized += 1

    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "external_repo_id": external_repo_id,
        "synthesized_count": synthesized,
        "split": split_name,
        "speakers": needed_speakers,
    }


def upload_eval_artifacts(
    eval_dir: Path,
    repo_id: str,
    run_tag: str,
    upload_synth_wavs: bool = False,
) -> str:
    """Upload external benchmark evaluation artifacts to HF Hub."""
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
        commit_message=f"Upload external Coqui VITS benchmark ({run_tag})",
    )
    return f"https://huggingface.co/{repo_id}/tree/main/eval/{run_tag}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark external Korla/tts-modele Coqui VITS on our frozen hold-out split."
    )
    parser.add_argument("--config", default="configs/hsb_v2_full.yaml")
    parser.add_argument("--repo-url", default=None)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--dataset-hf-repo", default="MichalSlowakiewicz/hsb-f5-prepared-v2")
    parser.add_argument("--external-hf-repo", default=DEFAULT_EXTERNAL_REPO)
    parser.add_argument(
        "--output-hf-repo",
        default="MichalSlowakiewicz/hsb-f5-v2",
        help="HF model repo where eval/{run_tag} artifacts will be uploaded.",
    )
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--upload-synth-wavs", action="store_true")
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    start_ts = time.monotonic()
    args = parse_args(argv)
    workdir = Path(args.workdir)
    run_tag = args.run_tag or (
        f"external_korla_coqui_vits_{args.split}"
        if args.split != "test"
        else "external_korla_coqui_vits"
    )
    eval_dir = workdir / "eval" / run_tag

    try:
        hf_state = "set" if os.environ.get("HF_TOKEN") else "MISSING"
        print(f"[remote_eval_external] Auth env: HF_TOKEN={hf_state}", flush=True)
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
            plan = {
                "dry_run": True,
                "external_hf_repo": args.external_hf_repo,
                "dataset_hf_repo": args.dataset_hf_repo,
                "output_hf_repo": args.output_hf_repo,
                "split": args.split,
                "run_tag": run_tag,
                "speaker_assets": DEFAULT_SPEAKER_ASSETS,
            }
            print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
            return 0

        from huggingface_hub import snapshot_download

        prepared_dir = workdir / "eval_data" / "prepared"
        models_dir = workdir / "external_models" / "korla_coqui_vits"
        eval_dir.mkdir(parents=True, exist_ok=True)
        synth_dir = eval_dir / "synth_test"
        timings_path = eval_dir / "timings.json"
        asr_json = eval_dir / "roundtrip_asr.json"
        acoustic_json = eval_dir / "acoustic_metrics.json"
        ab_html = eval_dir / "ab_report.html"

        snapshot_download(
            repo_id=args.dataset_hf_repo,
            repo_type="dataset",
            local_dir=str(prepared_dir),
        )
        manifest_path = prepared_dir / "splits_manifest.json"

        synth_summary = synthesize_with_korla_coqui(
            external_repo_id=args.external_hf_repo,
            manifest_path=manifest_path,
            models_dir=models_dir,
            synth_dir=synth_dir,
            timings_path=timings_path,
            split_name=args.split,
            max_samples=args.max_samples,
        )
        print(f"[remote_eval_external] Synthesis summary: {synth_summary}", flush=True)

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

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
        has_artifacts = eval_dir.is_dir() and any(eval_dir.iterdir())
        if not args.dry_run and args.output_hf_repo and has_artifacts:
            try:
                url = upload_eval_artifacts(
                    eval_dir=eval_dir,
                    repo_id=args.output_hf_repo,
                    run_tag=run_tag,
                    upload_synth_wavs=args.upload_synth_wavs,
                )
                print(f"[remote_eval_external] Uploaded eval artifacts to: {url}", flush=True)
            except Exception as upload_exc:
                print(f"[remote_eval_external] Warning: HF upload failed: {upload_exc}", flush=True)

        elapsed_min = (time.monotonic() - start_ts) / 60.0
        print(
            f"[remote_eval_external] Completed in {elapsed_min:.2f} min. Releasing Colab runtime.",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
