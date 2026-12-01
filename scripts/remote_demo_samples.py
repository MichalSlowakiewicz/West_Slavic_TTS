#!/usr/bin/env python3
"""Standalone Google Colab CLI script to synthesize 3 listening samples (short, medium, long).

Runs cheaply on a T4 GPU (~1-2 min), synthesizes short/medium/long Upper Sorbian samples
using `wstts.infer.WestSlavicSynthesizer` + bundled `assets/refs/` prompts, generates a
portable HTML player (`demo_samples.html`), and uploads WAVs + HTML to HF Hub under
`demo_samples/<run_tag>/` so you can listen directly in the HF UI or download locally.

Example invocation:
    colab run --gpu T4 --timeout 0 --env "HF_TOKEN=$HF_TOKEN" \
        scripts/remote_demo_samples.py \
        --repo-url https://github.com/MichalSlowakiewicz/West_Slavic_TTS.git \
        --checkpoint-hf-repo MichalSlowakiewicz/hsb-f5-pilot \
        --ckpt-filename model_last.pt \
        --speaker korla
"""

from __future__ import annotations

import argparse
import base64
import html
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_WORKDIR = Path("/content/work")

DEMO_PROMPTS: dict[str, list[tuple[str, str, str]]] = {
    "hsb": [
        (
            "01_short",
            "Krótka (~3 s)",
            "Witajće k nam! Dźensa je rjany, słónčny dźeń.",
        ),
        (
            "02_medium",
            "Średnia (~6–7 s)",
            "Dźěćo čita zajimawu knihu w šuli, a łódź jědźe pomału po rěce w žółtym swětle.",
        ),
        (
            "03_long",
            "Długa (~12–14 s)",
            (
                "Přez rjanu zahrodu a rěku so wětřik ćehnje, čěske dźěći ćahaja łódź "
                "přez rěku, hdźež šumja brězy, a wóń kónc dnja nad łučinu wostawa, "
                "dokelž je hornjoserbšćina bohata a krasna rěč."
            ),
        ),
    ],
    "szl": [
        ("01_short", "Krótka", "Witejcie! Dzisioj je gryfno pogodã na Ślōnsku."),
        (
            "02_medium",
            "Średnia",
            "Ôjcowie godali po ślōnsku ôd zawdy, a my niy zapōmnymy tyj piyknyj godki.",
        ),
        (
            "03_long",
            "Długa",
            (
                "Na Ślōnsku ôd rana świyci słōńce, bajtle grajōm na placu, a sōmsiadzi "
                "rzōndzōm ze sobōm przy kawie i kołŏczu ze posypkōm."
            ),
        ),
    ],
}


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    """Run subprocess while streaming stdout+stderr through sys.stdout."""
    print(f"[remote_demo] $ {' '.join(cmd)}", flush=True)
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
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[remote_demo] Allocated GPU: {res.stdout.strip()}", flush=True)
    except Exception as exc:
        if allow_cpu:
            print("[remote_demo] Running without GPU (--dry-run).", flush=True)
            return
        raise RuntimeError("No NVIDIA GPU detected on Colab VM.") from exc


def bootstrap_repository(repo_url: str | None, branch: str | None, workdir: Path) -> Path:
    if (Path.cwd() / "pyproject.toml").is_file() and (Path.cwd() / "src" / "wstts").is_dir():
        repo_dir = Path.cwd()
    else:
        url = repo_url or os.environ.get("WSTTS_REPO_URL")
        if not url:
            raise ValueError("Pass --repo-url or set WSTTS_REPO_URL.")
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


def _build_demo_html(
    title: str,
    rows: list[dict[str, Any]],
) -> str:
    cards: list[str] = []
    for row in rows:
        wav_bytes = Path(row["wav_path"]).read_bytes()
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        cards.append(
            f"""
            <div class="card">
              <div class="meta">
                <b>{html.escape(row["label"])}</b> · speaker:
                <code>{html.escape(row["speaker"])}</code> ·
                {row["duration_sec"]:.2f}s · RTF={row["rtf"]:.3f}
              </div>
              <p>{html.escape(row["text"])}</p>
              <audio controls src="data:audio/wav;base64,{b64}"></audio>
            </div>
            """
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      font-family: system-ui, sans-serif;
      background: #0f172a;
      color: #f8fafc;
      padding: 28px;
    }}
    .wrap {{ max-width: 860px; margin: 0 auto; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px;
             padding: 16px; margin-bottom: 14px; }}
    .meta {{ color: #94a3b8; font-size: 0.85rem; margin-bottom: 8px; }}
    code {{ color: #38bdf8; }}
    audio {{ width: 100%; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{html.escape(title)}</h1>
    {"".join(cards)}
  </div>
</body>
</html>
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize short, medium, and long demo WAVs on Colab T4/L4."
    )
    parser.add_argument("--repo-url", default=None)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--checkpoint-hf-repo", required=True)
    parser.add_argument("--ckpt-filename", default="model_last.pt")
    parser.add_argument("--speaker", default="korla", help="korla, cyril, or all")
    parser.add_argument("--language", default="hsb")
    parser.add_argument("--nfe", type=int, default=32)
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip automatic Whisper HSB round-trip ASR + UTMOS + WavLM verification.",
    )
    parser.add_argument(
        "--dual-asr",
        action="store_true",
        help="Also cross-check with Korla/whisper-large-v3-turbo-hsb-v1 as second ASR.",
    )
    parser.add_argument(
        "--asr-model",
        default="zalozbadev/whisper-large-v3-turbo-hsb-aug-v2",
        help="Primary Whisper ASR model for round-trip intelligibility verification.",
    )
    parser.add_argument(
        "--secondary-asr-model",
        default="Korla/whisper-large-v3-turbo-hsb-v1",
        help="Secondary Whisper ASR model when --dual-asr is enabled.",
    )
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    start_ts = time.monotonic()
    args = parse_args(argv)
    workdir = Path(args.workdir)
    ckpt_slug = Path(args.ckpt_filename).stem
    ema_slug = "noema" if args.no_ema else "ema"
    run_tag = args.run_tag or f"{ckpt_slug}_{ema_slug}_{args.speaker}"
    out_dir = workdir / "demo_samples" / run_tag

    try:
        hf_state = "set" if os.environ.get("HF_TOKEN") else "MISSING"
        print(f"[remote_demo] Auth env: HF_TOKEN={hf_state}", flush=True)
        check_gpu_or_fail(allow_cpu=args.dry_run)

        speakers = ["korla", "cyril"] if args.speaker == "all" else [args.speaker]
        prompts = DEMO_PROMPTS.get(args.language, DEMO_PROMPTS["hsb"])

        if args.dry_run:
            plan = {
                "dry_run": True,
                "checkpoint_hf_repo": args.checkpoint_hf_repo,
                "ckpt_filename": args.ckpt_filename,
                "use_ema": not args.no_ema,
                "verify_asr": not args.skip_verify,
                "dual_asr": args.dual_asr,
                "primary_asr": args.asr_model,
                "speakers": speakers,
                "prompts": [{"id": pid, "label": lbl, "text": txt} for pid, lbl, txt in prompts],
                "upload_path_in_repo": f"demo_samples/{run_tag}",
            }
            print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
            return 0

        repo_dir = (
            Path.cwd()
            if args.skip_install
            else bootstrap_repository(args.repo_url, args.branch, workdir)
        )
        src_dir = repo_dir / "src"
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        importlib.invalidate_caches()

        from huggingface_hub import HfApi

        from wstts.infer import WestSlavicSynthesizer

        out_dir.mkdir(parents=True, exist_ok=True)
        engine = WestSlavicSynthesizer.from_checkpoint(
            checkpoint=args.checkpoint_hf_repo,
            ckpt_filename=args.ckpt_filename,
            language=args.language,
            refs_json=repo_dir / "assets" / "refs" / "refs.json",
        )

        rows: list[dict[str, Any]] = []
        for spk in speakers:
            for pid, label, text in prompts:
                wav_path = out_dir / f"{pid}_{spk}.wav"
                res = engine.synthesize(
                    text=text,
                    speaker=spk,
                    nfe_step=args.nfe,
                    cfg_strength=args.cfg,
                    speed=args.speed,
                    use_ema=not args.no_ema,
                    output_path=wav_path,
                )
                print(
                    f"[remote_demo] Generated {wav_path.name} "
                    f"({res.duration_sec:.2f}s, RTF={res.rtf:.3f})",
                    flush=True,
                )
                rows.append(
                    {
                        "id": pid,
                        "label": label,
                        "speaker": spk,
                        "text": res.normalized_text,
                        "wav_path": str(wav_path),
                        "duration_sec": res.duration_sec,
                        "rtf": res.rtf,
                    }
                )

        html_path = out_dir / "demo_samples.html"
        if not args.skip_verify:
            from wstts.eval.acoustic_metrics import AcousticMetricsEvaluator
            from wstts.eval.roundtrip_asr import WhisperRoundTripEvaluator
            from wstts.eval.verify_samples import (
                VerifiedSampleRow,
                render_verified_demo_html,
                score_demo_sample,
                verified_rows_to_json_dict,
            )
            from wstts.text import get_normalizer

            norm = get_normalizer(args.language)
            asr_primary = WhisperRoundTripEvaluator(
                primary_model_id=args.asr_model,
                fallback_model_id=args.secondary_asr_model,
            )
            loaded_primary = asr_primary.load()

            asr_secondary: WhisperRoundTripEvaluator | None = None
            loaded_secondary: str | None = None
            if args.dual_asr:
                asr_secondary = WhisperRoundTripEvaluator(
                    primary_model_id=args.secondary_asr_model
                )
                loaded_secondary = asr_secondary.load()

            acoustic = AcousticMetricsEvaluator()
            verified_rows: list[VerifiedSampleRow] = []
            for row in rows:
                wav_p = Path(row["wav_path"])
                ref_p = engine.references[row["speaker"]].audio_path
                hyp1 = asr_primary.transcribe_file(wav_p)
                hyp2 = asr_secondary.transcribe_file(wav_p) if asr_secondary else None
                utmos_val = acoustic.score_utmos(wav_p)
                spk_sim = acoustic.score_speaker_similarity(ref_p, wav_p)

                vrow = score_demo_sample(
                    sample_id=row["id"],
                    label=row["label"],
                    speaker=row["speaker"],
                    intended_text=row["text"],
                    wav_path=wav_p,
                    duration_sec=row["duration_sec"],
                    rtf=row["rtf"],
                    asr_primary_text=hyp1,
                    asr_secondary_text=hyp2,
                    normalizer=norm,
                    target_diacritics=norm.diacritics,
                    utmos=utmos_val,
                    speaker_similarity=spk_sim,
                )
                print(
                    f"[remote_demo] Verify {wav_p.name}: {vrow.verdict} | "
                    f"WER={vrow.wer*100:.1f}% CER={vrow.cer*100:.1f}% "
                    f"DER={(vrow.diacritic_error_rate or 0.0)*100:.1f}% "
                    f"UTMOS={vrow.utmos} SpkSim={vrow.speaker_similarity}",
                    flush=True,
                )
                verified_rows.append(vrow)

            (out_dir / "verified_demo.json").write_text(
                json.dumps(
                    verified_rows_to_json_dict(
                        verified_rows,
                        primary_asr_id=loaded_primary,
                        secondary_asr_id=loaded_secondary,
                    ),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            html_path.write_text(
                render_verified_demo_html(
                    title=(
                        f"HSB F5-TTS Verified Demo ({args.ckpt_filename}, "
                        f"use_ema={not args.no_ema})"
                    ),
                    rows=verified_rows,
                    primary_asr_id=loaded_primary,
                    secondary_asr_id=loaded_secondary,
                ),
                encoding="utf-8",
            )
        else:
            html_path.write_text(
                _build_demo_html(
                    title=(
                        f"HSB F5-TTS Demo Samples ({args.ckpt_filename}, "
                        f"use_ema={not args.no_ema})"
                    ),
                    rows=rows,
                ),
                encoding="utf-8",
            )

        api = HfApi()
        api.upload_folder(
            repo_id=args.checkpoint_hf_repo,
            repo_type="model",
            folder_path=str(out_dir),
            path_in_repo=f"demo_samples/{run_tag}",
            commit_message=f"Upload quick demo listening samples ({run_tag})",
        )
        print(
            f"[remote_demo] Uploaded samples to: "
            f"https://huggingface.co/{args.checkpoint_hf_repo}/tree/main/demo_samples/{run_tag}",
            flush=True,
        )
        return 0
    finally:
        elapsed_min = (time.monotonic() - start_ts) / 60.0
        print(
            f"[remote_demo] Completed in {elapsed_min:.2f} min. Releasing Colab runtime.",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
