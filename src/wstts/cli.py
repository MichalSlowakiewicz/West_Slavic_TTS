"""Lightweight CLI entrypoint for West-Slavic TTS (`wstts synth ...`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from wstts.infer import WestSlavicSynthesizer, load_reference_registry


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level `wstts` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="wstts",
        description="West-Slavic TTS inference CLI (Upper Sorbian pilot -> Silesian flagship).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    synth_p = sub.add_parser("synth", help="Synthesize speech to a 24 kHz mono WAV file.")
    synth_p.add_argument("--text", required=True, help="Input text to synthesize (UTF-8).")
    synth_p.add_argument(
        "--checkpoint",
        required=True,
        help="Local checkpoint path/dir or Hugging Face Hub repo ID (e.g. user/hsb-f5-pilot).",
    )
    synth_p.add_argument("--out", required=True, help="Output WAV file path.")
    synth_p.add_argument(
        "--speaker",
        default="korla",
        help="Bundled reference speaker preset from assets/refs/refs.json (default: korla).",
    )
    synth_p.add_argument("--ref-audio", default=None, help="Optional custom reference WAV path.")
    synth_p.add_argument("--ref-text", default=None, help="Optional transcript for --ref-audio.")
    synth_p.add_argument("--vocab", default=None, help="Optional explicit vocab.txt path.")
    synth_p.add_argument(
        "--ckpt-filename",
        default=None,
        help="Optional specific checkpoint filename inside dir or HF repo (e.g. model_last.pt).",
    )
    synth_p.add_argument("--language", default="hsb", help="Text normalizer code (hsb | szl).")
    synth_p.add_argument(
        "--nfe", type=int, default=32, help="Flow-matching NFE steps (default: 32)."
    )
    synth_p.add_argument(
        "--cfg", type=float, default=2.0, help="Classifier-free guidance strength (default: 2.0)."
    )
    synth_p.add_argument("--speed", type=float, default=1.0, help="Speaking rate (default: 1.0).")
    synth_p.add_argument(
        "--no-ema",
        action="store_true",
        help="Use raw model weights instead of EMA (useful for early checkpoints).",
    )
    synth_p.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cuda, cpu (default: auto).",
    )

    spk_p = sub.add_parser("speakers", help="List bundled reference speakers in assets/refs/.")
    spk_p.add_argument("--refs-json", default=None, help="Optional custom refs.json path.")
    return parser


def main(
    argv: Sequence[str] | None = None,
    synthesizer: WestSlavicSynthesizer | None = None,
) -> int:
    """CLI entrypoint (`uv run wstts ...`)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "speakers":
        refs = load_reference_registry(args.refs_json)
        for key, prompt in sorted(refs.items()):
            print(
                f"{key:8s} | {prompt.duration_sec:4.2f}s | {prompt.audio_path.name} "
                f"| {prompt.text}"
            )
        return 0

    if args.command == "synth":
        engine = synthesizer or WestSlavicSynthesizer.from_checkpoint(
            checkpoint=args.checkpoint,
            vocab=args.vocab,
            ckpt_filename=args.ckpt_filename,
            language=args.language,
            device=args.device,
        )
        res = engine.synthesize(
            text=args.text,
            speaker=None if args.ref_audio else args.speaker,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            nfe_step=args.nfe,
            cfg_strength=args.cfg,
            speed=args.speed,
            use_ema=not args.no_ema,
            output_path=args.out,
        )
        print(
            f"Saved {res.output_path} | duration={res.duration_sec:.2f}s "
            f"| infer={res.inference_sec:.2f}s | RTF={res.rtf:.3f} | text={res.normalized_text}"
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
