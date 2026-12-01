#!/usr/bin/env python3
"""Interactive Gradio demo for West-Slavic TTS (local & Hugging Face Spaces ready).

Run locally (after installing `[train]` or `gradio` + `f5-tts`):
    uv run python app/gradio_app.py --checkpoint MichalSlowakiewicz/hsb-f5-pilot

Or via environment variables (ideal for Hugging Face Spaces):
    WSTTS_CHECKPOINT=MichalSlowakiewicz/hsb-f5-pilot python app/gradio_app.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

# Ensure `src/` is importable when launched directly on Hugging Face Spaces
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wstts.infer import (  # noqa: E402
    ReferencePrompt,
    WestSlavicSynthesizer,
    load_reference_registry,
)

HSB_EXAMPLE_SENTENCES: list[tuple[str, str]] = [
    (
        "1. Powitanie (dź, ć, ě, ń, č, š)",
        "Witajće k nam! Dźensa je rjany, słónčny dźeń w Budyšinje a čisty wětr wěje.",
    ),
    (
        "2. Szkoła i książki (č, ć, ě, ł, š, ź, ž)",
        "Dźěćo čita zajimawu knihu w šuli a łódź jědźe pomału po rěce w žółtym swětle.",
    ),
    (
        "3. Rzeka i przyroda (ř, ě, ó, ł, ń, ž)",
        "Přez rjanu zahrodu a rěku so wětřik ćehnje, a ranny móst swěći nad łučinu.",
    ),
    (
        "4. Kultura górnołużycka (č, ć, ě, ń, ó, ř, š, ź)",
        "Hornjoserbšćina ma bohate narěče, krasne spěwy a wjele słowow z wosebitymi pismikami.",
    ),
    (
        "5. Pełny pangram diakrytyków (wszystkie 10)",
        "Čěske dźěći ćahaja łódź přez rěku, hdźež šumja brězy a wóń kónc dnja wostawa.",
    ),
]


class DemoState:
    """Lazy, crash-safe synthesizer holder for Gradio & HF Spaces."""

    def __init__(
        self,
        checkpoint: str | None = None,
        vocab: str | None = None,
        ckpt_filename: str | None = None,
        language: str = "hsb",
        device: str = "auto",
    ) -> None:
        self.checkpoint = (checkpoint or os.environ.get("WSTTS_CHECKPOINT", "")).strip() or None
        self.vocab = (vocab or os.environ.get("WSTTS_VOCAB", "")).strip() or None
        self.ckpt_filename = (
            ckpt_filename or os.environ.get("WSTTS_CKPT_FILENAME", "")
        ).strip() or None
        self.language = language
        self.device = device
        self.references: dict[str, ReferencePrompt] = load_reference_registry()
        self._engine: WestSlavicSynthesizer | None = None
        self._load_error: str | None = None

    def status_banner(self) -> str:
        if not self.checkpoint:
            return (
                "**Tryb podglądu (brak skonfigurowanego checkpointu).** "
                "Ustaw zmienną środowiskową `WSTTS_CHECKPOINT` lub uruchom z flagą "
                "`--checkpoint <repo_HF_lub_ścieżka>`, aby włączyć syntezę audio."
            )
        if self._load_error:
            return f"**Uwaga (problem z ładowaniem modelu):** `{self._load_error}`"
        return f"**Aktywny checkpoint:** `{self.checkpoint}` (język: `{self.language}`)"

    def get_engine(self) -> tuple[WestSlavicSynthesizer | None, str | None]:
        if not self.checkpoint:
            return None, (
                "Brak skonfigurowanego checkpointu. Podaj `--checkpoint <HF_repo_lub_plik>` "
                "lub ustaw `WSTTS_CHECKPOINT`."
            )
        if self._engine is not None:
            return self._engine, None
        try:
            self._engine = WestSlavicSynthesizer.from_checkpoint(
                checkpoint=self.checkpoint,
                vocab=self.vocab,
                ckpt_filename=self.ckpt_filename,
                language=self.language,
                device=self.device,
            )
            self._load_error = None
            return self._engine, None
        except Exception as exc:
            self._load_error = str(exc)
            return None, f"Nie udało się załadować modelu ({self.checkpoint}): {exc}"


def build_demo(state: DemoState) -> Any:
    """Build the interactive Gradio Blocks interface."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError(
            "Gradio is not installed in the lightweight CPU environment. "
            "Install it with `uv pip install gradio` or `uv sync --extra train`."
        ) from exc

    speaker_choices = [(ref.display_name, key) for key, ref in sorted(state.references.items())]
    default_speaker = "korla" if "korla" in state.references else next(iter(state.references))

    def _preview_speaker(spk_key: str) -> tuple[str | None, str]:
        ref = state.references.get(spk_key)
        if ref is None:
            return None, ""
        return str(ref.audio_path), ref.text

    def _synthesize_preset(
        text: str,
        speaker_key: str,
        nfe_step: int,
        cfg_strength: float,
        speed: float,
        use_ema: bool,
    ) -> tuple[tuple[int, Any] | None, str, str]:
        engine, err = state.get_engine()
        if engine is None:
            return None, "", err or "Model nie jest gotowy."
        try:
            out = engine.synthesize(
                text=text,
                speaker=speaker_key,
                nfe_step=int(nfe_step),
                cfg_strength=float(cfg_strength),
                speed=float(speed),
                use_ema=bool(use_ema),
            )
            info = (
                f"OK | Lektor: {out.speaker} | Długość: {out.duration_sec:.2f}s | "
                f"Inferencja: {out.inference_sec:.2f}s | RTF: {out.rtf:.3f}"
            )
            return (out.sample_rate, out.audio), out.normalized_text, info
        except Exception as exc:
            return None, "", f"Błąd syntezy: {exc}"

    def _synthesize_zeroshot(
        text: str,
        custom_audio: str | None,
        custom_ref_text: str,
        nfe_step: int,
        cfg_strength: float,
        speed: float,
        use_ema: bool,
    ) -> tuple[tuple[int, Any] | None, str, str]:
        if not custom_audio:
            return None, "", "Wgraj lub nagraj własną próbkę głosu (3–10 s WAV)."
        engine, err = state.get_engine()
        if engine is None:
            return None, "", err or "Model nie jest gotowy."
        try:
            out = engine.synthesize(
                text=text,
                ref_audio=custom_audio,
                ref_text=custom_ref_text,
                nfe_step=int(nfe_step),
                cfg_strength=float(cfg_strength),
                speed=float(speed),
                use_ema=bool(use_ema),
            )
            info = (
                f"OK | Zero-Shot Clone | Długość: {out.duration_sec:.2f}s | "
                f"Inferencja: {out.inference_sec:.2f}s | RTF: {out.rtf:.3f}"
            )
            return (out.sample_rate, out.audio), out.normalized_text, info
        except Exception as exc:
            return None, "", f"Błąd syntezy Zero-Shot: {exc}"

    init_audio, init_ref_text = _preview_speaker(default_speaker)

    with gr.Blocks(title="West-Slavic F5-TTS — Upper Sorbian Pilot") as demo:
        gr.Markdown(
            "# West-Slavic TTS (F5-TTS) — Pilotaż Górnołużycki (`hsb`)\n"
            "Otwarty pipeline fine-tuningu F5-TTS z rozszerzonym słownikiem diakrytyków "
            "(`č, ć, ě, ł, ń, ó, ř, š, ź, ž`) i klonowaniem głosu zero-shot."
        )
        gr.Markdown(state.status_banner())

        text_input = gr.Textbox(
            label="Tekst do syntezy (język górnołużycki / hsb)",
            value=HSB_EXAMPLE_SENTENCES[0][1],
            lines=3,
        )

        with gr.Row():
            for label, sentence in HSB_EXAMPLE_SENTENCES:
                btn = gr.Button(label, size="sm")
                btn.click(lambda s=sentence: s, outputs=[text_input])

        with (
            gr.Accordion("Zaawansowane ustawienia (NFE / CFG / tempo)", open=False),
            gr.Row(),
        ):
                nfe_slider = gr.Slider(8, 64, value=32, step=4, label="NFE steps")
                cfg_slider = gr.Slider(0.5, 4.0, value=2.0, step=0.1, label="CFG strength")
                speed_slider = gr.Slider(0.7, 1.3, value=1.0, step=0.05, label="Speed")
                ema_chk = gr.Checkbox(value=True, label="Użyj wag EMA")

        with gr.Tabs():
            with gr.Tab("Predefiniowany lektor (Korla / Cyril)"):
                with gr.Row():
                    with gr.Column():
                        speaker_dd = gr.Dropdown(
                            choices=speaker_choices,
                            value=default_speaker,
                            label="Wybierz natywnego lektora (próbki ze splitu train)",
                        )
                        ref_preview = gr.Audio(
                            value=init_audio,
                            label="Podgląd głosu referencyjnego",
                            interactive=False,
                        )
                        ref_text_view = gr.Textbox(
                            value=init_ref_text,
                            label="Transkrypcja próbki referencyjnej",
                            interactive=False,
                        )
                        preset_btn = gr.Button("Syntezuj (wybrany lektor)", variant="primary")
                    with gr.Column():
                        preset_audio_out = gr.Audio(label="Wygenerowane audio (24 kHz)")
                        preset_norm_out = gr.Textbox(
                            label="Znormalizowany tekst", interactive=False
                        )
                        preset_status = gr.Textbox(label="Status / metryki", interactive=False)

                speaker_dd.change(
                    _preview_speaker,
                    inputs=[speaker_dd],
                    outputs=[ref_preview, ref_text_view],
                )
                preset_btn.click(
                    _synthesize_preset,
                    inputs=[text_input, speaker_dd, nfe_slider, cfg_slider, speed_slider, ema_chk],
                    outputs=[preset_audio_out, preset_norm_out, preset_status],
                )

            with gr.Tab("Własne nagranie (Zero-Shot Voice Cloning)"):
                with gr.Row():
                    with gr.Column():
                        custom_audio_in = gr.Audio(
                            label="Wgraj lub nagraj próbkę swojego głosu (3–10 s WAV)",
                            type="filepath",
                        )
                        custom_ref_text = gr.Textbox(
                            label="Transkrypcja Twojej próbki (opcjonalnie, poprawia jakość)",
                            lines=2,
                        )
                        zs_btn = gr.Button("Sklonuj głos i syntezuj", variant="primary")
                    with gr.Column():
                        zs_audio_out = gr.Audio(label="Wygenerowane audio (24 kHz)")
                        zs_norm_out = gr.Textbox(label="Znormalizowany tekst", interactive=False)
                        zs_status = gr.Textbox(label="Status / metryki", interactive=False)

                zs_btn.click(
                    _synthesize_zeroshot,
                    inputs=[
                        text_input,
                        custom_audio_in,
                        custom_ref_text,
                        nfe_slider,
                        cfg_slider,
                        speed_slider,
                        ema_chk,
                    ],
                    outputs=[zs_audio_out, zs_norm_out, zs_status],
                )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch West-Slavic TTS Gradio demo.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="HF Hub repo ID or local checkpoint path (or set WSTTS_CHECKPOINT).",
    )
    parser.add_argument("--vocab", default=None, help="Optional explicit vocab.txt path.")
    parser.add_argument("--ckpt-filename", default=None, help="Optional checkpoint filename.")
    parser.add_argument("--language", default="hsb")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    state = DemoState(
        checkpoint=args.checkpoint,
        vocab=args.vocab,
        ckpt_filename=args.ckpt_filename,
        language=args.language,
        device=args.device,
    )
    demo = build_demo(state)
    demo.launch(server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
