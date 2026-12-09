"""Gradio demo for West-Slavic TTS (Stage 1) and PL->SZL Speech-to-Speech (Stage 2 skeleton)."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from wstts.config import ExperimentConfig, load_config
from wstts.eval.acoustic_metrics import compute_rtf
from wstts.text import TextNormalizer, get_normalizer

DEFAULT_EXAMPLES: dict[str, list[str]] = {
    "hsb": [
        "Witajće k nam! Dźensa je rjany, słónčny dźeń w Budyšinje.",
        "Dźěćo čita zajimawu knihu w šuli a wuknje hornjoserbšćinu.",
        "Łódź jědźe po rěce a ptački spěwaja w zahrodźe.",
    ],
    "szl": [
        "Witejcie! Dzisioj je gryfno pogodã na Ślōnsku.",
        "Ôjcowie godali po ślōnsku ôd zawdy, a my niy zapōmnymy tyj godki.",
        "Na placu stojōm bajtle i grajōm we bal.",
    ],
}


@dataclass(frozen=True)
class SynthesisResult:
    """Output of a single TTS synthesis call."""

    audio: NDArray[np.float32]
    sample_rate: int
    normalized_text: str
    duration_sec: float
    inference_sec: float
    rtf: float


@dataclass(frozen=True)
class SpeechToSpeechResult:
    """Output of the Stage 2 PL -> Target Language Speech-to-Speech pipeline."""

    source_text_pl: str
    translated_text: str
    synthesis: SynthesisResult


class TTSBackend(Protocol):
    """Protocol for zero-shot voice-cloning TTS inference backends."""

    def synthesize(
        self,
        text: str,
        ref_audio_path: str | Path,
        ref_text: str,
        speed: float = 1.0,
        use_ema: bool = True,
    ) -> tuple[NDArray[np.float32], int]: ...


class ASRBackend(Protocol):
    """Protocol for Polish Speech-to-Text (Stage 2: faster-whisper)."""

    def transcribe(self, audio_path: str | Path) -> str: ...


class MTBackend(Protocol):
    """Protocol for PL -> Target Language translation (Stage 2: TranslateGemma)."""

    def translate(self, polish_text: str) -> str: ...


def _cuda_synchronize() -> None:
    """Synchronize active CUDA device when PyTorch CUDA is available."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _release_cuda_cache() -> None:
    """Free VRAM held by an inactive model variant."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class F5TTSBackend:
    """Lazy F5-TTS inference backend supporting custom extended vocab and use_ema toggle."""

    def __init__(
        self,
        model_name: str,
        ckpt_file: str | Path,
        vocab_file: str | Path,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.ckpt_file = str(ckpt_file)
        self.vocab_file = str(vocab_file)
        self.device = device
        self._active_use_ema: bool | None = None
        self._active_model: Any = None

    def _effective_use_ema(self, requested_use_ema: bool) -> bool:
        if Path(self.ckpt_file).suffix.lower() == ".safetensors":
            return True
        return requested_use_ema

    def _get_model(self, use_ema: bool) -> Any:
        effective = self._effective_use_ema(use_ema)
        if self._active_model is not None and self._active_use_ema == effective:
            return self._active_model

        if self._active_model is not None:
            self._active_model = None
            self._active_use_ema = None
            _release_cuda_cache()

        from f5_tts.api import F5TTS

        self._active_model = F5TTS(
            model=self.model_name,
            ckpt_file=self.ckpt_file,
            vocab_file=self.vocab_file,
            device=self.device,
            use_ema=effective,
        )
        self._active_use_ema = effective
        return self._active_model

    def ensure_loaded(self, use_ema: bool = True) -> None:
        """Load requested weights before timing starts."""
        self._get_model(use_ema=use_ema)

    def warmup(self, ref_audio_path: str | Path, ref_text: str, use_ema: bool = True) -> None:
        """Run one short warmup pass so first-utterance RTF excludes CUDA cold start."""
        model = self._get_model(use_ema=use_ema)
        model.infer(
            ref_file=str(ref_audio_path),
            ref_text=ref_text,
            gen_text="Witajće.",
            nfe_step=8,
            speed=1.0,
        )
        _cuda_synchronize()

    def synthesize(
        self,
        text: str,
        ref_audio_path: str | Path,
        ref_text: str,
        speed: float = 1.0,
        use_ema: bool = True,
    ) -> tuple[NDArray[np.float32], int]:
        model = self._get_model(use_ema=use_ema)
        wav, sr, _ = model.infer(
            ref_file=str(ref_audio_path),
            ref_text=ref_text,
            gen_text=text,
            speed=speed,
        )
        return np.asarray(wav, dtype=np.float32), int(sr)


class FasterWhisperPolishASR:
    """Stage 2 Polish ASR backend powered by `faster-whisper`."""

    def __init__(self, model_size: str = "large-v3-turbo", device: str = "auto") -> None:
        self.model_size = model_size
        self.device = device
        self._model: Any = None

    def transcribe(self, audio_path: str | Path) -> str:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_size, device=self.device)
        segments, _ = self._model.transcribe(str(audio_path), language="pl")
        return " ".join(seg.text.strip() for seg in segments).strip()


class TranslateGemmaPolSzlTranslator:
    """Stage 2 PL -> Silesian (ślabikŏrz) MT backend (`NASK-PIB/translategemma-4b-it-pol-szl`)."""

    def __init__(
        self,
        model_id: str = "NASK-PIB/translategemma-4b-it-pol-szl-qlora",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._pipe: Any = None

    def translate(self, polish_text: str) -> str:
        if self._pipe is None:
            from transformers import pipeline

            self._pipe = pipeline("text-generation", model=self.model_id, device_map="auto")
        prompt = f"Przetłumacz z języka polskiego na język śląski:\n{polish_text}\nTłumaczenie:"
        outputs = self._pipe(prompt, max_new_tokens=256, do_sample=False)
        generated = str(outputs[0]["generated_text"])
        return generated.split("Tłumaczenie:")[-1].strip()


class TTSService:
    """Language-agnostic TTS synthesis wrapper with normalization and RTF measurement."""

    def __init__(self, backend: TTSBackend, normalizer: TextNormalizer) -> None:
        self.backend = backend
        self.normalizer = normalizer

    def run(
        self,
        text: str,
        ref_audio_path: str | Path,
        ref_text: str,
        speed: float = 1.0,
        use_ema: bool = True,
    ) -> SynthesisResult:
        norm_text = self.normalizer.normalize(text)
        if not norm_text:
            raise ValueError("Input text is empty after normalization.")
        norm_ref = self.normalizer.normalize(ref_text) if ref_text else ""

        if hasattr(self.backend, "ensure_loaded"):
            self.backend.ensure_loaded(use_ema=use_ema)

        _cuda_synchronize()
        t0 = time.perf_counter()
        audio, sr = self.backend.synthesize(
            text=norm_text,
            ref_audio_path=ref_audio_path,
            ref_text=norm_ref,
            speed=speed,
            use_ema=use_ema,
        )
        _cuda_synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        duration = float(audio.size / sr) if sr > 0 else 0.0
        rtf = compute_rtf(elapsed, duration) if duration > 0.0 else 0.0
        return SynthesisResult(
            audio=audio,
            sample_rate=sr,
            normalized_text=norm_text,
            duration_sec=round(duration, 3),
            inference_sec=round(elapsed, 3),
            rtf=round(rtf, 4),
        )


class SpeechToSpeechPipeline:
    """Stage 2 Speech-to-Speech orchestrator: Polish speech -> target language in user's voice."""

    def __init__(
        self,
        asr: ASRBackend,
        translator: MTBackend,
        tts: TTSService,
    ) -> None:
        self.asr = asr
        self.translator = translator
        self.tts = tts

    def run(
        self,
        user_polish_audio: str | Path,
        speed: float = 1.0,
        use_ema: bool = True,
    ) -> SpeechToSpeechResult:
        polish_text = self.asr.transcribe(user_polish_audio)
        if not polish_text.strip():
            raise ValueError("ASR returned an empty Polish transcript.")
        translated_raw = self.translator.translate(polish_text)
        # Clone the user's own voice by passing their Polish recording as reference prompt
        synth = self.tts.run(
            text=translated_raw,
            ref_audio_path=user_polish_audio,
            ref_text=polish_text,
            speed=speed,
            use_ema=use_ema,
        )
        return SpeechToSpeechResult(
            source_text_pl=polish_text,
            translated_text=synth.normalized_text,
            synthesis=synth,
        )


def build_gradio_app(
    cfg: ExperimentConfig,
    tts_service: TTSService,
    s2s_pipeline: SpeechToSpeechPipeline | None = None,
) -> Any:
    """Build a 2-tab Gradio Blocks UI (TTS + Stage 2 Speech-to-Speech skeleton)."""
    import gradio as gr

    examples = DEFAULT_EXAMPLES.get(cfg.text.language, DEFAULT_EXAMPLES["hsb"])

    def _handle_tts(
        text: str,
        ref_audio: str | None,
        ref_text: str,
        speed: float,
        use_ema: bool,
    ) -> tuple[tuple[int, NDArray[np.float32]] | None, str, str]:
        if not ref_audio:
            raise gr.Error("Wgraj plik referencyjny głosu (WAV, 3–10 s).")
        res = tts_service.run(
            text=text,
            ref_audio_path=ref_audio,
            ref_text=ref_text,
            speed=speed,
            use_ema=use_ema,
        )
        stats = (
            f"Duration: {res.duration_sec}s | Inference: {res.inference_sec}s | "
            f"RTF: {res.rtf} | EMA: {use_ema}"
        )
        return (res.sample_rate, res.audio), res.normalized_text, stats

    def _handle_s2s(
        user_audio: str | None,
        speed: float,
        use_ema: bool,
    ) -> tuple[str, str, tuple[int, NDArray[np.float32]] | None, str]:
        if s2s_pipeline is None:
            raise gr.Error(
                "Moduł Speech-to-Speech wymaga uruchomienia z flagą --enable-s2s "
                "(Etap 2: faster-whisper + TranslateGemma PL->SZL)."
            )
        if not user_audio:
            raise gr.Error("Nagraj lub wgraj krótką wypowiedź po polsku.")
        res = s2s_pipeline.run(user_polish_audio=user_audio, speed=speed, use_ema=use_ema)
        stats = f"Duration: {res.synthesis.duration_sec}s | RTF: {res.synthesis.rtf}"
        return (
            res.source_text_pl,
            res.translated_text,
            (res.synthesis.sample_rate, res.synthesis.audio),
            stats,
        )

    with gr.Blocks(title=f"West-Slavic TTS Demo ({cfg.text.language})") as demo:
        gr.Markdown(
            f"# West-Slavic TTS & Speech-to-Speech (`{cfg.text.language}`)\n"
            f"Eksperyment: **{cfg.experiment_name}** | Model bazowy: `{cfg.model.base_model_name}`"
        )

        with gr.Tab("1. Text-to-Speech (F5-TTS)"):
            with gr.Row():
                with gr.Column():
                    tts_text = gr.Textbox(
                        label=f"Tekst docelowy ({cfg.text.language})",
                        value=examples[0],
                        lines=3,
                    )
                    ref_audio_in = gr.Audio(
                        label="Głos referencyjny (3–10 s WAV)",
                        type="filepath",
                    )
                    ref_text_in = gr.Textbox(
                        label="Transkrypcja głosu referencyjnego (opcjonalnie)",
                        lines=2,
                    )
                    with gr.Row():
                        speed_slider = gr.Slider(0.6, 1.4, value=1.0, step=0.05, label="Tempo")
                        use_ema_chk = gr.Checkbox(
                            value=True,
                            label=(
                                f"Użyj wag EMA (odznacz dla wczesnych checkpointów "
                                f"< {cfg.training.use_ema_after_updates} kroków)"
                            ),
                        )
                    tts_btn = gr.Button("Syntezuj mowę", variant="primary")
                with gr.Column():
                    tts_audio_out = gr.Audio(label="Wygenerowane audio (24 kHz)")
                    tts_norm_out = gr.Textbox(label="Tekst po normalizacji", interactive=False)
                    tts_stats_out = gr.Textbox(label="Metryki inferencji", interactive=False)

            gr.Examples(examples=[[ex] for ex in examples], inputs=[tts_text])
            tts_btn.click(
                _handle_tts,
                inputs=[tts_text, ref_audio_in, ref_text_in, speed_slider, use_ema_chk],
                outputs=[tts_audio_out, tts_norm_out, tts_stats_out],
            )

        with gr.Tab("2. Speech-to-Speech (Etap 2: PL → Język docelowy)"):
            gr.Markdown(
                "Pipeline: `faster-whisper (PL)` → "
                "`NASK-PIB/translategemma-4b-it-pol-szl-qlora` → "
                "nasz F5-TTS z klonowaniem głosu użytkownika."
            )
            with gr.Row():
                with gr.Column():
                    s2s_audio_in = gr.Audio(
                        label="Twoja wypowiedź po polsku (mikrofon lub WAV)",
                        type="filepath",
                    )
                    s2s_speed = gr.Slider(0.6, 1.4, value=1.0, step=0.05, label="Tempo")
                    s2s_ema = gr.Checkbox(value=True, label="Użyj wag EMA")
                    s2s_btn = gr.Button("Przetłumacz i sklonuj głos", variant="primary")
                with gr.Column():
                    s2s_pl_out = gr.Textbox(label="Rozpoznany tekst (PL)", interactive=False)
                    s2s_tgt_out = gr.Textbox(
                        label=f"Tłumaczenie ({cfg.text.language})", interactive=False
                    )
                    s2s_audio_out = gr.Audio(label="Sklonowana mowa docelowa")
                    s2s_stats_out = gr.Textbox(label="Metryki", interactive=False)

            s2s_btn.click(
                _handle_s2s,
                inputs=[s2s_audio_in, s2s_speed, s2s_ema],
                outputs=[s2s_pl_out, s2s_tgt_out, s2s_audio_out, s2s_stats_out],
            )

    return demo


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching the Gradio TTS / Speech-to-Speech demo."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Launch West-Slavic TTS & S2S Gradio demo.")
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML")
    parser.add_argument("--ckpt", required=True, help="Path to fine-tuned F5-TTS checkpoint")
    parser.add_argument("--vocab", required=True, help="Path to extended vocab.txt")
    parser.add_argument("--enable-s2s", action="store_true", help="Enable Stage 2 PL->SZL S2S tab")
    parser.add_argument("--share", action="store_true", help="Create public Gradio share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    normalizer = get_normalizer(cfg.text.normalizer, lowercase=cfg.text.lowercase)
    tts_backend = F5TTSBackend(
        model_name=cfg.model.base_model_name,
        ckpt_file=args.ckpt,
        vocab_file=args.vocab,
    )
    tts_service = TTSService(backend=tts_backend, normalizer=normalizer)
    s2s_pipeline: SpeechToSpeechPipeline | None = None
    if args.enable_s2s:
        s2s_pipeline = SpeechToSpeechPipeline(
            asr=FasterWhisperPolishASR(),
            translator=TranslateGemmaPolSzlTranslator(),
            tts=tts_service,
        )

    demo = build_gradio_app(cfg=cfg, tts_service=tts_service, s2s_pipeline=s2s_pipeline)
    demo.launch(server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
