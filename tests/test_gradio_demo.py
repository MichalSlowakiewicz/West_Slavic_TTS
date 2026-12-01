"""Unit tests for TTSService and Stage 2 Speech-to-Speech pipeline using mock CPU backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wstts.app.gradio_demo import SpeechToSpeechPipeline, TTSService
from wstts.text import get_normalizer


class _MockTTSBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def synthesize(
        self,
        text: str,
        ref_audio_path: str | Path,
        ref_text: str,
        speed: float = 1.0,
        use_ema: bool = True,
    ) -> tuple[np.ndarray, int]:
        self.calls.append(
            {
                "text": text,
                "ref_audio_path": str(ref_audio_path),
                "ref_text": ref_text,
                "speed": speed,
                "use_ema": use_ema,
            }
        )
        return np.zeros(24000, dtype=np.float32), 24000


class _MockPolishASR:
    def transcribe(self, audio_path: str | Path) -> str:
        return "Dzień dobry, dzisiaj jest ładna pogoda na Śląsku."


class _MockPolSzlTranslator:
    def translate(self, polish_text: str) -> str:
        return "„Witejcie”, dzisioj je gryfno pogodã na Ślōnsku…"


def test_tts_service_normalizes_and_computes_rtf(tmp_path: Path) -> None:
    backend = _MockTTSBackend()
    service = TTSService(backend=backend, normalizer=get_normalizer("hsb"))

    res = service.run(
        text="„Witajće” — dźensa…",
        ref_audio_path=tmp_path / "ref.wav",
        ref_text="Referencyjny tekst.",
        speed=1.05,
        use_ema=False,
    )
    assert res.normalized_text == '"Witajće" - dźensa...'
    assert res.sample_rate == 24000
    assert res.duration_sec == 1.0
    assert res.rtf >= 0.0
    assert backend.calls[0]["use_ema"] is False


def test_speech_to_speech_pipeline_clones_user_voice_for_silesian(tmp_path: Path) -> None:
    tts_backend = _MockTTSBackend()
    tts_service = TTSService(backend=tts_backend, normalizer=get_normalizer("szl"))
    pipeline = SpeechToSpeechPipeline(
        asr=_MockPolishASR(),
        translator=_MockPolSzlTranslator(),
        tts=tts_service,
    )

    user_wav = tmp_path / "user_pl.wav"
    result = pipeline.run(user_polish_audio=user_wav, speed=1.0, use_ema=True)

    assert "Śląsku" in result.source_text_pl
    assert result.translated_text == '"Witejcie", dzisioj je gryfno pogodã na Ślōnsku...'
    assert result.synthesis.sample_rate == 24000
    # Verify the user's own Polish clip was passed as voice-cloning reference prompt
    assert tts_backend.calls[0]["ref_audio_path"] == str(user_wav)
    assert tts_backend.calls[0]["ref_text"] == result.source_text_pl
