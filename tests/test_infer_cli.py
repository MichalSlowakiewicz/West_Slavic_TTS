"""CPU unit tests for refs.json, wstts.infer, wstts.cli, and app.gradio_app."""

from __future__ import annotations

import importlib.util
import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from wstts.cli import main as cli_main
from wstts.infer import (
    WestSlavicSynthesizer,
    _pick_hf_checkpoint_file,
    _pick_hf_vocab_file,
    load_reference_registry,
    resolve_checkpoint_and_vocab,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MockSynthBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def synthesize(
        self,
        *,
        text: str,
        ref_audio: Path,
        ref_text: str,
        nfe_step: int = 32,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        use_ema: bool = True,
    ) -> tuple[np.ndarray, int]:
        self.calls.append(
            {
                "text": text,
                "ref_audio": ref_audio,
                "ref_text": ref_text,
                "nfe_step": nfe_step,
                "cfg_strength": cfg_strength,
                "speed": speed,
                "use_ema": use_ema,
            }
        )
        t = np.linspace(0.0, 1.0, 24000, endpoint=False, dtype=np.float32)
        return (0.1 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), 24000


def test_bundled_refs_json_and_wav_integrity() -> None:
    refs = load_reference_registry()
    assert set(refs) >= {"korla", "cyril"}

    for key in ("korla", "cyril"):
        prompt = refs[key]
        assert prompt.source_split == "train"
        assert prompt.audio_path.is_file()
        assert unicodedata.is_normalized("NFC", prompt.text)
        assert len(prompt.text) > 15

        info = sf.info(str(prompt.audio_path))
        assert info.samplerate == 24000
        assert info.channels == 1
        assert info.subtype == "PCM_16"
        assert 4.5 <= info.duration <= 6.0

    # When local prepared manifest exists, verify zero leakage into val/test
    manifest_path = REPO_ROOT / "data" / "prepared" / "hsb_pilot" / "splits_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_ids = {r["utt_id"] for r in manifest["splits"]["train"]}
        holdout_ids = {
            r["utt_id"]
            for split in ("val", "test")
            for r in manifest["splits"][split]
        }
        for key in ("korla", "cyril"):
            uid = refs[key].source_utt_id
            assert uid in train_ids
            assert uid not in holdout_ids


def test_resolve_checkpoint_and_vocab_local_and_hf_selection(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "pilot"
    ckpt_dir.mkdir()
    (ckpt_dir / "vocab.txt").write_text(" \na\nb\n", encoding="utf-8")
    (ckpt_dir / "pretrained_model_extended.safetensors").write_bytes(b"base")
    (ckpt_dir / "model_1000.pt").write_bytes(b"step1000")
    (ckpt_dir / "model_last.pt").write_bytes(b"last")

    res_dir = resolve_checkpoint_and_vocab(ckpt_dir)
    assert res_dir.ckpt_path.name == "model_last.pt"
    assert res_dir.vocab_path.name == "vocab.txt"
    assert res_dir.source == "local_dir"

    res_file = resolve_checkpoint_and_vocab(ckpt_dir / "model_1000.pt")
    assert res_file.ckpt_path.name == "model_1000.pt"
    assert res_file.source == "local_file"

    hf_files = [
        "README.md",
        "vocab.txt",
        "pretrained_model_extended.safetensors",
        "model_1000.pt",
        "model_2000.pt",
        "model_last.pt",
    ]
    assert _pick_hf_checkpoint_file(hf_files) == "model_last.pt"
    assert _pick_hf_checkpoint_file(hf_files, preferred="model_2000.pt") == "model_2000.pt"
    assert _pick_hf_vocab_file(hf_files, "model_last.pt") == "vocab.txt"

    base_files = [
        "F5TTS_v1_Base/model_1250000.safetensors",
        "F5TTS_v1_Base/vocab.txt",
    ]
    ckpt_base = _pick_hf_checkpoint_file(base_files)
    assert ckpt_base == "F5TTS_v1_Base/model_1250000.safetensors"
    assert _pick_hf_vocab_file(base_files, ckpt_base) == "F5TTS_v1_Base/vocab.txt"

    v2_files = [
        "vocab.txt",
        "step_002000_raw.safetensors",
        "step_002000_ema.safetensors",
        "model_last.pt",
        "model_last_raw.safetensors",
        "model_last_ema.safetensors",
    ]
    assert _pick_hf_checkpoint_file(v2_files) == "model_last_ema.safetensors"
    v2_step_only = [
        "vocab.txt",
        "step_004000_raw.safetensors",
        "step_004000_ema.safetensors",
        "model_last.pt",
    ]
    assert _pick_hf_checkpoint_file(v2_step_only) == "step_004000_ema.safetensors"


def test_synthesizer_and_cli_synth_with_mock_backend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backend = _MockSynthBackend()
    engine = WestSlavicSynthesizer(backend=backend, language="hsb")

    out_wav = tmp_path / "out.wav"
    rc = cli_main(
        [
            "synth",
            "--text",
            "„Witajće” — dźensa…",
            "--speaker",
            "korla",
            "--checkpoint",
            "dummy/repo",
            "--out",
            str(out_wav),
            "--nfe",
            "16",
            "--cfg",
            "1.8",
            "--speed",
            "1.05",
            "--no-ema",
        ],
        synthesizer=engine,
    )
    assert rc == 0
    assert out_wav.is_file()
    info = sf.info(str(out_wav))
    assert info.samplerate == 24000
    assert info.channels == 1

    call = backend.calls[0]
    assert call["text"] == '"Witajće" - dźensa...'
    assert call["ref_audio"].name == "korla.wav"
    assert call["nfe_step"] == 16
    assert call["cfg_strength"] == 1.8
    assert call["speed"] == 1.05
    assert call["use_ema"] is False

    rc_spk = cli_main(["speakers"])
    assert rc_spk == 0
    captured = capsys.readouterr().out
    assert "korla" in captured
    assert "cyril" in captured


def test_gradio_app_imports_cleanly_without_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WSTTS_CHECKPOINT", raising=False)
    app_path = REPO_ROOT / "app" / "gradio_app.py"
    spec = importlib.util.spec_from_file_location("gradio_app_test", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    state = mod.DemoState(checkpoint=None)
    assert "Tryb podglądu" in state.status_banner()
    engine, err = state.get_engine()
    assert engine is None
    assert err is not None

    # All 10 Upper Sorbian diacritics covered across the 5 UI example buttons
    combined = " ".join(sent for _, sent in mod.HSB_EXAMPLE_SENTENCES).lower()
    for ch in ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž"):
        assert ch in combined
