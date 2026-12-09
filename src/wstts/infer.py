"""Clean inference module for West-Slavic F5-TTS models (local paths or Hugging Face Hub)."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from numpy.typing import NDArray

from wstts.data.audio_utils import save_audio
from wstts.eval.acoustic_metrics import compute_rtf
from wstts.text import TextNormalizer, get_normalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFS_JSON = REPO_ROOT / "assets" / "refs" / "refs.json"


@dataclass(frozen=True)
class ReferencePrompt:
    """Built-in reference speaker clip bundled in `assets/refs/`."""

    speaker: str
    display_name: str
    language: str
    audio_path: Path
    text: str
    duration_sec: float
    source_split: str
    source_utt_id: str


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Resolved local paths for model weights and matching extended vocab.txt."""

    ckpt_path: Path
    vocab_path: Path
    source: str


@dataclass(frozen=True)
class InferenceOutput:
    """Structured output returned by WestSlavicSynthesizer."""

    audio: NDArray[np.float32]
    sample_rate: int
    normalized_text: str
    duration_sec: float
    inference_sec: float
    rtf: float
    speaker: str | None = None
    output_path: Path | None = None


class SynthesizerBackend(Protocol):
    """Protocol for pluggable F5-TTS (or mock CPU test) synthesis engines."""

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
    ) -> tuple[NDArray[np.float32], int]: ...


def load_reference_registry(
    refs_json: str | Path | None = None,
) -> dict[str, ReferencePrompt]:
    """Load bundled reference speakers from `assets/refs/refs.json`."""
    json_path = Path(refs_json) if refs_json is not None else DEFAULT_REFS_JSON
    if not json_path.is_file():
        raise FileNotFoundError(f"Reference registry not found: {json_path}")

    raw = json.loads(json_path.read_text(encoding="utf-8"))
    base_root = json_path.parent.parent.parent if refs_json is None else json_path.parent
    registry: dict[str, ReferencePrompt] = {}

    for key, entry in raw.items():
        rel_audio = Path(entry["audio_path"])
        if rel_audio.is_absolute():
            audio_path = rel_audio
        elif (REPO_ROOT / rel_audio).is_file():
            audio_path = REPO_ROOT / rel_audio
        else:
            audio_path = base_root / rel_audio.name
        registry[key.lower()] = ReferencePrompt(
            speaker=str(entry["speaker"]),
            display_name=str(entry.get("display_name", entry["speaker"])),
            language=str(entry.get("language", "hsb")),
            audio_path=audio_path,
            text=str(entry["text"]),
            duration_sec=float(entry.get("duration_sec", 0.0)),
            source_split=str(entry.get("source_split", "train")),
            source_utt_id=str(entry.get("source_utt_id", "")),
        )
    return registry


def _pick_hf_checkpoint_file(repo_files: list[str], preferred: str | None = None) -> str:
    """Select the best checkpoint filename from a Hugging Face model repository."""
    if preferred:
        if preferred in repo_files:
            return preferred
        matches = [f for f in repo_files if Path(f).name == preferred]
        if matches:
            return matches[0]
        raise FileNotFoundError(
            f"Requested checkpoint '{preferred}' not found in HF repo files: {repo_files[:10]}"
        )

    # Known official F5TTS_v1_Base path
    if "F5TTS_v1_Base/model_1250000.safetensors" in repo_files:
        return "F5TTS_v1_Base/model_1250000.safetensors"

    # Prefer lightweight weights-only / safetensors over heavy model_last.pt
    ckpt_exts = (".safetensors", ".pt", ".pth")
    candidates = [
        f
        for f in repo_files
        if f.lower().endswith(ckpt_exts) and not Path(f).name.startswith("pretrained_")
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint (.safetensors/.pt) found in repo: {repo_files[:10]}"
        )

    for name in (
        "model_infer.safetensors",
        "model_last_ema.safetensors",
        "model_last_raw.safetensors",
        "model_last.safetensors",
    ):
        for f in candidates:
            if Path(f).name == name:
                return f

    # Prefer highest numeric step .safetensors (preferring _ema over _raw on equal step)
    def _step_key(fname: str) -> tuple[int, int, str]:
        stem = Path(fname).stem
        digits = "".join(ch for ch in stem if ch.isdigit())
        ema_pref = 1 if stem.endswith("_ema") else 0
        return (int(digits) if digits else 0, ema_pref, fname)

    safetensors_candidates = [f for f in candidates if f.lower().endswith(".safetensors")]
    if safetensors_candidates:
        return max(safetensors_candidates, key=_step_key)

    for f in candidates:
        if Path(f).name == "model_last.pt":
            return f

    return max(candidates, key=_step_key)


def _pick_hf_vocab_file(repo_files: list[str], ckpt_rel: str) -> str:
    """Find vocab.txt alongside the selected checkpoint or at repo root."""
    sibling = str(Path(ckpt_rel).parent / "vocab.txt").replace("\\", "/")
    if sibling.startswith("./"):
        sibling = sibling[2:]
    if sibling in repo_files:
        return sibling
    if "vocab.txt" in repo_files:
        return "vocab.txt"
    for f in repo_files:
        if Path(f).name == "vocab.txt":
            return f
    raise FileNotFoundError(f"No vocab.txt found in HF repo alongside '{ckpt_rel}'.")


def resolve_checkpoint_and_vocab(
    checkpoint: str | Path,
    vocab: str | Path | None = None,
    ckpt_filename: str | None = None,
    cache_dir: str | Path | None = None,
) -> ResolvedCheckpoint:
    """Resolve checkpoint & vocab.txt from a local file, local directory, or HF Hub repo ID."""
    candidate = Path(checkpoint)
    if candidate.is_file():
        vocab_path = Path(vocab) if vocab is not None else candidate.parent / "vocab.txt"
        if not vocab_path.is_file():
            raise FileNotFoundError(
                f"Vocab file not found next to checkpoint ({vocab_path}). Pass --vocab explicitly."
            )
        return ResolvedCheckpoint(ckpt_path=candidate, vocab_path=vocab_path, source="local_file")

    if candidate.is_dir():
        if ckpt_filename:
            ckpt_path = candidate / ckpt_filename
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        else:
            files = [p.name for p in candidate.iterdir() if p.is_file()]
            chosen = _pick_hf_checkpoint_file(files, preferred=None)
            ckpt_path = candidate / chosen
        vocab_path = Path(vocab) if vocab is not None else candidate / "vocab.txt"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Vocab file not found in {candidate}. Pass --vocab.")
        return ResolvedCheckpoint(ckpt_path=ckpt_path, vocab_path=vocab_path, source="local_dir")

    # Treat as Hugging Face Hub repo_id (e.g. "MichalSlowakiewicz/hsb-f5-pilot")
    repo_id = str(checkpoint)
    if "/" not in repo_id:
        raise FileNotFoundError(
            f"Checkpoint '{repo_id}' does not exist locally and is not a valid HF repo_id "
            "(expected 'owner/repo')."
        )

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    ckpt_rel = _pick_hf_checkpoint_file(repo_files, preferred=ckpt_filename)
    local_ckpt = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename=ckpt_rel,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    )

    if vocab is not None:
        local_vocab = Path(vocab)
        if not local_vocab.is_file():
            raise FileNotFoundError(f"Explicit vocab file not found: {local_vocab}")
    else:
        vocab_rel = _pick_hf_vocab_file(repo_files, ckpt_rel)
        local_vocab = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="model",
                filename=vocab_rel,
                cache_dir=str(cache_dir) if cache_dir else None,
            )
        )

    return ResolvedCheckpoint(
        ckpt_path=local_ckpt,
        vocab_path=local_vocab,
        source=f"hf://{repo_id}/{ckpt_rel}",
    )


def _cuda_synchronize() -> None:
    """Synchronize active CUDA device when PyTorch CUDA is available."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _release_cuda_cache() -> None:
    """Free unused CUDA memory after unloading an inactive model variant."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LazyF5SynthesizerBackend:
    """Lazy wrapper around `f5_tts.api.F5TTS` exposing NFE, CFG, speed, and EMA controls."""

    def __init__(
        self,
        ckpt_path: Path,
        vocab_path: Path,
        model_name: str = "F5TTS_v1_Base",
        device: str | None = None,
    ) -> None:
        self.ckpt_path = ckpt_path
        self.vocab_path = vocab_path
        self.model_name = model_name
        self.device = None if device in (None, "auto") else device
        self._active_use_ema: bool | None = None
        self._active_model: Any = None

    def _effective_use_ema(self, requested_use_ema: bool) -> bool:
        # Upstream F5TTS always places `.safetensors` tensors into ema_model_state_dict.
        if self.ckpt_path.suffix.lower() == ".safetensors":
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

        try:
            from f5_tts.api import F5TTS
        except ImportError as exc:
            raise ImportError(
                "Inference requires GPU/ML dependencies (`f5-tts`, `torch`). "
                "Install with `uv sync --extra train` or run on Colab / HF Spaces."
            ) from exc

        self._active_model = F5TTS(
            model=self.model_name,
            ckpt_file=str(self.ckpt_path),
            vocab_file=str(self.vocab_path),
            device=self.device,
            use_ema=effective,
        )
        self._active_use_ema = effective
        return self._active_model

    def ensure_loaded(self, use_ema: bool = True) -> None:
        """Load the requested model variant onto the target device before timing starts."""
        self._get_model(use_ema=use_ema)

    def warmup(self, ref_audio: Path, ref_text: str, use_ema: bool = True) -> None:
        """Run one short warmup synthesis pass to eliminate cold-start CUDA overhead."""
        model = self._get_model(use_ema=use_ema)
        model.infer(
            ref_file=str(ref_audio),
            ref_text=ref_text,
            gen_text="Witajće.",
            nfe_step=8,
            cfg_strength=2.0,
            speed=1.0,
        )
        _cuda_synchronize()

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
    ) -> tuple[NDArray[np.float32], int]:
        model = self._get_model(use_ema=use_ema)
        wav, sr, _ = model.infer(
            ref_file=str(ref_audio),
            ref_text=ref_text,
            gen_text=text,
            nfe_step=nfe_step,
            cfg_strength=cfg_strength,
            speed=speed,
        )
        return np.asarray(wav, dtype=np.float32), int(sr)


class WestSlavicSynthesizer:
    """High-level language-agnostic TTS synthesizer supporting presets and zero-shot cloning."""

    def __init__(
        self,
        backend: SynthesizerBackend,
        language: str = "hsb",
        refs_json: str | Path | None = None,
        normalizer: TextNormalizer | None = None,
    ) -> None:
        self.backend = backend
        self.language = language
        self.normalizer = normalizer or get_normalizer(language)
        self._refs_json = refs_json
        self._refs_cache: dict[str, ReferencePrompt] | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        vocab: str | Path | None = None,
        ckpt_filename: str | None = None,
        language: str = "hsb",
        model_name: str = "F5TTS_v1_Base",
        device: str | None = None,
        cache_dir: str | Path | None = None,
        refs_json: str | Path | None = None,
    ) -> WestSlavicSynthesizer:
        """Create a synthesizer by resolving weights & extended vocab locally or from HF Hub."""
        resolved = resolve_checkpoint_and_vocab(
            checkpoint=checkpoint,
            vocab=vocab,
            ckpt_filename=ckpt_filename,
            cache_dir=cache_dir,
        )
        backend = LazyF5SynthesizerBackend(
            ckpt_path=resolved.ckpt_path,
            vocab_path=resolved.vocab_path,
            model_name=model_name,
            device=device,
        )
        return cls(backend=backend, language=language, refs_json=refs_json)

    @property
    def references(self) -> dict[str, ReferencePrompt]:
        if self._refs_cache is None:
            self._refs_cache = load_reference_registry(self._refs_json)
        return self._refs_cache

    def resolve_reference(
        self,
        speaker: str | None = None,
        ref_audio: str | Path | None = None,
        ref_text: str | None = None,
    ) -> tuple[Path, str, str | None]:
        """Resolve (ref_audio_path, ref_text, speaker_name) from preset or custom prompt."""
        if ref_audio is not None:
            audio_path = Path(ref_audio)
            if not audio_path.is_file():
                raise FileNotFoundError(f"Reference audio not found: {audio_path}")
            return audio_path, (ref_text or ""), speaker

        if not speaker:
            raise ValueError("Provide either `speaker` (e.g. 'korla'/'cyril') or `ref_audio`.")

        key = speaker.lower()
        refs = self.references
        if key not in refs:
            available = ", ".join(sorted(refs))
            raise KeyError(f"Unknown speaker '{speaker}'. Available presets: {available}")
        prompt = refs[key]
        if not prompt.audio_path.is_file():
            raise FileNotFoundError(f"Preset reference audio missing: {prompt.audio_path}")
        resolved_text = ref_text if ref_text is not None else prompt.text
        return prompt.audio_path, resolved_text, prompt.speaker

    def synthesize(
        self,
        text: str,
        *,
        speaker: str | None = None,
        ref_audio: str | Path | None = None,
        ref_text: str | None = None,
        nfe_step: int = 32,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        use_ema: bool = True,
        output_path: str | Path | None = None,
    ) -> InferenceOutput:
        """Normalize text, synthesize 24 kHz speech, compute RTF, and optionally write WAV."""
        norm_text = self.normalizer.normalize(text)
        if not norm_text:
            raise ValueError("Input text is empty after normalization.")

        audio_prompt, prompt_text, resolved_speaker = self.resolve_reference(
            speaker=speaker,
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
        norm_ref = self.normalizer.normalize(prompt_text) if prompt_text else ""

        if hasattr(self.backend, "ensure_loaded"):
            self.backend.ensure_loaded(use_ema=use_ema)

        _cuda_synchronize()
        t0 = time.perf_counter()
        audio, sr = self.backend.synthesize(
            text=norm_text,
            ref_audio=audio_prompt,
            ref_text=norm_ref,
            nfe_step=nfe_step,
            cfg_strength=cfg_strength,
            speed=speed,
            use_ema=use_ema,
        )
        _cuda_synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-6)
        duration = float(audio.size / sr) if sr > 0 else 0.0
        rtf = compute_rtf(elapsed, duration) if duration > 0.0 else 0.0

        saved_path: Path | None = None
        if output_path is not None:
            saved_path = save_audio(output_path, audio, sample_rate=sr, subtype="PCM_16")

        return InferenceOutput(
            audio=audio,
            sample_rate=sr,
            normalized_text=norm_text,
            duration_sec=round(duration, 3),
            inference_sec=round(elapsed, 3),
            rtf=round(rtf, 4),
            speaker=resolved_speaker,
            output_path=saved_path,
        )


def synthesize_speech(
    text: str,
    checkpoint: str | Path,
    output_path: str | Path,
    *,
    speaker: str | None = "korla",
    ref_audio: str | Path | None = None,
    ref_text: str | None = None,
    vocab: str | Path | None = None,
    ckpt_filename: str | None = None,
    language: str = "hsb",
    nfe_step: int = 32,
    cfg_strength: float = 2.0,
    speed: float = 1.0,
    use_ema: bool = True,
    device: str | None = None,
) -> InferenceOutput:
    """Convenience one-shot synthesis function."""
    synth = WestSlavicSynthesizer.from_checkpoint(
        checkpoint=checkpoint,
        vocab=vocab,
        ckpt_filename=ckpt_filename,
        language=language,
        device=device,
    )
    return synth.synthesize(
        text=text,
        speaker=speaker if ref_audio is None else None,
        ref_audio=ref_audio,
        ref_text=ref_text,
        nfe_step=nfe_step,
        cfg_strength=cfg_strength,
        speed=speed,
        use_ema=use_ema,
        output_path=output_path,
    )
