"""F5-TTS vocabulary extension and phonetically guided embedding initialization."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray

from wstts.config import ExperimentConfig, load_config

TEXT_EMBED_KEY_SUFFIX = "text_embed.text_embed.weight"


@dataclass(frozen=True)
class VocabExtensionPlan:
    """Deterministic plan describing tokens appended or force-reinitialized in F5-TTS vocab.txt."""

    base_size: int
    new_size: int
    added_tokens: tuple[str, ...]
    extended_tokens: tuple[str, ...]
    init_sources: dict[str, tuple[str, int] | None]
    reinitialized_tokens: tuple[str, ...] = ()
    reinit_indices: dict[str, int] = field(default_factory=dict)


def load_vocab(path: str | Path) -> list[str]:
    """Load F5-TTS vocab.txt preserving leading/space tokens (e.g. ' ' on line 0)."""
    vocab_path = Path(path)
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Vocab file not found: {vocab_path}")
    raw_lines = vocab_path.read_text(encoding="utf-8").splitlines()
    # Keep single-space token lines intact; drop only empty trailing blank lines if any
    return [line for line in raw_lines if line != ""]


def save_vocab(path: str | Path, tokens: Sequence[str]) -> Path:
    """Save F5-TTS vocab.txt as UTF-8, one token per line."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    return out_path


def collect_target_tokens(
    cfg: ExperimentConfig,
    extra_chars: Sequence[str] = (),
) -> list[str]:
    """Collect ordered target characters from config diacritics, init map, and extra chars."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(ch: str) -> None:
        if ch and ch not in seen:
            seen.add(ch)
            ordered.append(ch)

    for ch in cfg.text.target_diacritics:
        _add(ch)
        if not cfg.text.lowercase:
            _add(ch.upper())
    for ch in cfg.text.diacritic_init_map:
        if cfg.text.lowercase and ch != ch.lower():
            continue
        _add(ch)
    for ch in extra_chars:
        _add(ch)
    return ordered


def _resolve_init_source(
    tok: str,
    base_index: Mapping[str, int],
    init_map: Mapping[str, str],
) -> tuple[str, int] | None:
    """Resolve phonetic base token and vocabulary index, avoiding self-mapping."""
    mapped = init_map.get(tok) or init_map.get(tok.lower())
    if mapped is None:
        return None
    if tok.isupper() and mapped.upper() in base_index and mapped.upper() != tok:
        src_tok = mapped.upper()
        return (src_tok, base_index[src_tok])
    if mapped in base_index and mapped != tok:
        return (mapped, base_index[mapped])
    if mapped.lower() in base_index and mapped.lower() != tok:
        src_tok = mapped.lower()
        return (src_tok, base_index[src_tok])
    return None


def plan_vocab_extension(
    base_tokens: Sequence[str],
    candidate_tokens: Sequence[str],
    init_map: Mapping[str, str],
    force_reinit_tokens: Sequence[str] = (),
) -> VocabExtensionPlan:
    """Build an append-only vocab extension plan with optional force-reinit of existing tokens."""
    base_list = list(base_tokens)
    base_index: dict[str, int] = {tok: idx for idx, tok in enumerate(base_list)}

    added: list[str] = []
    seen_added: set[str] = set()
    for tok in (*candidate_tokens, *force_reinit_tokens):
        if tok and tok not in base_index and tok not in seen_added:
            seen_added.add(tok)
            added.append(tok)

    reinitialized: list[str] = []
    reinit_indices: dict[str, int] = {}
    seen_reinit: set[str] = set()
    for tok in force_reinit_tokens:
        if tok and tok in base_index and tok not in seen_reinit:
            seen_reinit.add(tok)
            reinitialized.append(tok)
            reinit_indices[tok] = base_index[tok]

    init_sources: dict[str, tuple[str, int] | None] = {}
    for tok in (*added, *reinitialized):
        init_sources[tok] = _resolve_init_source(tok, base_index=base_index, init_map=init_map)

    extended = tuple(base_list + added)
    return VocabExtensionPlan(
        base_size=len(base_list),
        new_size=len(extended),
        added_tokens=tuple(added),
        extended_tokens=extended,
        init_sources=init_sources,
        reinitialized_tokens=tuple(reinitialized),
        reinit_indices=reinit_indices,
    )


def resize_text_embeddings_np(
    old_weight: NDArray[np.floating],
    plan: VocabExtensionPlan,
    noise_std: float = 1e-3,
    seed: int = 42,
) -> NDArray[np.floating]:
    """Resize F5-TTS text_embed.weight [V (+1 filler), D] with phonetic base initialization.

    F5-TTS defines `nn.Embedding(text_num_embeds + 1, text_dim)` where row 0 is the
    filler/padding token (`text = text + 1`). This function infers `offset = rows - base_size`,
    verifies `offset in (0, 1)`, appends new rows, and optionally overwrites existing base
    rows listed in `plan.reinitialized_tokens` (e.g. Pinyin tone collisions like `ě, ó, ń`).
    """
    if old_weight.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {old_weight.shape}")

    old_rows, dim = old_weight.shape
    offset = old_rows - plan.base_size
    if offset not in (0, 1):
        raise ValueError(
            f"Embedding rows ({old_rows}) incompatible with base vocab size ({plan.base_size}). "
            f"Expected {plan.base_size} or {plan.base_size + 1}."
        )

    if not plan.added_tokens and not plan.reinitialized_tokens:
        return np.array(old_weight, copy=True)

    new_rows = plan.new_size + offset
    work_old = old_weight.astype(np.float32, copy=False)
    new_weight = np.empty((new_rows, dim), dtype=np.float32)
    new_weight[:old_rows] = work_old

    token_rows = work_old[offset : plan.base_size + offset]
    fallback_vec = np.mean(token_rows, axis=0) if token_rows.shape[0] > 0 else np.zeros(dim)
    rng = np.random.default_rng(seed)

    def _init_row(target_row: int, tok: str) -> None:
        src = plan.init_sources.get(tok)
        if src is not None:
            _, src_vocab_idx = src
            # Always read from immutable `work_old` snapshot
            base_vec = work_old[src_vocab_idx + offset]
        else:
            base_vec = fallback_vec

        if noise_std > 0.0:
            noise = np.asarray(rng.normal(0.0, noise_std, size=dim), dtype=np.float32)
            new_weight[target_row] = base_vec + noise
        else:
            new_weight[target_row] = base_vec

    for idx_in_added, tok in enumerate(plan.added_tokens):
        _init_row(plan.base_size + idx_in_added + offset, tok)

    for tok in plan.reinitialized_tokens:
        base_idx = plan.reinit_indices[tok]
        _init_row(base_idx + offset, tok)

    return new_weight.astype(old_weight.dtype, copy=False)


def _resize_state_dict_torch(
    state_dict: dict[str, Any],
    plan: VocabExtensionPlan,
    noise_std: float,
    seed: int,
) -> list[str]:
    """Resize matching text_embed.weight tensors inside a PyTorch state dict in place."""
    import torch

    updated_keys: list[str] = []
    for key, tensor in list(state_dict.items()):
        if not key.endswith(TEXT_EMBED_KEY_SUFFIX):
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
            continue
        orig_dtype = tensor.dtype
        arr = tensor.detach().cpu().to(torch.float32).numpy()
        resized = resize_text_embeddings_np(arr, plan=plan, noise_std=noise_std, seed=seed)
        state_dict[key] = torch.from_numpy(resized).to(dtype=orig_dtype)
        updated_keys.append(key)
    return updated_keys


def extend_checkpoint_file(
    base_ckpt_path: str | Path,
    output_ckpt_path: str | Path,
    plan: VocabExtensionPlan,
    noise_std: float = 1e-3,
    seed: int = 42,
) -> list[str]:
    """Resize text embedding weights in a .safetensors or .pt/.pth F5-TTS checkpoint."""
    src_path = Path(base_ckpt_path)
    dst_path = Path(output_ckpt_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Base checkpoint not found: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    suffix = src_path.suffix.lower()
    if suffix == ".safetensors":
        from safetensors.torch import load_file, save_file

        tensors = load_file(str(src_path), device="cpu")
        updated = _resize_state_dict_torch(tensors, plan=plan, noise_std=noise_std, seed=seed)
        if not updated:
            raise KeyError(
                f"No tensor ending with '{TEXT_EMBED_KEY_SUFFIX}' found in {src_path}."
            )
        save_file(tensors, str(dst_path))
        return updated

    if suffix in {".pt", ".pth", ".ckpt"}:
        import torch

        payload = torch.load(str(src_path), map_location="cpu", weights_only=False)
        updated = []
        if isinstance(payload, dict):
            nested_found = False
            for container_key in ("ema_model_state_dict", "model_state_dict", "state_dict"):
                if container_key in payload and isinstance(payload[container_key], dict):
                    nested_found = True
                    keys = _resize_state_dict_torch(
                        payload[container_key], plan=plan, noise_std=noise_std, seed=seed
                    )
                    updated.extend(f"{container_key}.{k}" for k in keys)
            if not nested_found:
                updated.extend(
                    _resize_state_dict_torch(payload, plan=plan, noise_std=noise_std, seed=seed)
                )
        if not updated:
            raise KeyError(
                f"No tensor ending with '{TEXT_EMBED_KEY_SUFFIX}' found in {src_path}."
            )
        torch.save(payload, str(dst_path))
        return updated

    raise ValueError(f"Unsupported checkpoint extension '{suffix}' for {src_path}")


def download_base_f5_assets(
    cfg: ExperimentConfig,
    cache_dir: str | Path,
    include_ckpt: bool = True,
) -> tuple[Path, Path | None]:
    """Download base F5-TTS vocab.txt (and optionally base checkpoint) from HF Hub."""
    local_dir = Path(cache_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = Path(
        hf_hub_download(
            repo_id=cfg.model.hf_base_repo,
            filename=cfg.model.base_vocab_file,
            local_dir=str(local_dir),
        )
    )
    ckpt_path: Path | None = None
    if include_ckpt:
        ckpt_path = Path(
            hf_hub_download(
                repo_id=cfg.model.hf_base_repo,
                filename=cfg.model.base_ckpt_file,
                local_dir=str(local_dir),
            )
        )
    return vocab_path, ckpt_path


def extend_vocab_and_checkpoint(
    cfg: ExperimentConfig,
    base_vocab_path: str | Path,
    output_vocab_path: str | Path,
    base_ckpt_path: str | Path | None = None,
    output_ckpt_path: str | Path | None = None,
    extra_chars: Sequence[str] = (),
) -> dict[str, Any]:
    """End-to-end helper: extend vocab.txt and optionally resize base checkpoint embeddings."""
    base_tokens = load_vocab(base_vocab_path)
    candidates = collect_target_tokens(cfg, extra_chars=extra_chars)
    plan = plan_vocab_extension(
        base_tokens=base_tokens,
        candidate_tokens=candidates,
        init_map=cfg.text.diacritic_init_map,
        force_reinit_tokens=cfg.text.force_reinit_tokens,
    )
    save_vocab(output_vocab_path, plan.extended_tokens)

    if plan.reinitialized_tokens:
        reinit_parts: list[str] = []
        for tok in plan.reinitialized_tokens:
            src = plan.init_sources.get(tok)
            src_name = src[0] if src is not None else "<mean_fallback>"
            reinit_parts.append(f"{tok}->{src_name}")
        print(
            f"[vocab_extend] Force-reinitialized {len(plan.reinitialized_tokens)} existing "
            f"tokens: {', '.join(reinit_parts)}",
            flush=True,
        )

    updated_keys: list[str] = []
    if base_ckpt_path is not None and output_ckpt_path is not None:
        updated_keys = extend_checkpoint_file(
            base_ckpt_path=base_ckpt_path,
            output_ckpt_path=output_ckpt_path,
            plan=plan,
            noise_std=cfg.model.vocab_init_noise_std,
            seed=cfg.dataset.seed,
        )

    return {
        "base_size": plan.base_size,
        "new_size": plan.new_size,
        "added_tokens": list(plan.added_tokens),
        "reinitialized_tokens": list(plan.reinitialized_tokens),
        "init_sources": {
            tok: (src[0] if src is not None else "<mean_fallback>")
            for tok, src in plan.init_sources.items()
        },
        "output_vocab_path": str(output_vocab_path),
        "output_ckpt_path": str(output_ckpt_path) if output_ckpt_path else None,
        "updated_ckpt_keys": updated_keys,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for extending F5-TTS vocab.txt and checkpoint embeddings."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Extend F5-TTS vocab.txt and initialize new diacritic embeddings."
    )
    parser.add_argument("--config", required=True, help="Path to ExperimentConfig YAML")
    parser.add_argument("--base-vocab", default=None, help="Local base vocab.txt (or auto-fetch)")
    parser.add_argument("--output-vocab", required=True, help="Output path for extended vocab.txt")
    parser.add_argument("--base-ckpt", default=None, help="Optional base checkpoint (.safetensors)")
    parser.add_argument("--output-ckpt", default=None, help="Optional output checkpoint path")
    parser.add_argument("--cache-dir", default=".cache/f5_base")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    base_vocab = Path(args.base_vocab) if args.base_vocab else None
    base_ckpt = Path(args.base_ckpt) if args.base_ckpt else None
    if base_vocab is None or (args.output_ckpt and base_ckpt is None):
        fetched_vocab, fetched_ckpt = download_base_f5_assets(
            cfg, cache_dir=args.cache_dir, include_ckpt=bool(args.output_ckpt and base_ckpt is None)
        )
        if base_vocab is None:
            base_vocab = fetched_vocab
        if base_ckpt is None and args.output_ckpt:
            base_ckpt = fetched_ckpt

    summary = extend_vocab_and_checkpoint(
        cfg=cfg,
        base_vocab_path=base_vocab,
        output_vocab_path=args.output_vocab,
        base_ckpt_path=base_ckpt,
        output_ckpt_path=args.output_ckpt,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
