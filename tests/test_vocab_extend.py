"""Unit tests for F5-TTS vocab.txt extension and phonetic embedding initialization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wstts.config import load_config
from wstts.model.vocab_extend import (
    collect_target_tokens,
    extend_vocab_and_checkpoint,
    load_vocab,
    plan_vocab_extension,
    resize_text_embeddings_np,
    save_vocab,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _base_vocab_sample() -> list[str]:
    # Include space ' ' on line 0 just like SWivid/F5-TTS vocab.txt
    return [
        " ", "a", "c", "e", "l", "n", "o", "r", "s", "z",
        "A", "C", "E", "L", "N", "O", "R", "S", "Z",
    ]


def test_load_and_save_vocab_preserves_space_token(tmp_path: Path) -> None:
    tokens = _base_vocab_sample()
    vocab_path = save_vocab(tmp_path / "vocab.txt", tokens)
    loaded = load_vocab(vocab_path)
    assert loaded[0] == " "
    assert loaded == tokens


def test_vocab_extension_hsb_and_szl_append_only() -> None:
    base = _base_vocab_sample()

    hsb_cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    hsb_plan = plan_vocab_extension(
        base_tokens=base,
        candidate_tokens=collect_target_tokens(hsb_cfg),
        init_map=hsb_cfg.text.diacritic_init_map,
    )
    assert list(hsb_plan.extended_tokens[: len(base)]) == base
    assert "č" in hsb_plan.added_tokens
    assert "ź" in hsb_plan.added_tokens
    assert "Č" in hsb_plan.added_tokens
    assert hsb_plan.init_sources["č"] == ("c", base.index("c"))
    assert hsb_plan.init_sources["Č"] == ("C", base.index("C"))
    assert hsb_plan.init_sources["ź"] == ("z", base.index("z"))

    szl_cfg = load_config(CONFIG_DIR / "szl_flagship.yaml")
    szl_plan = plan_vocab_extension(
        base_tokens=base,
        candidate_tokens=collect_target_tokens(szl_cfg),
        init_map=szl_cfg.text.diacritic_init_map,
    )
    assert list(szl_plan.extended_tokens[: len(base)]) == base
    for ch, expected_base in (("ã", "a"), ("ŏ", "o"), ("ō", "o"), ("ô", "o"), ("õ", "o")):
        assert ch in szl_plan.added_tokens
        assert szl_plan.init_sources[ch] == (expected_base, base.index(expected_base))


def test_resize_text_embeddings_respects_f5_filler_offset() -> None:
    base = _base_vocab_sample()
    dim = 16
    rng = np.random.default_rng(123)
    # F5-TTS nn.Embedding(text_num_embeds + 1, dim): row 0 = filler, row i+1 = base[i]
    old_weight = rng.normal(0.0, 1.0, size=(len(base) + 1, dim)).astype(np.float32)

    plan = plan_vocab_extension(
        base_tokens=base,
        candidate_tokens=["č", "ě", "unknown_sym"],
        init_map={"č": "c", "ě": "e"},
    )

    # Zero-noise exact copy check
    exact = resize_text_embeddings_np(old_weight, plan=plan, noise_std=0.0, seed=42)
    assert exact.shape == (len(base) + 3 + 1, dim)
    assert np.array_equal(exact[: len(base) + 1], old_weight)

    c_row = base.index("c") + 1
    e_row = base.index("e") + 1
    c_caron_row = len(base) + 0 + 1
    e_caron_row = len(base) + 1 + 1
    unknown_row = len(base) + 2 + 1

    assert np.allclose(exact[c_caron_row], old_weight[c_row])
    assert np.allclose(exact[e_caron_row], old_weight[e_row])
    expected_fallback = np.mean(old_weight[1 : len(base) + 1], axis=0)
    assert np.allclose(exact[unknown_row], expected_fallback)

    # Small perturbation preserves phonetic neighborhood while breaking exact symmetry
    noisy = resize_text_embeddings_np(old_weight, plan=plan, noise_std=1e-3, seed=42)
    assert not np.allclose(noisy[c_caron_row], old_weight[c_row])
    cos_sim = float(
        np.dot(noisy[c_caron_row], old_weight[c_row])
        / (np.linalg.norm(noisy[c_caron_row]) * np.linalg.norm(old_weight[c_row]))
    )
    assert cos_sim > 0.999


def test_resize_rejects_incompatible_embedding_shape() -> None:
    base = _base_vocab_sample()
    plan = plan_vocab_extension(base, ["č"], {"č": "c"})
    bad_weight = np.zeros((len(base) + 5, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        resize_text_embeddings_np(bad_weight, plan=plan)


def test_extend_vocab_cli_helper_writes_file(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_DIR / "hsb_pilot.yaml")
    base_path = save_vocab(tmp_path / "base_vocab.txt", _base_vocab_sample())
    out_path = tmp_path / "extended_vocab.txt"

    summary = extend_vocab_and_checkpoint(
        cfg=cfg,
        base_vocab_path=base_path,
        output_vocab_path=out_path,
    )
    assert summary["base_size"] == len(_base_vocab_sample())
    assert summary["new_size"] == len(_base_vocab_sample()) + 20
    loaded = load_vocab(out_path)
    assert len(loaded) == summary["new_size"]
    assert loaded[0] == " "


def test_force_reinit_overwrites_existing_pinyin_embeddings() -> None:
    # Simulate F5TTS_v1_Base where lowercase ě, ó, ń already exist in base_vocab
    base = [*_base_vocab_sample(), "ě", "ó", "ń"]
    dim = 16
    rng = np.random.default_rng(7)
    old_weight = rng.normal(0.0, 1.0, size=(len(base) + 1, dim)).astype(np.float32)

    # Give ě, ó, ń orthogonal dummy "Pinyin tone" vectors far from e, o, n
    pinyin_markers = {
        "ě": np.full(dim, -5.0, dtype=np.float32),
        "ó": np.full(dim, 7.0, dtype=np.float32),
        "ń": np.full(dim, -9.0, dtype=np.float32),
    }
    for tok, vec in pinyin_markers.items():
        old_weight[base.index(tok) + 1] = vec

    plan = plan_vocab_extension(
        base_tokens=base,
        candidate_tokens=["ě", "ó", "ń", "č"],
        init_map={"ě": "e", "ó": "o", "ń": "n", "č": "c"},
        force_reinit_tokens=["ě", "ó", "ń", "č"],
    )
    assert plan.reinitialized_tokens == ("ě", "ó", "ń")
    assert plan.added_tokens == ("č",)
    assert plan.new_size == len(base) + 1

    exact = resize_text_embeddings_np(old_weight, plan=plan, noise_std=0.0, seed=42)
    assert exact.shape == (len(base) + 2, dim)  # +1 filler +1 added 'č'
    assert np.array_equal(exact[0], old_weight[0])  # filler untouched
    for tok, base_ch in (("ě", "e"), ("ó", "o"), ("ń", "n")):
        row_idx = base.index(tok) + 1
        base_idx = base.index(base_ch) + 1
        assert np.allclose(exact[row_idx], old_weight[base_idx])
        assert not np.allclose(exact[row_idx], pinyin_markers[tok])

    noisy = resize_text_embeddings_np(old_weight, plan=plan, noise_std=1e-3, seed=42)
    e_caron_row = base.index("ě") + 1
    e_row = base.index("e") + 1
    cos_sim = float(
        np.dot(noisy[e_caron_row], old_weight[e_row])
        / (np.linalg.norm(noisy[e_caron_row]) * np.linalg.norm(old_weight[e_row]))
    )
    assert cos_sim > 0.999
