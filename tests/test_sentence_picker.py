"""Tests for greedy diphone-coverage sentence picker (Stage 2 corpus recording)."""

from __future__ import annotations

import pytest

from wstts.text import get_normalizer
from wstts.text.sentence_picker import extract_diphones, select_sentences_greedy


def test_extract_diphones_boundaries_and_lowercasing() -> None:
    diphones = extract_diphones("Ślōnsk")
    assert "^ś" in diphones
    assert "śl" in diphones
    assert "lō" in diphones
    assert "k$" in diphones


def test_select_sentences_greedy_prioritizes_silesian_diacritics() -> None:
    norm = get_normalizer("szl")
    pool = [
        # Plain ASCII-heavy filler sentences
        "To jest zwykły prosty tekst bez trudnych głosek.",
        "Ten drugi zwykły prosty tekst ma prawie same takie same słowa.",
        # Rich Silesian ślabikŏrz sentences with ã, ŏ, ō, ô, õ
        "Na Ślōnsku ôd zawdy godali piykniy z rŏdościōm i śpiywã.",
        "Ôjcowie mŏjich kamratōw idōm ku chałpie ze sōmsiadami õ.",
        # Out-of-alphabet / too short sentences that should be filtered out
        "Za krótkie.",
        "Zdanie z cyfrą 12345 powinno zostać odrzucone automatycznie.",
    ]

    result = select_sentences_greedy(pool, normalizer=norm, target_count=2)
    assert len(result.selected) == 2
    assert result.pool_size == 4
    assert result.diphone_coverage_ratio > 0.5

    # Both ślabikŏrz-rich sentences should be picked first due to diphone + diacritic boost
    combined = " ".join(result.selected).lower()
    for ch in ("ã", "ŏ", "ō", "ô", "õ"):
        assert ch in combined
        assert result.diacritic_counts[ch] >= 1


def test_select_sentences_invalid_count_and_empty_pool() -> None:
    norm = get_normalizer("hsb")
    with pytest.raises(ValueError):
        select_sentences_greedy(["Witajće k nam dźensa!"], normalizer=norm, target_count=0)

    empty_res = select_sentences_greedy(["123", ""], normalizer=norm, target_count=5)
    assert empty_res.selected == []
    assert empty_res.pool_size == 0
