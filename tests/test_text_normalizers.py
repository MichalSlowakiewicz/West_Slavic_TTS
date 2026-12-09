"""Tests for language-agnostic text normalizer registry and hsb/szl plugins."""

from __future__ import annotations

import unicodedata

import pytest

from wstts.text import HsbTextNormalizer, SzlTextNormalizer, get_normalizer, list_normalizers


def test_normalizer_registry() -> None:
    registered = list_normalizers()
    assert "hsb" in registered
    assert "szl" in registered
    assert isinstance(get_normalizer("hsb"), HsbTextNormalizer)
    assert isinstance(get_normalizer("szl"), SzlTextNormalizer)
    with pytest.raises(KeyError):
        get_normalizer("unknown-lang")


def test_hsb_nfc_and_punctuation_normalization() -> None:
    norm = get_normalizer("hsb")
    # Decomposed NFD input with typographic quotes, em-dash, NBSP, ellipsis, zero-width space
    raw_hsb = (
        "„Witajće\u00a0k\u200b nam!” — dźěłaš\u2026 "
        "č, ć, ě, ł, ń, ó, ř, š, ź, ž ."
    )
    nfd_sample = unicodedata.normalize("NFD", raw_hsb)
    cleaned = norm.normalize(nfd_sample)

    assert unicodedata.is_normalized("NFC", cleaned)
    assert cleaned == '"Witajće k nam!" - dźěłaš... č, ć, ě, ł, ń, ó, ř, š, ź, ž.'
    assert norm.find_unexpected_chars(cleaned) == set()

    counts = norm.diacritic_counts(cleaned)
    for ch in ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž"):
        assert counts[ch] >= 1


def test_hsb_detects_unexpected_characters() -> None:
    norm = get_normalizer("hsb")
    unexpected = norm.find_unexpected_chars("Dźěćo ma 12 lět a ä/ü.")
    assert {"1", "2", "ä", "ü"}.issubset(unexpected)


def test_hsb_cleans_double_dots_slashes_brackets_and_foreign_chars() -> None:
    norm = get_normalizer("hsb")
    raw = "Wo tym wě.. [komentar] a/b Müller, Größe, Kŕič, ślónski!"
    cleaned = norm.normalize(raw)
    assert ".." not in cleaned
    assert "..." not in cleaned
    assert "/" not in cleaned
    assert "[" not in cleaned and "]" not in cleaned
    assert "Muller" in cleaned
    assert "Grosse" in cleaned
    assert "Krič" in cleaned
    assert norm.find_unexpected_chars(cleaned) == set()
    # Genuine triple ellipsis must still be preserved
    assert norm.normalize("Čakajće…") == "Čakajće..."


def test_szl_slabikorz_normalization_and_hooks() -> None:
    norm = get_normalizer("szl")
    raw_szl = "„Ślōnsko godka” — ã, ŏ, ō, ô, õ , ć, ł, ń, ś, ź, ż !"
    nfd_sample = unicodedata.normalize("NFD", raw_szl)
    cleaned = norm.normalize(nfd_sample)

    assert unicodedata.is_normalized("NFC", cleaned)
    assert cleaned == '"Ślōnsko godka" - ã, ŏ, ō, ô, õ, ć, ł, ń, ś, ź, ż!'
    assert norm.find_unexpected_chars(cleaned) == set()
    counts = norm.diacritic_counts(cleaned)
    for ch in ("ã", "ŏ", "ō", "ô", "õ", "ć", "ł", "ń", "ś", "ź", "ż"):
        assert counts[ch] >= 1
