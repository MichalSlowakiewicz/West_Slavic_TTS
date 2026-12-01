"""Silesian (szl, ślabikŏrz) text normalizer plugin for Stage 2."""

from __future__ import annotations

from wstts.text.base import TextNormalizer, register_normalizer


@register_normalizer("szl")
class SzlTextNormalizer(TextNormalizer):
    """Normalizer for Silesian (Ślōnsko godka) in ślabikŏrz orthography."""

    language = "szl"
    diacritics: tuple[str, ...] = (
        "ã",
        "ć",
        "ł",
        "ń",
        "ŏ",
        "ō",
        "ô",
        "õ",
        "ś",
        "ź",
        "ż",
    )
    silesian_unique_diacritics: tuple[str, ...] = ("ã", "ŏ", "ō", "ô", "õ")

    def _normalize_language(self, text: str) -> str:
        """Apply Stage 2 Silesian-specific abbreviation and number expansions."""
        text = self._expand_abbreviations(text)
        text = self._expand_numbers(text)
        return text

    def _expand_abbreviations(self, text: str) -> str:
        """Placeholder for Silesian abbreviation expansion (Stage 2)."""
        return text

    def _expand_numbers(self, text: str) -> str:
        """Placeholder for Silesian cardinal/ordinal number verbalization (Stage 2)."""
        return text
