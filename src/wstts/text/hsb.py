"""Upper Sorbian (hsb) text normalizer plugin."""

from __future__ import annotations

import re

from wstts.text.base import TextNormalizer, register_normalizer

_DOUBLE_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")
_SLASH_RE = re.compile(r"\s*/\s*")
_BRACKET_RE = re.compile(r"[\[\]]")
_FOREIGN_CHAR_TRANSLATION = str.maketrans(
    {
        "ß": "ss",
        "ä": "e",
        "Ä": "E",
        "ö": "o",
        "Ö": "O",
        "ü": "u",
        "Ü": "U",
        "á": "a",
        "Á": "A",
        "í": "i",
        "Í": "I",
        "ŕ": "r",
        "Ŕ": "R",
        "ś": "s",
        "Ś": "S",
    }
)


@register_normalizer("hsb")
class HsbTextNormalizer(TextNormalizer):
    """Normalizer for Upper Sorbian (Hornjoserbšćina).

    Includes `ź` (used in the standard Upper Sorbian digraph `dź`) alongside
    `č, ć, ě, ł, ń, ó, ř, š, ž`.
    """

    language = "hsb"
    diacritics: tuple[str, ...] = ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž")

    def _normalize_language(self, text: str) -> str:
        """Clean Upper Sorbian corpus punctuation quirks and map rare loanword chars."""
        cleaned = _DOUBLE_DOT_RE.sub(".", text)
        cleaned = _SLASH_RE.sub(" ", cleaned)
        cleaned = _BRACKET_RE.sub("", cleaned)
        cleaned = cleaned.translate(_FOREIGN_CHAR_TRANSLATION)
        return cleaned
