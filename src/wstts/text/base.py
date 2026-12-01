"""Base interface, shared punctuation normalization, and registry for text normalizers."""

from __future__ import annotations

import re
import string
import unicodedata
from collections.abc import Callable
from typing import Literal

UnicodeForm = Literal["NFC", "NFD", "NFKC", "NFKD"]

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_WHITESPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u201e": '"',  # „
        "\u201c": '"',  # “
        "\u201d": '"',  # ”
        "\u00ab": '"',  # «
        "\u00bb": '"',  # »
        "\u201a": "'",  # ‚
        "\u2018": "'",  # ‘
        "\u2019": "'",  # ’
        "\u2014": "-",  # —
        "\u2013": "-",  # –
        "\u2015": "-",  # ―
        "\u2212": "-",  # −
        "\u00a0": " ",  # NBSP
    }
)

ASCII_LETTERS: frozenset[str] = frozenset(string.ascii_letters)
STANDARD_PUNCTUATION: frozenset[str] = frozenset(" .,!?;:-'\"()")


def normalize_unicode(text: str, form: UnicodeForm = "NFC") -> str:
    """Normalize text to the requested Unicode normalization form."""
    return unicodedata.normalize(form, text)


def normalize_punctuation(text: str) -> str:
    """Normalize typographic quotes, dashes, ellipsis, and whitespace."""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = cleaned.replace("\u2026", "...")
    cleaned = cleaned.translate(_QUOTE_TRANSLATION)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned


class TextNormalizer:
    """Base class for language-specific TTS text normalizers."""

    language: str = ""
    diacritics: tuple[str, ...] = ()
    unicode_form: UnicodeForm = "NFC"

    def __init__(self, lowercase: bool = False) -> None:
        self.lowercase = lowercase

    @property
    def allowed_chars(self) -> frozenset[str]:
        """Return the set of expected characters after normalization."""
        diacritic_cases = {ch for d in self.diacritics for ch in (d.lower(), d.upper())}
        return ASCII_LETTERS | STANDARD_PUNCTUATION | diacritic_cases

    def normalize(self, text: str) -> str:
        """Apply Unicode, punctuation, and language-specific normalization."""
        result = normalize_unicode(text, form=self.unicode_form)
        result = self._normalize_language(result)
        result = normalize_punctuation(result)
        if self.lowercase:
            result = result.lower()
        return result

    def _normalize_language(self, text: str) -> str:
        """Hook for subclasses to perform language-specific expansions or cleanups."""
        return text

    def find_unexpected_chars(self, text: str) -> set[str]:
        """Return characters in text that fall outside the expected language alphabet."""
        allowed = self.allowed_chars
        return {ch for ch in text if ch not in allowed}

    def diacritic_counts(self, text: str) -> dict[str, int]:
        """Count occurrences (case-insensitive) of each target diacritic in text."""
        lowered = text.lower()
        return {d: lowered.count(d) for d in self.diacritics}


_REGISTRY: dict[str, type[TextNormalizer]] = {}


def register_normalizer(name: str) -> Callable[[type[TextNormalizer]], type[TextNormalizer]]:
    """Class decorator registering a TextNormalizer implementation under a key."""

    def _decorator(cls: type[TextNormalizer]) -> type[TextNormalizer]:
        _REGISTRY[name] = cls
        return cls

    return _decorator


def get_normalizer(name: str, **kwargs: bool) -> TextNormalizer:
    """Instantiate a registered TextNormalizer by name."""
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(f"Unknown text normalizer '{name}'. Available: {available}")
    return _REGISTRY[name](**kwargs)


def list_normalizers() -> list[str]:
    """Return sorted names of all registered text normalizers."""
    return sorted(_REGISTRY)
