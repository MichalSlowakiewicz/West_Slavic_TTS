"""Text normalization plugins and registry."""

from wstts.text import hsb as _hsb  # noqa: F401
from wstts.text import szl as _szl  # noqa: F401
from wstts.text.base import (
    TextNormalizer,
    get_normalizer,
    list_normalizers,
    normalize_punctuation,
    normalize_unicode,
    register_normalizer,
)
from wstts.text.hsb import HsbTextNormalizer
from wstts.text.szl import SzlTextNormalizer

__all__ = [
    "HsbTextNormalizer",
    "SzlTextNormalizer",
    "TextNormalizer",
    "get_normalizer",
    "list_normalizers",
    "normalize_punctuation",
    "normalize_unicode",
    "register_normalizer",
]
