"""Upper Sorbian (hsb) text normalizer plugin."""

from __future__ import annotations

from wstts.text.base import TextNormalizer, register_normalizer


@register_normalizer("hsb")
class HsbTextNormalizer(TextNormalizer):
    """Normalizer for Upper Sorbian (Hornjoserbšćina).

    Includes `ź` (used in the standard Upper Sorbian digraph `dź`) alongside
    `č, ć, ě, ł, ń, ó, ř, š, ž`.
    """

    language = "hsb"
    diacritics: tuple[str, ...] = ("č", "ć", "ě", "ł", "ń", "ó", "ř", "š", "ź", "ž")
