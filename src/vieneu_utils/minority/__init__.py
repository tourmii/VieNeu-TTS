"""Phoneme front-ends for minority languages of Vietnam, written for VieNeu-TTS v3 Turbo.

They replace the Vietnamese normalizer + sea-g2p pipeline, which mangles these
orthographies (ŏ -> o, ơ̆ split in two, Hmong tone letters read as English).
The output uses only symbols of the model's existing phoneme vocabulary.

    from vieneu_utils.minority import phonemize
    phonemize("Kơdră jang tơbôl 25 hriêng", "bana")
    phonemize("Txos nhiv no huyện Đức Trọng muôx 10 cxênhz", "hmongv")
"""
from __future__ import annotations

import functools

from .common import ALLOWED, check_symbols

LANGS = ("bana", "hmongv")
_ALIASES = {"bahnar": "bana", "ba_na": "bana", "hmong": "hmongv", "mong": "hmongv", "hmn": "hmongv"}


@functools.lru_cache(maxsize=None)
def get_frontend(lang: str):
    lang = _ALIASES.get(lang.lower(), lang.lower())
    if lang == "bana":
        from .bahnar import BahnarFrontend
        return BahnarFrontend()
    if lang == "hmongv":
        from .hmong import HmongFrontend
        return HmongFrontend()
    raise ValueError(f"unknown language {lang!r}; expected one of {LANGS}")


def phonemize(text: str, lang: str) -> str:
    """Raw text in ``lang`` -> phoneme string for ``engine.infer(phonemes=...)``."""
    return get_frontend(lang).phonemize(text)


__all__ = ["phonemize", "get_frontend", "LANGS", "ALLOWED", "check_symbols"]
