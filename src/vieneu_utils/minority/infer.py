"""Synthesis for minority languages that bypasses the Vietnamese normalizer.

``Vieneu.infer(text)`` normalises the text as Vietnamese before anything else, and
its ``phoneme_dict`` is applied to the already-damaged text, so it cannot repair
Bahnar/Hmong. Here the text goes through this package's front-end and the phoneme
string is handed straight to the engine::

    tts.engine.infer(phonemes=..., speaker_emb=..., ref_codes=None, use_ref_codes=False)

which is exactly how the LoRA was trained (speaker embedding, no reference codes).
"""
from __future__ import annotations

import re
from typing import Iterator, List, Optional

import numpy as np

from . import phonemize

# Keep chunks well inside the engine's 300-frame (24 s) budget.
MAX_CHUNK_CHARS = 220
_SENT = re.compile(r"(?<=[.!?…;:])\s+|\n+")


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    """Sentences, merged up to ``max_chars``; over-long sentences are cut at commas."""
    chunks: List[str] = []
    for sent in (s.strip() for s in _SENT.split(text)):
        if not sent:
            continue
        parts = [sent]
        if len(sent) > max_chars:
            parts, cur = [], ""
            for piece in re.split(r"(?<=,)\s+", sent):
                if cur and len(cur) + len(piece) + 1 > max_chars:
                    parts.append(cur); cur = piece
                else:
                    cur = f"{cur} {piece}".strip()
            if cur:
                parts.append(cur)
        for p in parts:
            if chunks and len(chunks[-1]) + len(p) + 1 <= max_chars // 2:
                chunks[-1] += " " + p                       # glue very short sentences
            else:
                chunks.append(p)
    return chunks


def phoneme_chunks(text: str, lang: str, max_chars: int = MAX_CHUNK_CHARS) -> List[str]:
    return [p for p in (phonemize(c, lang) for c in split_text(text, max_chars)) if p]


def synthesize_iter(tts, text: str, lang: str, speaker_emb, *, max_chars: int = MAX_CHUNK_CHARS,
                    **gen_kwargs) -> Iterator[np.ndarray]:
    """Yield one waveform per chunk (``tts.sample_rate``)."""
    emb = np.asarray(speaker_emb, dtype=np.float32).reshape(-1)
    for ph in phoneme_chunks(text, lang, max_chars):
        wav = tts.engine.infer(phonemes=ph, speaker_emb=emb, ref_codes=None,
                               use_ref_codes=False, **gen_kwargs)
        yield np.asarray(wav, dtype=np.float32).reshape(-1)


def synthesize(tts, text: str, lang: str, speaker_emb, *, silence_s: float = 0.15,
               max_chars: int = MAX_CHUNK_CHARS, **gen_kwargs) -> np.ndarray:
    """Whole text -> one waveform at ``tts.sample_rate``."""
    sr = int(getattr(tts, "sample_rate", 48_000))
    gap = np.zeros(int(silence_s * sr), dtype=np.float32)
    out: List[np.ndarray] = []
    for wav in synthesize_iter(tts, text, lang, speaker_emb, max_chars=max_chars, **gen_kwargs):
        if out:
            out.append(gap)
        out.append(wav)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def voice_embedding(tts, voice: Optional[str] = None, ref_audio: Optional[str] = None) -> np.ndarray:
    """Speaker embedding of a preset voice (make_voice.py) or of a reference clip."""
    if ref_audio is not None:
        return np.asarray(tts.engine.extract_speaker_emb(str(ref_audio)), dtype=np.float32).reshape(-1)
    return np.asarray(tts.get_preset_voice(voice)["speaker_emb"], dtype=np.float32).reshape(-1)
