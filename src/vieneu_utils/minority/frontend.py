"""Text -> phonemes for one minority language: numbers, words, acronyms, punctuation."""
from __future__ import annotations

import functools
import logging
from typing import List, Optional, Tuple

from .common import (GLOTTAL, LangSpec, glottal_presyllables, STRESS, SECONDARY, check_symbols, has_vi_tone, join_pieces,
                     letters, parse_number, punct_symbol, render, spell_acronym, syllabify,
                     tokenize, vi_word, is_vowel)

logger = logging.getLogger("Vieneu.Minority")

# A word of a number verbalizer: (spelling, force Vietnamese G2P)
NumWord = Tuple[str, bool]


class MinorityFrontend:
    """Subclasses give the LangSpec and the number words."""

    spec: LangSpec
    #: sea-g2p would say these as Vietnamese; numbers may borrow them ("không", "phẩy").
    lang: str = ""

    # ── numbers (override) ──────────────────────────────────────────────────
    def int_words(self, n: int) -> List[NumWord]:
        raise NotImplementedError

    def decimal_words(self) -> List[NumWord]:
        raise NotImplementedError

    def percent_words(self) -> List[NumWord]:
        raise NotImplementedError

    def digit_words(self, digits: str) -> List[NumWord]:
        out: List[NumWord] = []
        for d in digits:
            out += self.int_words(int(d))
        return out

    def number_words(self, s: str) -> List[NumWord]:
        whole, frac = parse_number(s)
        # phone numbers, codes, numbers past the trillions: digit by digit
        too_long = whole >= 10 ** 15 or (len(s) > 1 and s[0] == "0" and frac is None)
        words = self.digit_words(s.split(",")[0].replace(".", "")) if too_long else self.int_words(whole)
        if frac is not None:
            words += self.decimal_words()
            # "2,75" -> two point seventy-five; "0,05" / long fractions digit by digit
            words += self.int_words(int(frac)) if len(frac) <= 2 and not frac.startswith("0") \
                else self.digit_words(frac)
        return words

    # ── words ───────────────────────────────────────────────────────────────
    def is_acronym(self, word: str) -> bool:
        keys = [k for k in letters(word) if k != GLOTTAL]
        if not any(is_vowel(k) for k in keys):
            return True                                  # tp, bhxh, HĐND
        return word.isupper() and 2 <= len(word) <= 5

    def word_syllables(self, word: str) -> List[str]:
        """One orthographic word (no digits) -> list of rendered syllables."""
        if has_vi_tone(word):
            # Vietnamese names/loans -> sea-g2p. Minority names written with Vietnamese
            # tone marks (K’Nớ, M’Đrắk, Pắk, Ƀác) break it: map them natively instead,
            # keeping the written tone on its syllable.
            if GLOTTAL not in letters(word):
                p = vi_word(word)
                if p and not check_symbols(p):
                    return [p]
            return self._native(word.lower())
        if self.is_acronym(word):
            return [spell_acronym(word)]
        return self._native(word.lower())

    @functools.lru_cache(maxsize=65536)
    def _native(self, word: str) -> List[str]:
        keys = glottal_presyllables(letters(word))
        if not self.spec.keep_apostrophe:
            keys = [k for k in keys if k != GLOTTAL]
        tone = self.spec.default_tone
        if self.spec.tone_split is not None:
            keys, t = self.spec.tone_split(keys)
            if t is not None:
                tone = t
        sylls = syllabify(keys, self.spec)
        if not sylls:
            return [spell_acronym(word)] if any(k != GLOTTAL for k in keys) else []
        out = []
        for i, s in enumerate(sylls):
            stress = STRESS if i == len(sylls) - 1 else SECONDARY   # iambic: last syllable is the main one
            out.append(render(s, self.spec, tone, stress))
        return out

    def _num_pieces(self, words: List[NumWord]) -> List[str]:
        out: List[str] = []
        for w, force_vi in words:
            for part in w.split():
                out += [vi_word(part)] if force_vi else self.word_syllables(part)
        return out

    # ── text ────────────────────────────────────────────────────────────────
    def phonemize(self, text: str) -> str:
        pieces: List[str] = []
        toks = list(tokenize(text))
        for i, (kind, val) in enumerate(toks):
            if kind == "num":
                pieces += self._num_pieces(self.number_words(val))
            elif kind == "word":
                for part in val.replace("-", " ").split():
                    pieces += self.word_syllables(part)
            elif kind == "pct":
                pieces += self._num_pieces(self.percent_words())
            elif kind == "dash":
                prev = next((k for k, _ in reversed(toks[:i]) if k != "space"), None)
                nxt = next((k for k, _ in toks[i + 1:] if k != "space"), None)
                # 2022-2023, 5-7: a short pause. đĭ-đăng (compound): nothing. " - ": pause.
                if prev == "num" or nxt == "num" or val.strip() != val:
                    pieces.append(",")
            elif kind == "punct":
                pieces.append(punct_symbol(val))
        phon = join_pieces(pieces)
        bad = check_symbols(phon)
        if bad:   # cannot happen with the tables as shipped; keep the guard for edits to them
            logger.warning("%s front-end produced symbols outside the vocabulary: %s", self.lang, bad)
        return phon
