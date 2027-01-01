"""Bahnar (Kontum Latin orthography, as in the VOV4 / Bible / dictionary corpora).

Bahnar has no lexical tone. Every syllable gets the same tone: ngang (level), which
sea-g2p writes as *no digit*. Words are sesquisyllabic (tơ.drong, hơ.nơ̆ng): the
last syllable carries primary stress ˈ, presyllables secondary stress ˌ.

Spelling -> phoneme choices (closest symbol already in the vocabulary):
    ƀ, 'b -> b      (ɓ is not in the vocab; Vietnamese b is itself implosive)
    đ, 'đ -> ɗ      č, ch -> tʃ (onset) / c (coda)    j -> dʒ   ñ, nh -> ɲ
    'l 'm 'n 'ng 'nh 'y 'w (pre-glottalised sonorants) -> ʔ + sonorant
    vowel length: the breve marks a short vowel. sea-g2p already writes a/ă as aː/a
    and ơ/â as əː/ə; the same convention is extended to every vowel, so plain
    e ê i o ô u ư get ː (ɛː eː iː ɔː oː uː yː) and ĕ ê̆ ĭ ŏ ô̆ ŭ ư̆ stay short
    (ɛ e i ɔ o u y). There is no "short" symbol in the vocabulary; ː is a trained token.
    final c/k/ch -> c (sea-g2p's velar/palatal coda), final t -> t̪, h l r s kept

Numbers (news register, mined from the bana-vi parallel corpus):
    1 minh  2 'băl  3 pêng  4 puăn  5 pơđăm  6 tơdrâu  7 tơpơh  8 tơhngam  9 tơxĭnh
    10 minh jĭt   N0 = N jĭt   hundred hriêng   thousand rơbâu   million triu   billion ti
    0 không   "lẻ" le   decimal point phei   percent phân trăm
"""
from __future__ import annotations

from typing import List

from .common import GLOTTAL, VOWEL, LangSpec
from .frontend import MinorityFrontend, NumWord

ONSET = {
    "b": "b", "ƀ": "b", "c": "k", "ch": "tʃ", "č": "tʃ", "d": "d", "đ": "ɗ",
    "g": "ɡ", "gh": "ɡ", "h": "h", "j": "dʒ", "k": "k", "kh": "kh", "l": "l",
    "m": "m", "n": "n", "ng": "ŋ", "ngh": "ŋ", "nh": "ɲ", "ñ": "ɲ", "p": "p",
    "ph": "f", "q": "k", "r": "ɹ", "s": "s", "t": "t̪", "th": "t", "v": "v",
    "w": "w", "x": "s", "y": "j", "z": "z", "f": "f", GLOTTAL: "ʔ",
}
CODA = {
    "p": "p", "t": "t̪", "c": "c", "k": "c", "ch": "c", "č": "c", "m": "m", "n": "n",
    "ng": "ŋ", "nh": "ɲ", "ñ": "ɲ", "h": "h", "l": "l", "r": "ɹ", "s": "s", "x": "s",
    GLOTTAL: "",
}

# plain vowels long, breve vowels short (see module docstring)
VOWELS = dict(VOWEL)
VOWELS.update({"e": "ɛː", "e^": "eː", "i": "iː", "y": "iː", "o": "ɔː", "o^": "oː",
               "u": "uː", "u+": "yː"})

SPEC = LangSpec(
    name="bana",
    vowels=VOWELS,
    onset=ONSET,
    coda=CODA,
    default_tone="",                 # ngang everywhere (Bahnar is not tonal)
    keep_apostrophe=True,
    glottal_drop_before=("b", "ƀ", "đ"),
)

UNITS = ["không", "minh", "'băl", "pêng", "puăn", "pơđăm", "tơdrâu", "tơpơh", "tơhngam", "tơxĭnh"]
TEN, HUNDRED, THOUSAND, MILLION, BILLION = "jĭt", "hriêng", "rơbâu", "triu", "ti"


def _below_100(n: int) -> List[str]:
    if n < 10:
        return [UNITS[n]]
    t, u = divmod(n, 10)
    out = [UNITS[t], TEN]                       # 10 = minh jĭt, 20 = 'băl jĭt
    if u:
        out.append(UNITS[u])
    return out


def _below_1000(n: int, full: bool) -> List[str]:
    """full: inside a bigger number, so 0 hundreds is said ("không hriêng") as in Vietnamese."""
    h, r = divmod(n, 100)
    out: List[str] = []
    if h or full:
        out += [UNITS[h], HUNDRED]
        if r and r < 10:
            out.append("le")
    if r or not out:
        out += _below_100(r)
    return out


def int_words(n: int) -> List[str]:
    if n == 0:
        return [UNITS[0]]
    out: List[str] = []
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    scales = ["", THOUSAND, MILLION, BILLION, THOUSAND + " " + BILLION]
    first = True
    for idx in range(len(groups) - 1, -1, -1):
        g = groups[idx]
        if g == 0:
            continue
        out += _below_1000(g, full=not first)
        if scales[idx]:
            out += scales[idx].split()
        first = False
    return out


class BahnarFrontend(MinorityFrontend):
    spec = SPEC
    lang = "bana"

    def int_words(self, n: int) -> List[NumWord]:
        # "không" (zero) is the Vietnamese loan: say it the Vietnamese way
        return [(w, w == "không") for w in int_words(n)]

    def decimal_words(self) -> List[NumWord]:
        return [("phei", False)]

    def percent_words(self) -> List[NumWord]:
        return [("phân", False), ("trăm", False)]
