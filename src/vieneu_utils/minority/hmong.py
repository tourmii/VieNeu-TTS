"""Hmong in the Vietnamese Hmong script (chữ Hmông Việt, 1961; Sa Pa Mông Hoa standard).

Each syllable is written onset + rhyme + tone letter. The eight tones are mapped to
the seven tone symbols sea-g2p already uses (ngang = no digit, 1, 2, ɜ, 4, 5, 6) by
pitch shape, plus one two-symbol sequence for the rarest tone:

    letter  RPA  pitch (White Hmong)       -> VieNeu tone         reason
    (none)   -   mid level 33              -> ""  (ngang)         level
    z        b   high level 55             -> "1"                 level; sea-g2p's other ngang mark
    x        j   high falling 52           -> "5" (ngã)           high, with a break
    r        v   mid rising 24             -> "ɜ" (sắc)           rising
    k        s   low level 22              -> "4" (hỏi)           low start
    s        g   low falling, breathy 42   -> "2" (huyền)         low falling, breathy
    v        m   low creaky 21             -> "6" (nặng)          low, glottalised
    l        d   low rising 213            -> "64"                creaky start + rise

The letter<->RPA pairs were read off cognates in the hmongv-vi corpus (nhoz=nyob,
ntux=ntuj, ntơưr=ntawv, hêik=hais, txos=txog, cơưv=kawm, ziv=yim, chuôx=cuaj …).
The model does not need the pitch guesses to be exact — it needs 8 distinct,
consistent symbols, and starts from a pitch shape that is close.

Consonants: Hmong contrasts that Vietnamese lacks are kept apart with sequences of
existing symbols rather than merged: aspiration (ph, th, kh, cx = tsh), prenasalised
stops (b = mb, g = ŋk, nt, nx, nz, nj, nr …), retroflexes (ts = tʃ, tr = tɹ, s = ʃ),
the four back stops c / k / q / kr (k, ɡ, x, kɹ), palatal ch = kj, sh = sj and
hl = hl. (IPA c, ɕ/ç and ɬ exist as vocabulary tokens, but their embeddings were
never trained and LoRA keeps embeddings frozen, so they would carry no signal.)

Numbers (from the corpus: "Iz puô câuv trâu" = 116, "pêz châus ziv" = 38):
    1 iz  2 aoz  3 pêz  4 plâuz  5 tsiz  6 trâu  7 shang  8 ziv  9 chuôx  10 câuv
    11-19 câuv N    20 nênhl gâuv    N0 = N châus (after a z/x-tone unit) | N châuv
    100 puô   "lẻ" lênhx   1000 cxênhz   10^6 tsaov   10^9 tyv   % phênhv puôk
    0, decimal point: the Vietnamese loans "không", "phẩy" (no native word in the corpus)
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .common import LangSpec, Nucleus, is_vowel
from .frontend import MinorityFrontend, NumWord

TONE = {"z": "1", "x": "5", "r": "ɜ", "k": "4", "s": "2", "v": "6", "l": "64"}

ONSET = {
    "b": "mb", "bl": "mbl", "bh": "mph", "c": "k", "ch": "kj", "cx": "tsh", "d": "d",
    "dr": "dɹ", "đ": "ɗ", "đh": "ɗh", "đr": "ɗɹ", "f": "f", "g": "ŋk", "gr": "ŋɡ",
    "h": "h", "hl": "hl", "hm": "hm", "hn": "hn", "hnh": "hɲ", "j": "ʒ", "k": "ɡ",
    "kh": "kh", "kr": "kɹ", "l": "l", "m": "m", "mn": "mn", "n": "n", "nd": "nd",
    "ng": "ŋ", "nh": "ɲ", "nj": "ɲc", "nq": "ŋx", "nr": "ntɹ", "nt": "nt̪", "nth": "nt",
    "nx": "nts", "nz": "ntʃ", "p": "p", "ph": "ph", "pl": "pl", "q": "x", "r": "ɹ",
    "s": "ʃ", "sh": "sj", "t": "t̪", "th": "t", "tr": "tɹ", "ts": "tʃ", "tx": "ts",
    "v": "v", "w": "w", "x": "s", "y": "j", "z": "z",
}
# Native Hmong has only nasal codas; the stops come from Vietnamese loans (thôn, Đoanx).
CODA = {"ng": "ŋ", "nh": "ɲ", "n": "n", "m": "m", "c": "c", "ch": "c", "t": "t̪", "p": "p"}

VOWEL_OVERRIDES = {
    ("o+", "u+"): Nucleus(vowel="əɪ", tone_after_glide=True),   # ơư = RPA aw [aɨ]
    ("e", "i"): Nucleus(vowel="aː", glide="j"),                   # ei / êi = RPA ai
    ("e^", "i"): Nucleus(vowel="aː", glide="j"),
    ("a^", "u"): Nucleus(vowel="ə", glide="w"),                   # âu = RPA au
    ("a", "o"): Nucleus(vowel="aː", glide="w"),                   # ao  = RPA ob-type [ɔ]~[aw]
}


def split_tone(keys: List[str]) -> Tuple[List[str], Optional[str]]:
    """Strip the final tone letter. 'ndâuk' -> ('ndâu', '4'); 'trâu' -> unmarked."""
    if len(keys) >= 2 and keys[-1] in TONE:
        prev = keys[-2]
        # the letter is a tone after a vowel or a nasal coda (kônz, cxênhz), never a coda itself
        if is_vowel(prev) or (prev in ("n", "g", "h", "m") and any(is_vowel(k) for k in keys[:-2])):
            return keys[:-1], TONE[keys[-1]]
    return keys, None


SPEC = LangSpec(
    name="hmongv",
    onset=ONSET,
    coda=CODA,
    vowel_overrides=VOWEL_OVERRIDES,
    default_tone="",
    tone_split=split_tone,
    keep_apostrophe=False,
)

UNITS = ["", "iz", "aoz", "pêz", "plâuz", "tsiz", "trâu", "shang", "ziv", "chuôx"]
ZERO: NumWord = ("không", True)


def _below_100(n: int) -> List[NumWord]:
    t, u = divmod(n, 10)
    if t == 0:
        out = []
    elif t == 1:
        out = [("câuv", False)]
    elif t == 2:
        out = [("nênhl", False), ("gâuv", False)]
    else:
        # tone sandhi seen in the corpus: pêz châus, chuôx châus / trâu châuv, shang châuv
        out = [(UNITS[t], False), ("châus" if UNITS[t][-1] in "zx" else "châuv", False)]
    if u:
        out.append((UNITS[u], False))
    return out


def _below_1000(n: int, full: bool) -> List[NumWord]:
    h, r = divmod(n, 100)
    out: List[NumWord] = []
    if h:
        out += [(UNITS[h], False), ("puô", False)]
    elif full and r:
        out += [ZERO, ("puô", False)]
    if r and r < 10 and out:
        out.append(("lênhx", False))
    out += _below_100(r)
    return out


def int_words(n: int) -> List[NumWord]:
    if n == 0:
        return [ZERO]
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    scales = [[], [("cxênhz", False)], [("tsaov", False)], [("tyv", False)],
              [("cxênhz", False), ("tyv", False)]]
    out: List[NumWord] = []
    first = True
    for idx in range(len(groups) - 1, -1, -1):
        g = groups[idx]
        if g == 0:
            continue
        out += _below_1000(g, full=not first)
        out += scales[idx]
        first = False
    return out


class HmongFrontend(MinorityFrontend):
    spec = SPEC
    lang = "hmongv"

    def int_words(self, n: int) -> List[NumWord]:
        return int_words(n)

    def digit_words(self, digits: str) -> List[NumWord]:
        return [ZERO if d == "0" else (UNITS[int(d)], False) for d in digits]

    def decimal_words(self) -> List[NumWord]:
        return [("phẩy", True)]

    def percent_words(self) -> List[NumWord]:
        return [("phênhv", False), ("puôk", False)]
