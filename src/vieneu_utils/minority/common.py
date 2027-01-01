"""Shared machinery of the minority-language front-ends (Bahnar, Hmong).

The VieNeu v3 Turbo phoneme vocabulary is a byte-level BPE built on the output
of sea-g2p (Vietnamese + English IPA, Vietnamese tone digits). This module turns
an orthographic word into a string in exactly that format:

    onset + medial-w + stress + nucleus + tone + coda      e.g.  kwˈaː2n,  tʃˈyəɜc

and nothing else: every symbol it can emit is in ``ALLOWED``, which is the set of
characters sea-g2p itself produces (measured on 4 000 Vietnamese sentences) plus
the glottal stop ʔ, a vocabulary token with a trained embedding.

The Vietnamese normalizer is never called. Words that carry a Vietnamese tone
mark (Vietnamese names, loanwords) go through sea-g2p's G2P alone, word by word,
which does not touch the minority-language words around them.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ── Symbol inventory ──────────────────────────────────────────────────────────
# Characters sea-g2p emits (Vietnamese + English), i.e. tokens whose embeddings the
# model was trained on. Measured, not guessed: see tests/test_minority_frontend.py.
SEA_G2P_SYMBOLS = set("ˈˌːa t̪ɜə2n6iŋkjwyo4ɛʃmɗceɲɔuvhslbz5fxp-ɪɹɣɑd1æʊʒɡʌɐɚðɾθ")
# Vocabulary tokens used on purpose for sounds Vietnamese lacks. Only ʔ qualifies:
# LoRA training freezes the embeddings, and of the IPA tokens sea-g2p never emits,
# ʔ is the one whose embedding row was trained (ɬ and ç are in the vocabulary but
# their rows are still close to the shared init vector, so they are not used).
EXTRA_SYMBOLS = set("ʔ")
PUNCT_SYMBOLS = set(",.?!")
ALLOWED = SEA_G2P_SYMBOLS | EXTRA_SYMBOLS | PUNCT_SYMBOLS | {" "}

STRESS, SECONDARY = "ˈ", "ˌ"

# ── Grapheme canonicalisation ─────────────────────────────────────────────────
# A letter is (base, marks). Marks are named so tables stay readable in ASCII:
#   ^ circumflex   + horn   ( breve   v caron   ~ tilde   and the Vietnamese
#   tone marks ` ' ? . (grave, acute, hook, dot) which route a word to sea-g2p.
_MARK = {"\u0302": "^", "\u031b": "+", "\u0306": "(", "\u030c": "v", "\u0303": "~",
         "\u0300": "`", "\u0301": "'", "\u0309": "?", "\u0323": "."}
_MARK_ORDER = "^+(v~"
VI_TONE_MARKS = set("`'?.")
APOSTROPHES = "'‘’`ʼ"
GLOTTAL = "ʔ"          # letter key of an apostrophe (Bahnar glottal stop)
VOWEL_BASES = set("aeiouy")


def letters(word: str) -> List[str]:
    """Split a word into canonical letter keys: 'ơ̆' -> 'o+(', 'ñ' -> 'ñ', 'Ƀ' -> 'ƀ'."""
    word = word.lower().replace("ð", "đ").replace("ɓ", "ƀ")   # Ð is a common typo for Đ
    out: List[str] = []
    for ch in unicodedata.normalize("NFD", word):
        m = _MARK.get(ch)
        if m is not None and out:
            out[-1] += m
        elif unicodedata.category(ch) == "Mn":
            continue                                              # unknown mark: drop
        elif ch in APOSTROPHES:
            out.append(GLOTTAL)
        else:
            out.append(ch)
    # canonical mark order; fold the two consonants written with a mark
    res = []
    for k in out:
        base, marks = k[0], k[1:]
        if base == "n" and "~" in marks:
            res.append("ñ"); continue
        if base == "c" and "v" in marks:
            res.append("č"); continue
        if base not in VOWEL_BASES:
            marks = "".join(c for c in marks if c not in "^+(~")  # no meaning on consonants
        keep = "".join(c for c in _MARK_ORDER if c in marks)
        tones = "".join(c for c in marks if c in VI_TONE_MARKS)
        res.append(base + keep + tones)
    return res


def has_vi_tone(word: str) -> bool:
    """True when the word carries a Vietnamese tone mark (à á ả ã ạ …, but not ñ)."""
    return any(any(c in VI_TONE_MARKS for c in k[1:]) for k in letters(word))


def strip_tone(key: str) -> str:
    return "".join(c for c in key if c not in VI_TONE_MARKS)


def is_vowel(key: str) -> bool:
    return key[0] in VOWEL_BASES


def glottal_presyllables(keys: List[str]) -> List[str]:
    """K’Nớ, M’Đrắk, H’Hồng: an apostrophe between two consonants stands for a
    reduced vowel (kə.nớ). Written as ơ̆, i.e. a short schwa."""
    out = list(keys)
    for i in range(1, len(out) - 1):
        if out[i] == GLOTTAL and not is_vowel(out[i - 1]) and out[i - 1] != GLOTTAL \
                and not is_vowel(out[i + 1]) and out[i + 1] != GLOTTAL:
            out[i] = "o+("
    return out


# ── Vowels ────────────────────────────────────────────────────────────────────
# Default vowel values follow sea-g2p's Vietnamese: a=aː, ă=a, â=ə, ơ=əː, ư=y.
VOWEL = {
    "a": "aː", "a(": "a", "a^": "ə", "a^(": "ə",
    "e": "ɛ", "e(": "ɛ", "e^": "e", "e^(": "e",
    "i": "i", "i(": "i", "y": "i",
    "o": "ɔ", "o(": "ɔ", "o^": "o", "o^(": "o", "o+": "əː", "o+(": "ə",
    "u": "u", "u(": "u", "u+": "y", "u+(": "y",
}
# Two-letter nuclei (Vietnamese-style centring diphthongs). Value: (open, closed)
# — sea-g2p writes iə in an open syllable ("ia") and iɛ before a coda ("iên").
DIPHTHONG = {
    ("i", "e^"): ("iə", "iɛ"), ("y", "e^"): ("iə", "iɛ"), ("i", "a"): ("iə", "iɛ"),
    ("i", "e"): ("iə", "iɛ"), ("i", "e("): ("iə", "iɛ"), ("i(", "e("): ("iə", "iɛ"),
    ("i(", "e"): ("iə", "iɛ"), ("i", "e^("): ("iə", "iɛ"),
    ("u", "o^"): ("uə", "uə"), ("u", "a"): ("uə", "uə"), ("u", "o^("): ("uə", "uə"),
    ("u(", "o^"): ("uə", "uə"), ("u", "o"): ("uə", "uə"),
    ("u+", "o+"): ("yə", "yə"), ("u+", "a"): ("yə", "yə"), ("u+", "o+("): ("yə", "yə"),
}
# Medial w: o before a/ă/e, u before ê/y/â/ơ/ă (and any vowel after q).
_MEDIAL_NEXT = {"o": {"a", "a(", "e"}, "u": {"e^", "y", "a^", "o+", "a(", "e^("}}
GLIDE = {"i": "j", "y": "j", "i(": "j", "u": "w", "o": "w", "u(": "w", "o(": "w"}


@dataclass
class Nucleus:
    medial: str = ""     # "w" or ""
    vowel: str = ""      # IPA nucleus
    glide: str = ""      # "j" / "w" off-glide (goes after the tone), or ""
    tone_after_glide: bool = False   # sea-g2p puts the tone after "əɪ" (ây), not inside it


def split_vowel_run(run: Sequence[str], after_q: bool,
                    overrides: Dict[Tuple[str, ...], Nucleus],
                    vowels: Optional[Dict[str, str]] = None) -> List[Tuple[Nucleus, int]]:
    """Cut a run of vowel letters into nuclei. Returns [(nucleus, n_letters_used)].

    A run that holds more than one syllable (e.g. ``ôa`` in Jêhôahas) is split at
    the first point no known pattern covers.
    """
    out: List[Tuple[Nucleus, int]] = []
    i = 0
    while i < len(run):
        rest = tuple(run[i:])
        # 1. language-specific whole patterns (Hmong ơư, ei …), longest first
        hit = None
        for n in range(min(3, len(rest)), 0, -1):
            if rest[:n] in overrides:
                hit = (overrides[rest[:n]], n); break
        if hit:
            out.append(hit); i += hit[1]; after_q = False; continue
        nuc, used = Nucleus(), 0
        # 2. medial w
        if len(rest) >= 2 and rest[0] in ("o", "u") and (
                rest[1] in _MEDIAL_NEXT[rest[0]] or (after_q and rest[0] == "u")):
            nuc.medial, used = "w", 1
        # 3. nucleus: diphthong or single vowel
        pair = rest[used:used + 2]
        if len(pair) == 2 and pair in DIPHTHONG:
            closed = len(rest) > used + 2 and rest[used + 2] in GLIDE
            nuc.vowel = DIPHTHONG[pair][1 if closed else 0]
            used += 2
        else:
            table = vowels or VOWEL
            nuc.vowel = table.get(rest[used], table.get(rest[used][:1], "ə"))
            used += 1
        # 4. off-glide
        if used < len(rest) and rest[used] in GLIDE:
            g = GLIDE[rest[used]]
            if not (g == "w" and nuc.vowel.endswith("u")) and not (g == "j" and nuc.vowel.endswith("i")):
                nuc.glide = g
                used += 1
        out.append((nuc, used)); i += used; after_q = False
    return out


# ── Language specification ────────────────────────────────────────────────────
@dataclass
class LangSpec:
    name: str
    onset: Dict[str, str]                 # consonant grapheme -> IPA, as onset
    coda: Dict[str, str]                  # consonant grapheme -> IPA, as coda
    vowel_overrides: Dict[Tuple[str, ...], Nucleus] = field(default_factory=dict)
    vowels: Dict[str, str] = field(default_factory=lambda: dict(VOWEL))   # single-vowel values
    default_tone: str = ""                # "" = ngang (level tone, no digit)
    # word -> (word without tone letter, tone digit) for tonal orthographies
    tone_split: Optional[Callable[[List[str]], Tuple[List[str], Optional[str]]]] = None
    keep_apostrophe: bool = False         # Bahnar ' = glottal stop; Hmong ' = quote
    glottal_drop_before: Tuple[str, ...] = ()   # 'b, 'đ are implosives: no extra ʔ

    def __post_init__(self):
        g = set(self.onset) | set(self.coda)
        self._graphemes = sorted(g, key=len, reverse=True)

    def consonant_graphemes(self, run: Sequence[str]) -> List[str]:
        """Longest-match a run of consonant letters into graphemes (ng, nh, ch, …)."""
        s, out, i = list(run), [], 0
        while i < len(s):
            for g in self._graphemes:
                n = len(g)
                if "".join(s[i:i + n]) == g:
                    out.append(g); i += n; break
            else:
                out.append(s[i]); i += 1
        return out

    def is_onset_cluster(self, gs: Sequence[str]) -> bool:
        if len(gs) <= 1:
            return True
        if gs[0] in ("h", GLOTTAL):
            return self.is_onset_cluster(gs[1:])
        if len(gs) == 2 and gs[1] in ("l", "r"):
            return True
        return False

    def onset_ipa(self, gs: Sequence[str]) -> str:
        out = []
        for k, g in enumerate(gs):
            if g == GLOTTAL and k + 1 < len(gs) and gs[k + 1] in self.glottal_drop_before:
                continue
            out.append(self.onset.get(g, _FALLBACK.get(g, "")))
        return "".join(out)

    def coda_ipa(self, gs: Sequence[str]) -> str:
        return "".join(self.coda.get(g, self.onset.get(g, _FALLBACK.get(g, ""))) for g in gs)


# Letters a table forgot: closest sea-g2p symbol, so nothing is ever dropped silently.
_FALLBACK = {"b": "b", "c": "k", "d": "d", "đ": "ɗ", "ƀ": "b", "f": "f", "g": "ɡ", "h": "h",
             "j": "z", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "q": "k", "r": "ɹ",
             "s": "s", "t": "t̪", "v": "v", "w": "w", "x": "s", "z": "z", "ñ": "ɲ", "č": "tʃ",
             GLOTTAL: "ʔ"}


VI_TONE_DIGIT = {"`": "2", "'": "ɜ", "?": "4", "~": "5", ".": "6"}   # sea-g2p's digits


@dataclass
class Syllable:
    onset: List[str]
    nucleus: Nucleus
    coda: List[str]
    tone: Optional[str] = None      # a Vietnamese tone mark written on this syllable


def syllabify(keys: List[str], spec: LangSpec) -> List[Syllable]:
    """Orthographic letters -> syllables (maximal onset, single-grapheme codas)."""
    # tokenise into alternating consonant runs / vowel runs. 'y' before a vowel is a consonant.
    units: List[Tuple[str, List[str]]] = []
    for i, k in enumerate(keys):
        v = is_vowel(k)
        if k == "y" and i + 1 < len(keys) and is_vowel(keys[i + 1]) and (i == 0 or not is_vowel(keys[i - 1])):
            v = False
        kind = "V" if v else "C"
        if units and units[-1][0] == kind:
            units[-1][1].append(k)
        else:
            units.append((kind, [k]))

    sylls: List[Syllable] = []
    pending_onset: List[str] = []
    for idx, (kind, run) in enumerate(units):
        if kind == "C":
            gs = spec.consonant_graphemes([strip_tone(k) for k in run])
            if not sylls:                                    # word-initial
                pending_onset = gs
            elif idx == len(units) - 1:                      # word-final
                sylls[-1].coda = gs
            elif spec.is_onset_cluster(gs):                  # V.CCV
                pending_onset = gs
            else:                                            # VC.CV
                sylls[-1].coda = gs[:1]
                pending_onset = gs[1:]
        else:
            after_q = bool(pending_onset) and pending_onset[-1] == "q"
            pieces = split_vowel_run([strip_tone(k) for k in run], after_q, spec.vowel_overrides,
                                     spec.vowels)
            marks = [c for k in run for c in k[1:] if c in VI_TONE_DIGIT]
            for j, (nuc, _) in enumerate(pieces):
                tone = VI_TONE_DIGIT[marks[0]] if marks and j == 0 else None
                sylls.append(Syllable(pending_onset if j == 0 else [], nuc, [], tone))
            pending_onset = []
    if pending_onset and not sylls:                          # no vowel at all
        return []
    return sylls


def render(syl: Syllable, spec: LangSpec, tone: str, stress: str) -> str:
    n = syl.nucleus
    if syl.tone is not None:
        tone = syl.tone
    onset = spec.onset_ipa(syl.onset)
    coda = spec.coda_ipa(syl.coda)
    if n.tone_after_glide:
        core = n.vowel + n.glide + tone
    else:
        core = n.vowel + tone + n.glide
    return onset + n.medial + stress + core + coda


# ── Vietnamese words inside minority text ─────────────────────────────────────
@functools.lru_cache(maxsize=1)
def _vi_g2p():
    from sea_g2p import G2P
    return G2P(lang="vi")


@functools.lru_cache(maxsize=65536)
def vi_word(word: str) -> str:
    """sea-g2p G2P on ONE word/phrase, without the normalizer."""
    return _vi_g2p().phonemize_batch([word.lower()])[0].strip()


# Vietnamese letter names, the way acronyms (HTX, UBND, BHXH) are read on air.
VI_LETTER = {"a": "a", "ă": "á", "â": "ớ", "b": "bê", "c": "xê", "d": "dê", "đ": "đê", "e": "e",
             "ê": "ê", "f": "ép", "g": "giê", "h": "hát", "i": "i", "j": "gi", "k": "ca",
             "l": "lờ", "m": "em", "n": "en", "o": "o", "ô": "ô", "ơ": "ơ", "p": "pê",
             "q": "quy", "r": "rờ", "s": "ét", "t": "tê", "u": "u", "ư": "ư", "v": "vê",
             "w": "vê kép", "x": "ích", "y": "i", "z": "dét"}


def spell_acronym(word: str) -> str:
    names = [VI_LETTER.get(unicodedata.normalize("NFC", c.lower()), "") for c in word]
    return vi_word(" ".join(n for n in names if n))


# ── Text tokenizer ────────────────────────────────────────────────────────────
_WORD = r"(?:[^\W\d_]|[\u0300-\u036f])+"
_TOKEN = re.compile(
    rf"(?P<num>\d+(?:[.,]\d+)*)"
    rf"|(?P<word>[{APOSTROPHES}]?{_WORD}(?:[{APOSTROPHES}]{_WORD})*)"
    rf"|(?P<pct>%)"
    rf"|(?P<dash>\s*[-–—]\s*)"
    rf"|(?P<punct>[.!?…]+|[,;:()\[\]«»\"“”/]+)"
    rf"|(?P<space>\s+)"
    rf"|(?P<other>.)")

_PUNCT_MAP = {".": ".", "!": "!", "?": "?", "…": "."}


def tokenize(text: str):
    """Yield (kind, value) with kind in num | word | pct | dash | punct | space | other."""
    text = unicodedata.normalize("NFC", text)
    for m in _TOKEN.finditer(text):
        yield m.lastgroup, m.group()


def punct_symbol(p: str) -> str:
    """Map a punctuation run to one of , . ? ! (sea-g2p's set). '' = drop."""
    for ch in p:
        if ch in _PUNCT_MAP:
            return _PUNCT_MAP[ch]
    if any(ch in ",;:()[]" for ch in p):
        return ","
    return ""                                                # quotes, slashes: no pause


def parse_number(s: str) -> Tuple[int, Optional[str]]:
    """Vietnamese conventions: '.' groups thousands (1.000.000), ',' is the decimal point.
    Returns (integer part, fractional digits or None)."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        return int(s.replace(".", "")), None
    if re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", s):           # 1,000,000 (English style)
        return int(s.replace(",", "")), None
    m = re.fullmatch(r"(\d+)[.,](\d+)", s)
    if m:
        return int(m.group(1)), m.group(2)
    digits = re.sub(r"[.,]", "", s)
    return int(digits), None


def join_pieces(pieces: List[str]) -> str:
    """Syllables separated by spaces, punctuation glued to the previous syllable."""
    out: List[str] = []
    for p in pieces:
        if not p:
            continue
        if p in PUNCT_SYMBOLS:
            if not out:
                continue
            if out[-1][-1:] in PUNCT_SYMBOLS:                # collapse ", ." -> "."
                if p != ",":
                    out[-1] = out[-1][:-1] + p
                continue
            out[-1] += p
        else:
            out.append(p)
    s = " ".join(out)
    if s and s[-1] not in ".?!":
        s = s.rstrip(",") + "."
    return s


def check_symbols(phonemes: str) -> List[str]:
    """Characters outside the allowed inventory (should always be empty)."""
    return sorted({c for c in phonemes if c not in ALLOWED})
