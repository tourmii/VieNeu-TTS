"""Bahnar / Hmong front-ends (vieneu_utils.minority).

Number expectations come from the bana-vi / hmongv-vi parallel corpora
(e.g. "'băl ơbơu không hriêng le pơđăm" = 2005, "Iz puô câuv trâu" = 116).
"""
import pytest

pytest.importorskip("sea_g2p")

from vieneu_utils.minority import ALLOWED, check_symbols, phonemize            # noqa: E402
from vieneu_utils.minority import bahnar, hmong                                 # noqa: E402
from vieneu_utils.minority.common import has_vi_tone, letters, parse_number    # noqa: E402
from vieneu_utils.minority.infer import split_text                             # noqa: E402

BANA = [
    "Đơ̆ng rŏng hop akŏm âu nhôn gô hơnơ̆ng vang jang tơgŭm Anih vei lăng kon pơlei.",
    "Ƀơ̆t truh tơ̆ thôn 4, xăh Tà Nung, pơlei tơm Đà Lạt (dêh char Lâm Đồng).",
    "Găh hơdrech pơtăm đei rơ̆ih hơlen; pơtho pơhrăm khul HTX găh: 1,2% ‘lơ̆ng K’Nớ M’Đrắk.",
]
HMONG = [
    "Zơưv Lò Đức Ngọc, phưv Bí thư huyện Đoanx Mai Sơn, tỉnh Sơn La hêik pâuz.",
    "Txos nhiv no huyện Đức Trọng muôx 10 cxênhz ha liêx têz uô kôngz nuv trơưk têx tsưr ziv yiêz.",
    "Chiê txo grêk tsơưs têx trâus hiêv tiv ntux no, BHXH, 2022-2023, 75%.",
]


def test_bahnar_numbers():
    w = lambda n: " ".join(bahnar.int_words(n))
    assert w(0) == "không"
    assert w(5) == "pơđăm"
    assert w(10) == "minh jĭt"
    assert w(12) == "minh jĭt 'băl"
    assert w(30) == "pêng jĭt"
    assert w(2018) == "'băl rơbâu không hriêng minh jĭt tơhngam"
    assert w(2005) == "'băl rơbâu không hriêng le pơđăm"
    assert w(1250) == "minh rơbâu 'băl hriêng pơđăm jĭt"
    assert w(3_000_000) == "pêng triu"


def test_hmong_numbers():
    w = lambda n: " ".join(x for x, _ in hmong.int_words(n))
    assert w(1) == "iz"
    assert w(10) == "câuv"
    assert w(15) == "câuv tsiz"
    assert w(20) == "nênhl gâuv"
    assert w(21) == "nênhl gâuv iz"
    assert w(38) == "pêz châus ziv"        # tone sandhi after a z-tone unit
    assert w(60) == "trâu châuv"
    assert w(116) == "iz puô câuv trâu"
    assert w(106) == "iz puô lênhx trâu"
    assert w(1000) == "iz cxênhz"


def test_parse_number_vietnamese_conventions():
    assert parse_number("1.000.000") == (1_000_000, None)
    assert parse_number("1,2") == (1, "2")
    assert parse_number("2.5") == (2, "5")
    assert parse_number("2022") == (2022, None)


@pytest.mark.parametrize("lang,texts", [("bana", BANA), ("hmongv", HMONG)])
def test_only_vocabulary_symbols(lang, texts):
    for t in texts:
        p = phonemize(t, lang)
        assert p and not check_symbols(p), (t, p)
        assert set(p) <= ALLOWED


def test_no_digits_or_raw_letters_leak():
    p = phonemize("Năm 2018 đei 1.250 ŭnh hnam, 35% kon pơlei.", "bana")
    assert not any(c in p for c in "037") and "ŭ" not in p and "%" not in p


def test_bahnar_breve_is_short_and_glottal_kept():
    assert phonemize("rŏng", "bana") == "ɹˈɔŋ."
    assert phonemize("rong", "bana") == "ɹˈɔːŋ."
    assert phonemize("‘lơ̆ng", "bana").startswith("ʔl")     # pre-glottalised sonorant
    assert phonemize("'băl", "bana").startswith("b")         # 'b is an implosive: no extra ʔ
    assert phonemize("tơdrong", "bana") == "t̪ˌəː dɹˈɔːŋ."   # presyllable ˌ, main syllable ˈ


def test_bahnar_has_one_fixed_tone():
    p = phonemize(" ".join(BANA[:1]), "bana")
    assert not any(d in p for d in "1245ɜ6")                  # ngang everywhere


def test_hmong_tone_letters():
    tone = lambda w: phonemize(w, "hmongv").rstrip(".")
    assert tone("ntux") == "nt̪ˈu5"      # -x
    assert tone("nhoz") == "ɲˈɔ1"        # -z
    assert tone("ntơưr") == "nt̪ˈəɪɜ"     # -r, tone after the əɪ glide like sea-g2p's ây
    assert tone("hêik") == "hˈaː4j"      # -k, tone before the j off-glide
    assert tone("txos") == "tsˈɔ2"       # -s
    assert tone("cơưv") == "kˈəɪ6"       # -v
    assert tone("no") == "nˈɔ"           # unmarked
    assert tone("kôngz") == "ɡˈo1ŋ"      # tone letter after a nasal coda


def test_vietnamese_words_use_sea_g2p_without_normalizer():
    from vieneu_utils.minority.common import vi_word
    p = phonemize("huyện Đức Trọng", "hmongv").rstrip(".")
    assert p == " ".join(vi_word(w) for w in ["huyện", "Đức", "Trọng"])
    assert has_vi_tone("Trọng") and not has_vi_tone("ñơ̆ng") and not has_vi_tone("cxênhz")


def test_letters_canonical():
    assert letters("ơ̆") == ["o+("]
    assert letters("ñ") == ["ñ"]
    assert letters("Ƀ") == ["ƀ"]


def test_split_text_keeps_chunks_short():
    text = "Kơdră jang tơbôl. " * 40
    chunks = split_text(text, max_chars=120)
    assert chunks and all(len(c) <= 120 for c in chunks)
