"""A2 clue extraction: text -> country sets, and the fused per-cell log-likelihood."""

import numpy as np

from georl.symbolic import Gazetteer, cell_country_index, clue_loglik, extract_clues, fold


def kinds(text, gaz=None):
    return {(c.kind, c.value): c.countries for c in extract_clues(text, gaz)}


def test_fold_matches_osv5m_spelling():
    assert fold("Wiśniowa") == "wisniowa"
    assert fold("Straße") == "strasse"
    assert fold("Łódź") == "lodz"
    assert fold("Đà Nẵng") == "da nang"


def test_scripts():
    assert kinds("ร้านอาหาร")[("script", "THAI")] == {"TH"}
    assert kinds("서울")[("script", "HANGUL")] == {"KR", "KP"}
    jp = kinds("東京タワー")
    assert ("script", "KANA") in jp and ("script", "HAN") not in jp  # kana makes Han Japanese
    assert ("script", "HAN") in kinds("北京市")
    assert ("script", "CYRILLIC") in kinds("Аптека")


def test_homoglyph_cyrillic_is_not_evidence():
    assert ("script", "CYRILLIC") not in kinds("ТАХІ")  # Latin "TAXI" read by the Cyrillic model
    assert ("script", "CYRILLIC") in kinds("Улица")


def test_single_char_script_is_ignored():
    assert not [c for c in extract_clues("A ก") if c.kind == "script"]


def test_letters_words_country_names():
    k = kinds("ul. Łąkowa")
    assert k[("letters", "polish")] == {"PL"}
    assert ("word", "west_slavic") not in k  # "ul" alone is not a sign word; "ulica" is
    assert kinds("ULICA Mickiewicza")[("word", "west_slavic")] == {"PL", "CZ", "SK"}
    assert "BR" in kinds("Rua das Flores")[("word", "portuguese")]
    assert kinds("REPUBLIKA POLSKA")[("country", "polska")] == {"PL"}
    assert kinds("Hauptstraße")[("letters", "eszett")] == {"DE", "AT", "LI", "LU"}


def test_weak_words_need_company():
    assert ("word", "vietnamese") not in kinds("NHA")
    assert ("word", "vietnamese") in kinds("NHA THUOC")  # "thuoc" is not weak
    assert ("word", "vietnamese") in kinds("cua hang")  # two weak words together


def test_phone_and_tld():
    k = kinds("Tel +351 239 123 456")
    assert k[("phone", "+351")] == {"PT"}
    assert kinds("+7 495 123-45-67")[("phone", "+7")] == {"RU", "KZ"}
    assert ("phone", "+35") not in kinds("+351 239 123 456")
    assert kinds("www.loja.com.br")[("tld", ".br")] == {"BR"}
    assert kinds("www.example.co.uk")[("tld", ".uk")] == {"GB"}
    assert ("tld", ".tv") not in kinds("www.stream.tv")  # vanity ccTLD
    assert not [c for c in extract_clues("St.Pe") if c.kind == "tld"]


def test_gazetteer_matching_and_filters():
    gaz = Gazetteer({"Coimbra": ["PT"], "Santa Maria": ["BR", "PT", "CV"], "Rua": ["BR"], "Lima": ["PE"],
                     "Springfield": ["US"], "Avenida": ["XX"]},
                    min_len=5, stop=["springfield"])
    assert gaz.match(["centro", "coimbra"])[0].countries == {"PT"}
    assert gaz.match(["santa", "maria"])[0].value == "santa maria"
    assert "lima" not in gaz.names  # shorter than min_len
    assert "springfield" not in gaz.names  # stop-listed
    assert "avenida" not in gaz.names  # sign words never count as places
    k = kinds("COIMBRA 12 km", gaz)
    assert k[("place", "coimbra")] == {"PT"}


def test_clue_loglik_and_dedupe():
    keys = ["PT", "PT|Lisboa", "BR|Sao Paulo", "ES|Madrid"]
    cc, countries = cell_country_index(keys)
    clues = extract_clues("www.hotel.pt") + extract_clues("visit www.hotel.pt")  # same clue twice
    ll = clue_loglik(clues, cc, countries, eps=0.1)
    assert np.allclose(ll, [0, 0, np.log(0.1), np.log(0.1)])  # counted once, not twice
    # a clue whose countries have no cell is skipped, not applied as "everything is unlikely"
    ll_gr = clue_loglik(extract_clues("Αθήνα"), cc, countries, eps=0.1)
    assert np.allclose(ll_gr, 0)


def test_fragile_letters_and_vietnamese_override():
    assert ("letters", "macron") not in kinds("TÓC NŪ")  # one macron letter: likely a misread
    assert ("letters", "latvian") in kinds("Ķeņa")  # two Latvian letters
    k = kinds("BỊ VĘ ļ ļ")
    assert ("letters", "vietnamese") in k and ("letters", "latvian") not in k
