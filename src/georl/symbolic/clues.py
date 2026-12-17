"""Text -> clues -> country sets (the A2 symbolic channel, VLM-free).

`extract_clues(text, gazetteer)` turns one OCR read into a list of `Clue`s. Each clue names
the set of countries where that evidence is ordinary. Clue kinds, roughly strongest first:

- ``script``: a non-Latin writing system (Thai, Hangul, Kana, Cyrillic, ...).
- ``phone``: an international calling code written as ``+CC``.
- ``tld``: a country-code domain (``www.example.pt``, ``.com.br``).
- ``country``: a country's own name (``POLSKA``, ``BRASIL``).
- ``place``: a gazetteer place name (OSV-5M train city / region names).
- ``letters``: orthography-specific Latin letters (ł, ő, ř, ș, ñ, ø, ...).
- ``word``: a common street-sign word (rua, calle, strasse, utca, jalan, ...).

`clue_loglik(clues, cell_countries, eps)` turns a set of clues into a per-cell log-likelihood
the belief can add: 0 for cells inside a clue's country set, log(eps) outside.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np

from .tables import (
    CALLING_CODES,
    COUNTRY_NAMES,
    CYRILLIC_HOMOGLYPHS,
    LANGUAGE_COUNTRIES,
    LETTER_GROUPS,
    SCRIPT_COUNTRIES,
    SIGN_WORDS,
    TLD_EXCEPTIONS,
    VANITY_TLDS,
    WEAK_SIGN_WORDS,
)

# Letter groups the Latin recogniser hallucinates from other diacritics (calibration audit:
# Vietnamese "ỮỊÚ" read as macron / Latvian / eth); they need two such letters in one read.
FRAGILE_LETTER_GROUPS = frozenset({"latvian", "macron", "eth", "thorn", "lithuanian", "maltese", "welsh"})

KINDS = ("script", "phone", "tld", "country", "place", "letters", "word")


@dataclass(frozen=True)
class Clue:
    kind: str
    value: str
    countries: frozenset[str]

    @property
    def key(self) -> tuple[str, str]:
        """Identity for de-duplication: the same sign read twice is one piece of evidence."""
        return (self.kind, self.value)


# ------------------------------------------------------------------ normalisation
_FOLD_EXTRA = str.maketrans({"ß": "ss", "ł": "l", "Ł": "l", "đ": "d", "Đ": "d", "ø": "o", "Ø": "o",
                             "æ": "ae", "Æ": "ae", "ð": "d", "þ": "th", "ı": "i", "ħ": "h", "ə": "e"})


def fold(text: str) -> str:
    """Lower-case ASCII-ish folding (accents stripped), matching OSV-5M's place-name spelling."""
    t = text.translate(_FOLD_EXTRA)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return t.lower()


_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(fold(text).replace("-", " "))


def script_of(ch: str) -> str | None:
    """Writing system of one letter, or None for digits / punctuation / unknown."""
    if not ch.isalpha():
        return None
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    if "CJK" in name or "IDEOGRAPH" in name:
        return "HAN"
    if "HIRAGANA" in name or "KATAKANA" in name:
        return "KANA"
    if "HANGUL" in name:
        return "HANGUL"
    for s in SCRIPT_COUNTRIES:
        if name.startswith(s) or f" {s} " in f" {name} ":
            return s
    if "LATIN" in name:
        return "LATIN"
    return None


def script_counts(text: str) -> Counter:
    return Counter(s for s in map(script_of, text) if s)


def cyrillic_is_homoglyph(text: str) -> bool:
    """True if every Cyrillic letter in `text` also looks like a Latin letter."""
    cyr = [ch for ch in text if script_of(ch) == "CYRILLIC"]
    return bool(cyr) and all(ch in CYRILLIC_HOMOGLYPHS for ch in cyr)


# ------------------------------------------------------------------ extraction
_PHONE = re.compile(r"\+\s?(\d{1,3})[\s\-\.\(\)]*\d[\d\s\-\.\(\)]{4,}")
_DOMAIN = re.compile(
    r"(?:(www)\.|https?://)?([a-z0-9][a-z0-9\-]{2,})\.(?:(com|co|org|net|gov|gob|gouv|edu|ac|or|go|ne|nic)\.)?([a-z]{2,3})\b"
)
_ISO2 = frozenset(c for cs in CALLING_CODES.values() for c in cs) | {
    "AU", "NZ", "US", "CA", "XK", "VA", "PS", "EH", "AX", "YT", "RE", "GF", "GP", "MQ", "PM", "BL", "MF",
}


def _phone_clues(text: str) -> list[Clue]:
    out = []
    for m in _PHONE.finditer(text):
        digits = m.group(1)
        for n in (3, 2, 1):  # E.164 codes are prefix-free: the longest known prefix wins
            code = digits[:n]
            if len(digits) >= n and code in CALLING_CODES:
                out.append(Clue("phone", f"+{code}", CALLING_CODES[code]))
                break
    return out


def _tld_clues(folded: str) -> list[Clue]:
    out = []
    for m in _DOMAIN.finditer(folded):
        www, _, sld, tld = m.groups()
        if len(tld) != 2 or (tld in VANITY_TLDS and not sld):
            continue
        cc = TLD_EXCEPTIONS.get(tld, tld.upper())
        if cc not in _ISO2:
            continue
        if not (www or sld or "http" in folded):  # bare "word.xx" is too often OCR noise ("St.Pe")
            continue
        out.append(Clue("tld", f".{tld}", frozenset({cc})))
    return out


def extract_clues(text: str, gazetteer: "Gazetteer | None" = None, min_script_chars: int = 2) -> list[Clue]:
    """All clues in one OCR read, de-duplicated by (kind, value)."""
    clues: list[Clue] = []
    sc = script_counts(text)

    # scripts: Kana beats Han (Japanese uses both); homoglyph-only Cyrillic is ignored
    for s, n in sc.items():
        if s == "LATIN" or n < min_script_chars:
            continue
        if s == "HAN" and sc.get("KANA", 0) >= 1:
            continue
        if s == "CYRILLIC" and cyrillic_is_homoglyph(text):
            continue
        clues.append(Clue("script", s, SCRIPT_COUNTRIES[s]))

    clues += _phone_clues(text)
    folded = fold(text)
    clues += _tld_clues(folded)

    if sc.get("LATIN", 0):
        lower = text.lower()
        hits = {g: sum(lower.count(ch) for ch in chars) for g, (chars, _) in LETTER_GROUPS.items()}
        vietnamese = hits["vietnamese"] > 0
        for group, (chars, countries) in LETTER_GROUPS.items():
            n = hits[group]
            if n == 0 or (group in FRAGILE_LETTER_GROUPS and n < 2):
                continue
            if vietnamese and "VN" not in countries:  # stacked Vietnamese diacritics explain other marks
                continue
            clues.append(Clue("letters", group, countries))

        toks = tokens(text)
        weak = [t for t in toks if t in WEAK_SIGN_WORDS and t in SIGN_WORDS]
        for t in toks:
            if t in SIGN_WORDS and (t not in WEAK_SIGN_WORDS or len(weak) >= 2):
                lang = SIGN_WORDS[t]
                clues.append(Clue("word", lang, LANGUAGE_COUNTRIES[lang]))
        joined = "".join(toks)
        for name, countries in COUNTRY_NAMES.items():
            if name in toks or (" " not in name and len(name) >= 8 and name == joined):
                clues.append(Clue("country", name, countries))
        if gazetteer is not None:
            clues += gazetteer.match(toks)

    seen, uniq = set(), []
    for c in clues:
        if c.key not in seen:
            seen.add(c.key)
            uniq.append(c)
    return uniq


# ------------------------------------------------------------------ belief fusion
def cell_country_index(cell_keys: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    """(per-cell country index, country list) from geocell keys like 'AE|Abu Dhabi'."""
    cc = [k.split("|")[0] for k in cell_keys]
    countries = sorted(set(cc))
    pos = {c: i for i, c in enumerate(countries)}
    return np.array([pos[c] for c in cc], dtype=np.int64), countries


def clue_loglik(clues: Iterable[Clue], cell_country: np.ndarray, countries: list[str], eps: float) -> np.ndarray:
    """Sum over distinct clues of log p(clue | cell): 0 inside the clue's countries, log(eps) outside.

    A clue whose countries all lie outside the geocell set (e.g. Greek script when no cell is
    in GR / CY) carries no usable information and is skipped rather than flattening the belief.
    """
    out = np.zeros(len(cell_country), dtype=np.float64)
    pos = {c: i for i, c in enumerate(countries)}
    seen = set()
    for c in clues:
        if c.key in seen:
            continue
        seen.add(c.key)
        idx = [pos[x] for x in c.countries if x in pos]
        if not idx:
            continue
        inside = np.isin(cell_country, idx)
        out += np.where(inside, 0.0, np.log(eps))
    return out


# ------------------------------------------------------------------ gazetteer
class Gazetteer:
    """Folded place name -> countries, matched against 1-3 token windows of an OCR read."""

    def __init__(self, names: Mapping[str, Iterable[str]], min_len: int = 5, max_countries: int = 5,
                 stop: Iterable[str] = ()):
        stop = {fold(s) for s in stop} | set(SIGN_WORDS) | set(COUNTRY_NAMES)
        self.names: dict[str, frozenset[str]] = {}
        for name, cs in names.items():
            key = " ".join(tokens(name))
            cs = frozenset(cs)
            if len(key.replace(" ", "")) < min_len or key in stop or len(cs) > max_countries or key.isdigit():
                continue
            self.names[key] = self.names.get(key, frozenset()) | cs
        self.max_tokens = max((k.count(" ") + 1 for k in self.names), default=1)

    def __len__(self) -> int:
        return len(self.names)

    def match(self, toks: list[str]) -> list[Clue]:
        out = []
        for n in range(min(3, self.max_tokens), 0, -1):
            for i in range(len(toks) - n + 1):
                key = " ".join(toks[i : i + n])
                cs = self.names.get(key)
                if cs is not None:
                    out.append(Clue("place", key, cs))
        return out
