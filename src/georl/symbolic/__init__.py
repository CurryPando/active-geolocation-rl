"""A2: symbolic evidence channel. OCR -> clues (script, phone, domain, names, ...) -> p(text | cell)."""

from .clues import (
    KINDS,
    Clue,
    Gazetteer,
    cell_country_index,
    clue_loglik,
    extract_clues,
    fold,
    script_counts,
    tokens,
)

__all__ = [
    "KINDS",
    "Clue",
    "Gazetteer",
    "cell_country_index",
    "clue_loglik",
    "extract_clues",
    "fold",
    "script_counts",
    "tokens",
]
