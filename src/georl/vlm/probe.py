"""Belief text, prompts and answer parsing for the frozen VLM probes (H3, H6).

Nothing here sees the true location. The prompts are frozen once the full Kaggle run starts; tune them
only on the `dev` block (validation locations).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from georl.perception.calibration import log_softmax
from georl.vlm.countries import COUNTRY_NAMES

TOP_K = 5
MAX_NEW = {"h3": 160, "h6": 640}  # new-token caps


@dataclass(frozen=True)
class Hypothesis:
    country: str  # English name
    region: str   # region of the best cell, "" if the cell spans the country
    prob: float   # probability mass of the whole country
    lat: float    # centre of the country's most probable cell
    lon: float


def fuse(view_logp: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """(T, C) per-view cell log-probs -> pooled probabilities, as in LogPoolBelief."""
    x = np.atleast_2d(np.asarray(view_logp, dtype=np.float64))
    return np.exp(log_softmax(alpha / len(x) ** beta * log_softmax(x).sum(0)))


def hypotheses(p: np.ndarray, cells: np.ndarray, cell_keys: Sequence[str], k: int = TOP_K) -> list[Hypothesis]:
    """The k most probable countries, each at its best cell. Countries, because those are the competing answers."""
    codes, inv = np.unique([key.split("|")[0] for key in cell_keys], return_inverse=True)
    mass = np.bincount(inv, weights=p, minlength=len(codes))
    out = []
    for c in np.argsort(-mass, kind="stable")[:k]:
        i = int(np.where(inv == c, p, -1.0).argmax())
        parts = cell_keys[i].split("|")
        out.append(Hypothesis(COUNTRY_NAMES.get(codes[c], codes[c]), parts[1] if len(parts) > 1 else "",
                              float(mass[c]), float(cells[i][0]), float(cells[i][1])))
    return out


def belief_text(hyps: Sequence[Hypothesis]) -> str:
    lines = []
    for i, h in enumerate(hyps, 1):
        where = f"{h.country} ({h.region})" if h.region else h.country
        lines.append(f"{i}. {where}: {100 * h.prob:.0f}%, best point {h.lat:.2f}, {h.lon:.2f}")
    lines.append(f"All other countries: {100 * max(0.0, 1 - sum(h.prob for h in hyps)):.0f}%")
    return "\n".join(lines)


# ------------------------------------------------------------------ prompts
_JSON = ('{"country": "<name>", "lat": <latitude>, "lon": <longitude>}\n'
         "Use decimal degrees, negative for south and west. You must commit to a real country and a point inside it, "
         "even if you are very unsure. \"Unknown\" and 0, 0 are not allowed.")
_SHORT = "\n\nWrite one short sentence naming your main evidence. Then, on the last line, write only this JSON:\n" + _JSON
_FINAL = "Use at most 300 words. Then, on the last line, write only this JSON:\n" + _JSON
_GOAL = "Estimate where on Earth it was taken, as close to the true point as you can."


def h3_prompt(arm: str, hyps: Sequence[Hypothesis] = ()) -> str:
    """`image` (no belief), `belief` and `swap` (same wording; swap gets another place's belief), `text` (no image)."""
    if arm == "image":
        return f"This is a street-level photo. {_GOAL}{_SHORT}"
    if arm in ("belief", "swap"):
        return (f"This is a street-level photo. {_GOAL}\n\nA separate geolocation model looked at the same photo. "
                f"Its estimated probabilities:\n{belief_text(hyps)}\n\nIt can be wrong. Combine it with what you "
                f"see in the photo.{_SHORT}")
    if arm == "text":
        return (f"A street-level photo was taken somewhere on Earth. {_GOAL} You cannot see the photo, but a "
                f"separate geolocation model did. Its estimated probabilities:\n{belief_text(hyps)}\n\n"
                f"It can be wrong.{_SHORT}")
    raise ValueError(arm)


def h6_prompt(arm: str, hyps: Sequence[Hypothesis]) -> str:
    """Four views from one spot plus the first view's belief: `top1`, `list` (length-matched control), `hyp`."""
    head = ("These are four street-level photos from the same spot, facing four directions. Estimate where on Earth "
            "they were taken, as close to the true point as you can.\n\nA separate geolocation model looked at the "
            "first photo only. ")
    listed = f"Its estimated probabilities:\n{belief_text(hyps)}\n\nIt can be wrong.\n\n"
    if arm == "top1":
        h = hyps[0]
        where = f"{h.country} ({h.region})" if h.region else h.country
        body = f"Its best guess: {where}, best point {h.lat:.2f}, {h.lon:.2f}.\n\nIt can be wrong.\n\n"
        return head + body + "Reason step by step about the evidence in all four photos, then decide. " + _FINAL
    if arm == "list":
        return head + listed + "Reason step by step about the evidence in all four photos, then decide. " + _FINAL
    if arm == "hyp":
        return (head + listed + "Treat these countries as competing hypotheses. For each one, name the evidence in "
                "the four photos that supports it and the evidence that contradicts it. Do not favour the first one "
                "because it is listed first. Then choose the hypothesis that best survives, or another country if "
                "none fits. " + _FINAL)
    raise ValueError(arm)


# ------------------------------------------------------------------ parsing
_OBJ = re.compile(r"\{[^{}]*\}")
_NUM = r"(-?\d+(?:\.\d+)?)"
_PAIR = re.compile(rf'"?lat(?:itude)?"?\s*[:=]\s*"?{_NUM}.{{0,40}}?"?lon(?:gitude)?"?\s*[:=]\s*"?{_NUM}', re.S | re.I)


def parse_guess(text: str) -> tuple[float, float] | None:
    """(lat, lon) from the last valid JSON object, else the last lat / lon pair.

    None if there is no legal point, or if the answer is 0, 0: models write that when they decline to guess.
    """
    found = []
    for m in _OBJ.finditer(text):
        try:
            d = json.loads(m.group())
            found.append((float(d["lat"]), float(d["lon"])))
        except (ValueError, KeyError, TypeError):
            continue
    if not found:
        found = [(float(a), float(b)) for a, b in _PAIR.findall(text)]
    found = [g for g in found if abs(g[0]) <= 90 and abs(g[1]) <= 180]
    if not found or max(map(abs, found[-1])) < 0.01:
        return None
    return found[-1]


__all__ = ["Hypothesis", "MAX_NEW", "TOP_K", "belief_text", "fuse", "h3_prompt", "h6_prompt", "hypotheses", "parse_guess"]
