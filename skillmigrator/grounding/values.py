# -*- coding: utf-8 -*-
"""Stage A: assign the planner's values to the slots of a skill.

A Hungarian solve over ``Phi_k x D`` (the planner's instantiation dict)
scored by ``e(d_xi || T_xi)^T e(eta_j) + lambda_lit * 1[eta_j in T_xi]``.
When the dict supplies no value, a cue grammar extracts spans from the
subtask text instead.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..library.tip import TIP, Slot
from ..retrieval.encoder import Encoder
from ..utils.text import normalize

LAMBDA_LIT = 0.10
"""Stage A: bonus ``lambda_lit`` for a dict key listed in ``T_xi``."""
VALUE_THRESHOLD = 0.30
"""Stage A: minimum dict-match score for a key to fill a slot."""
CUE_THRESHOLD = 0.10
"""Stage A: minimum score for a span extracted by the cue grammar."""


def as_text(value: object) -> str:
    """A planner value as text (lists joined with commas, ``None`` empty)."""
    if isinstance(value, (list, tuple)):
        return ", ".join(as_text(v) for v in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value).strip()


def parse_values(skill: TIP, subtask: str, instantiation: dict | None,
                 encoder: Encoder) -> tuple[dict[str, str], list[str]]:
    """Stage A: map slot keys of ``skill`` to value strings.

    Returns the values and the dict keys left without a slot.  A left-over
    key means the subtask asks for more than the skill can do (e.g. a
    one-box search skill for "search X in city Y"), so the caller treats
    the skill as not covering the subtask.
    """
    slots = skill.slots
    items = [(str(k), as_text(v)) for k, v in (instantiation or {}).items()]
    items = [(k, v) for k, v in items if k.strip() and v]
    if not items:
        # Every template needs at least one value.  When the planner's dict
        # supplies none, extract candidate spans from the subtask text.
        return _values_from_text(slots, subtask, encoder), []
    sim = encoder.encode([s.text() for s in slots]) @ encoder.encode(
        [k for k, _ in items]).T
    literal = np.array([[float(_words(k) in {_words(t) for t in s.synonyms})
                         for k, _ in items] for s in slots])
    score = sim + LAMBDA_LIT * literal
    values, used = {}, set()
    for i, j in zip(*linear_sum_assignment(-score)):
        if score[i, j] >= VALUE_THRESHOLD:
            values[slots[i].key] = items[j][1]
            used.add(j)
    return values, [k for j, (k, _) in enumerate(items) if j not in used]


def _words(key: str) -> str:
    """A key or synonym as plain words, so ``zip_code`` matches ``zip code``."""
    return normalize(key.replace("_", " "))


@dataclass(frozen=True)
class _Span:
    value: str
    context: str
    prior: float


def _values_from_text(slots: list[Slot], text: str,
                      encoder: Encoder) -> dict[str, str]:
    """Cue-grammar extraction: candidate spans, scored on their context with
    the span replaced by a placeholder, then a Hungarian assignment."""
    spans = _candidate_spans(text)
    if not spans or not slots:
        return {}
    score = encoder.encode([s.text() for s in slots]) @ encoder.encode(
        [s.context for s in spans]).T
    score = score + np.array([s.prior for s in spans])[None, :]
    return {slots[i].key: spans[j].value
            for i, j in zip(*linear_sum_assignment(-score))
            if score[i, j] >= CUE_THRESHOLD}


_I = re.IGNORECASE
_END = (r"(?=\s+(?:with|in|on|at|for|to|from|near|by|under|then|that|which)\b"
        r"|[,;.\"“”]|$)")  # a cue's span ends before a clause word or a quote
_CUES: list[tuple[str, float, int]] = [
    (r"\"([^\"]{1,160})\"|“([^”]{1,160})”"
     r"|(?<!\w)'([^']{1,160})'(?!\w)", 0.25, 0),  # quoted (not possessives)
    (r"https?://[^\s,;]+", 0.25, _I),                          # URLs
    (r"\b(?:titled|named|called)\s+([^,;.\"“”]{2,100}?)" + _END,
     0.20, _I),                                                # titled X
    (r"\b(?:search|find|look\s+up)\s+(?:for\s+)?(?!for\b)"
     r"([^,;.\"“”]{2,120}?)" + _END, 0.15, _I),               # search for X
    (r"\bfrom\s+([^,;.]{2,80}?)\s+to\s+([^,;.\"“”]{2,80}?)" + _END,
     0.15, _I),                                                # from X to Y
    (r"\b(?:\d{4}-\d{2}-\d{2}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|"
     r"nov|dec)[a-z]*\.?\s+\d{1,2}(?:,?\s*\d{4})?)\b", 0.15, _I),  # dates
    (r"\b[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)+\b", 0.05, 0),     # proper nouns
]


def _candidate_spans(text: str) -> list[_Span]:
    text = " ".join((text or "").split())
    found: dict[str, tuple[int, int, float]] = {}

    def add(start: int, end: int, prior: float) -> None:
        value = text[start:end].strip(" .,;:")
        key = value.casefold()
        if 1 < len(value) <= 160 and prior > found.get(key, (0, 0, -1))[2]:
            found[key] = (start, end, prior)

    for pattern, prior, flags in _CUES:
        for m in re.finditer(pattern, text, flags):
            groups = [g for g in range(1, (m.lastindex or 0) + 1) if m.group(g)]
            for g in groups or [0]:
                add(m.start(g), m.end(g), prior)
    for m in re.finditer(r"\[[^\]\n]{2,400}\]", text):  # list literals
        try:
            items = ast.literal_eval(m.group(0))
        except (SyntaxError, ValueError):
            continue
        for item in items if isinstance(items, (list, tuple)) else []:
            start = text.find(str(item), m.start(), m.end())
            if start >= 0:
                add(start, start + len(str(item)), 0.20)
    return [_Span(value=text[s:e].strip(" .,;:"),
                  context=f"{text[max(0, s - 48):s]}<value>{text[e:e + 48]}",
                  prior=p)
            for s, e, p in sorted(found.values())]
