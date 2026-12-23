# -*- coding: utf-8 -*-
"""Text helpers shared by induction and grounding."""
from __future__ import annotations

import re

SUBMIT_WORDS = frozenset({
    "create", "submit", "post", "send", "save", "update", "publish",
    "search", "go", "find", "apply", "continue", "done", "ok", "next",
})
"""Global submit-keyword pool used to segment training trajectories and to
pick the submit control at execution time."""


def tokens(text: str) -> list[str]:
    """Lower-cased word tokens."""
    return re.findall(r"\w+", (text or "").casefold())


def normalize(text: str) -> str:
    return " ".join(tokens(text))


_NOT_SUBMIT = frozenset({"back", "cancel", "close", "clear", "reset",
                         "previous", "prev", "skip"})


def is_submit_label(name: str) -> bool:
    """A label that starts with a submit keyword (``Search``, ``Find
    flights``, ``Submit``) and does not go back or cancel."""
    words = tokens(name)
    return bool(words) and words[0] in SUBMIT_WORDS \
        and not _NOT_SUBMIT.intersection(words)


def is_icon_label(name: str) -> bool:
    """An icon-only label: no word at all (empty or an icon-font glyph)."""
    return not tokens(name)
