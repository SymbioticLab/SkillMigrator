# -*- coding: utf-8 -*-
"""Stage B: bind the slots of a skill to controls of the live page.

A Hungarian solve over ``Phi_k x V(o)`` scored by
``e(d_xi || T_xi)^T e(role || name)`` among role-compatible controls,
accepted above a similarity threshold.  For click-by-text the slot value is
the control's label and is matched against accessible names.
"""
from __future__ import annotations

from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..environment.snapshot import CLICKABLE_ROLES, FILLABLE_ROLES, Node, Snapshot
from ..library.tip import TIP, Slot
from ..retrieval.encoder import Encoder
from ..utils.text import normalize

CONTROL_THRESHOLD = 0.40
"""Stage B: minimum similarity between a slot and a live control."""
LAMBDA_OPT = 0.10
"""Stage B: bonus for a dropdown whose listed options contain the value of a
select slot (the counterpart of ``lambda_lit`` in Stage A)."""
OPTION_MATCH = 0.80
"""Stage B: minimum character-sequence similarity between a value and the
option or control label it is taken to name (after exact matches)."""
LABEL_THRESHOLD = 0.70
"""Stage B for click-by-text: minimum similarity between the target label and
a control's accessible name."""


def options_of(snapshot: Snapshot, node: Node) -> list[str]:
    """Labels of the options listed under a (native) select."""
    return [n.name for n in snapshot.subtree(node.ref)[1:]
            if n.role == "option" and n.name]


def _closest(value: str, labels: list[str], contained: bool) -> int | None:
    """Index of the label ``value`` names: an exact match, else (with
    ``contained``) a label containing every word of the value or vice
    versa, else the label with the highest character-sequence similarity
    if it reaches :data:`OPTION_MATCH`."""
    value = normalize(value)
    norm = [normalize(label) for label in labels]
    if not value or not any(norm):
        return None
    exact = [i for i, n in enumerate(norm) if n == value]
    if exact:
        return exact[0]

    def ratio(i: int) -> float:
        return SequenceMatcher(None, value, norm[i]).ratio()

    words = set(value.split())
    if contained:
        hits = [i for i, n in enumerate(norm) if n and (
            words <= set(n.split()) or set(n.split()) <= words)]
        if hits:
            return max(hits, key=ratio)
    best = max((i for i, n in enumerate(norm) if n), key=ratio)
    return best if ratio(best) >= OPTION_MATCH else None


def match_option(value: str, options: list[str]) -> str | None:
    """The listed option a select value names (planner values paraphrase
    option labels, e.g. "price from low to high" for "Price: low to high")."""
    i = _closest(value, options, contained=True)
    return None if i is None else options[i]


def _compatible(slot: Slot, value: str, node: Node,
                snapshot: Snapshot) -> bool:
    """Role compatibility of Stage B.  A select slot needs a dropdown that
    offers the value (when its options are visible in the snapshot); a typed
    slot never targets a dropdown with a fixed option list."""
    options = options_of(snapshot, node) if node.role == "combobox" else []
    if slot.op == "select":
        return node.role == "combobox" and (
            not options or match_option(value, options) is not None)
    return node.role in FILLABLE_ROLES and not options


def bind_controls(skill: TIP, values: dict[str, str], snapshot: Snapshot,
                  encoder: Encoder) -> dict[str, Node]:
    """Stage B: bind every slot that has a value to a live control.

    Returns ``{slot_key: node}``; slots missing from the result are unbound.
    """
    slots = [s for s in skill.slots if s.key in values]
    if skill.template == "click_by_text":
        return _bind_label(slots, values, snapshot, encoder)
    controls = [n for n in snapshot.interactive if n.role in FILLABLE_ROLES]
    if not slots or not controls:
        return {}
    sim = encoder.encode([s.text() for s in slots]) @ encoder.encode(
        [f"{n.role} {n.name}".strip() for n in controls]).T
    for i, slot in enumerate(slots):
        for j, node in enumerate(controls):
            if not _compatible(slot, values[slot.key], node, snapshot):
                sim[i, j] = -1.0
            elif slot.op == "select" and options_of(snapshot, node):
                sim[i, j] += LAMBDA_OPT  # the page lists the value
    return {slots[i].key: controls[j]
            for i, j in zip(*linear_sum_assignment(-sim))
            if sim[i, j] >= CONTROL_THRESHOLD}


def _bind_label(slots: list[Slot], values: dict[str, str], snapshot: Snapshot,
                encoder: Encoder) -> dict[str, Node]:
    """Click-by-text: the slot value *is* the control's label, so the label
    is matched against accessible names (exact match first; a glyph label
    such as "›" only exactly).  The options of native selects compete too;
    choosing one becomes a select (see :func:`emit_plan`)."""
    controls = [n for n in snapshot.interactive
                if n.role in CLICKABLE_ROLES and n.name] + [
        n for n in snapshot.nodes if n.role == "option" and n.name
        and (select := snapshot.select_of(n)) is not None
        and select.addressable]
    if not slots or not controls:
        return {}
    slot = slots[0]
    raw = values[slot.key].strip()
    target = normalize(raw)
    if target:
        exact = [n for n in controls if normalize(n.name) == target]
    else:  # a glyph label such as "›" matches only itself
        exact = [n for n in controls if n.name.strip() == raw]
    if exact:
        return {slot.key: next((n for n in exact if n.role == slot.role),
                               exact[0])}
    if not target:  # the encoder embeds most glyphs as one unknown token
        return {}
    i = _closest(values[slot.key], [n.name for n in controls],
                 contained=False)
    if i is not None:
        return {slot.key: controls[i]}
    sim = encoder.encode([n.name for n in controls]) @ encoder.encode(
        [values[slot.key]])[0]
    best = int(np.argmax(sim))
    return {slot.key: controls[best]} if sim[best] >= LABEL_THRESHOLD else {}
