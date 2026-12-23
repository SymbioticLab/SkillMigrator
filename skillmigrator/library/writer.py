# -*- coding: utf-8 -*-
"""The skill writer: an LLM writes the semantic part of every induced TIP.

Clustering fixes the executable part of a TIP: the operation template, the
slot keys and operations, and the layout tree.  For every retained cluster
one LLM call reads the cluster evidence (the labels behind each slot across
websites and member chunks from different websites) and writes

* the intent ``iota_k``,
* a one-line descriptor ``d_xi`` for every slot,
* the synonym set ``T_xi`` of every slot: names that the field goes by
  across websites (for a click slot, words for the kind of element
  clicked), grounded in the observed labels and extended to close variants
  (``body`` -> ``description``, ``reply``), without site names, user values
  or filler words.

Writing happens once per library (prompt
``build_in_prompt/skill_writer.md``).
"""
from __future__ import annotations

import json
import re
from typing import Awaitable, Callable

from ..utils.prompts import render
from ..utils.text import normalize
from .tip import TIP, SkillLibrary

MAX_SYNONYMS = 16


def writer_prompt(evidence: dict) -> str:
    """The skill-writer prompt for one cluster."""
    return render("skill_writer",
                  evidence=json.dumps(evidence, indent=1, ensure_ascii=False))


def _json_object(text: str) -> dict:
    """The first JSON object in ``text`` (code fences and prose ignored)."""
    decoder, start = json.JSONDecoder(), (text or "").find("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text, start)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    return {}


def _synonyms(key: str, items: object) -> list[str]:
    """Clean synonym phrases: lower-case words, the slot key first."""
    out = [re.sub(r"_\d+$", "", key)]  # value_2 -> value
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, str):
            continue
        phrase = " ".join(item.casefold().replace("_", " ").split())
        if phrase and len(phrase) <= 40 and normalize(phrase):
            out.append(phrase)
    seen, unique = set(), []
    for phrase in out:
        if normalize(phrase.replace("_", " ")) not in seen:
            seen.add(normalize(phrase.replace("_", " ")))
            unique.append(phrase)
    return unique[:MAX_SYNONYMS]


def apply_written(tip: TIP, response: str) -> bool:
    """Apply the writer's reply to ``tip``.  The executable fields are never
    changed.  Returns ``False`` (``tip`` untouched) unless the reply is a
    JSON object with an intent and one entry per slot, keys in order, each
    with a descriptor and a list of synonyms."""
    data = _json_object(response)
    slots = data.get("slots")
    if not isinstance(data.get("intent"), str) or not data["intent"].strip() \
            or not isinstance(slots, list) or len(slots) != len(tip.slots) \
            or any(not isinstance(s, dict) or s.get("key") != t.key
                   or not str(s.get("descriptor") or "").strip()
                   or not isinstance(s.get("synonyms"), list)
                   or not any(isinstance(x, str) and x.strip()
                              for x in s["synonyms"])
                   for s, t in zip(slots, tip.slots)):
        return False
    tip.intent = " ".join(data["intent"].split())[:240]
    for slot, item in zip(tip.slots, slots):
        slot.descriptor = " ".join(str(item["descriptor"]).split())[:240]
        slot.synonyms = _synonyms(slot.key, item.get("synonyms"))
    return True


async def write_skills(library: SkillLibrary,
                       complete: Callable[[str], Awaitable[str]]) -> int:
    """Write every TIP of ``library`` from its cluster evidence; returns how
    many were written.

    Args:
        library (`SkillLibrary`):
            Library from :func:`skillmigrator.library.induction.induce`,
            written in place.
        complete (`Callable[[str], Awaitable[str]]`):
            Maps a prompt to the model's text reply, e.g.
            :func:`skillmigrator.utils.model.complete` bound to a model.
    """
    written = 0
    for tip in library:
        prompt = writer_prompt(library.evidence[tip.skill_id])
        for _ in range(2):
            if apply_written(tip, await complete(prompt)):
                written += 1
                break
    return written
