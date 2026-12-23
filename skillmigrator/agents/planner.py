# -*- coding: utf-8 -*-
"""The first LLM call of a task: plan, and propose the first action.

One call reads the instruction ``q`` and the initial page ``o~_0``.  It
decomposes ``q`` into subtasks ``s_1..s_T``, each exposing an instantiation
dict ``D`` (used by Stage A), and proposes the first primitive action for
``s_1`` (prompt ``build_in_prompt/plan_and_first_action.md``).

The first action is *reserved*.  It runs only if no skill acts on the
page of ``s_1`` and the subtask falls back to the policy ``pi_theta``; it
then is the policy's first step and saves the call that step would have
cost.  If a skill acts first, the page may have changed and the action is
discarded.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from agentscope.formatter import FormatterBase
from agentscope.model import ChatModelBase

from ..grounding.values import as_text
from ..utils.model import complete
from ..utils.prompts import render

FIRST_ACTION_TOOLS = {
    "browser_click": ("target",),
    "browser_type": ("target", "text"),
    "browser_select_option": ("target", "values"),
    "browser_hover": ("target",),
    "browser_press_key": ("key",),
    "browser_navigate": ("url",),
}
"""Tools the first action may use, with their required arguments
(``target`` is the ``ref`` of an element in the page snapshot)."""

_REF = re.compile(r"^(?:f\d+)?e\d+$")
"""A snapshot ref; Playwright MCP reads any other target as a CSS
selector."""


@dataclass
class Subtask:
    """One planned subtask ``s_i`` with its instantiation dict ``D``."""

    subtask: str
    instantiation_dict: dict[str, str] = field(default_factory=dict)


@dataclass
class Plan:
    """The output of the first call."""

    subtasks: list[Subtask]
    first_action: dict | None = None
    """``{"tool": ..., "args": {...}}`` for ``s_1``, or ``None``."""


def _json_values(text: str):
    """JSON objects and arrays found in ``text``, in order (code fences and
    surrounding prose are skipped)."""
    decoder, i = json.JSONDecoder(), 0
    while True:
        starts = [p for p in (text.find("{", i), text.find("[", i)) if p >= 0]
        if not starts:
            return
        start = min(starts)
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            i = start + 1
            continue
        yield value
        i = end


def _subtasks(items: object) -> list[Subtask]:
    plan = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and str(item.get("subtask", "")).strip():
            values = item.get("instantiation_dict")
            values = values if isinstance(values, dict) else {}
            plan.append(Subtask(
                " ".join(str(item["subtask"]).split()),
                {str(k): as_text(v) for k, v in values.items()
                 if as_text(v)}))
    return plan


def _scalar(value: object) -> str | None:
    """A string or number as stripped text; ``None`` for any other value
    (booleans included)."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    return str(value).strip()


def _first_action(action: object) -> dict | None:
    """A well-formed first action with only the arguments its tool takes
    (text values, a list of option texts, a boolean ``submit``), or
    ``None``."""
    if not isinstance(action, dict) or not isinstance(action.get("args"), dict) \
            or action.get("tool") not in FIRST_ACTION_TOOLS:
        return None
    tool, raw = action["tool"], dict(action["args"])
    if "ref" in raw and "target" not in raw:
        raw["target"] = raw.pop("ref")
    args: dict = {}
    for key in FIRST_ACTION_TOOLS[tool]:
        if key == "values":
            items = raw[key] if isinstance(raw.get(key), list) else [raw.get(key)]
            args[key] = [_scalar(v) for v in items]
            if not args[key] or not all(args[key]):
                return None
        else:
            args[key] = _scalar(raw.get(key))
            if not args[key]:
                return None
    if "target" in args:  # also accept "ref=e12" and "[ref=e12]"
        args["target"] = re.sub(r"^\[?(?:ref=)?|\]$", "", args["target"])
        if not _REF.match(args["target"]):
            return None
        if _scalar(raw.get("element")):
            args["element"] = _scalar(raw["element"])
    if tool == "browser_type" and "submit" in raw:
        args["submit"] = (raw["submit"] is True
                          or str(raw["submit"]).strip().lower() == "true")
    return {"tool": tool, "args": args}


def parse_plan(text: str) -> Plan:
    """Parse the first call's reply: a JSON object with ``subtasks`` and
    ``first_action`` (a bare array of subtasks is accepted too)."""
    for value in _json_values(text or ""):
        if isinstance(value, dict) and _subtasks(value.get("subtasks")):
            return Plan(_subtasks(value["subtasks"]),
                        _first_action(value.get("first_action")))
        if isinstance(value, list) and _subtasks(value):
            return Plan(_subtasks(value))
    return Plan([])


class Planner:
    """Makes the first call of a task.

    Args:
        model (`ChatModelBase`):
            The LLM (one call per task).
        formatter (`FormatterBase`):
            The formatter matching ``model``.
    """

    def __init__(self, model: ChatModelBase, formatter: FormatterBase) -> None:
        self.model, self.formatter = model, formatter

    async def plan(self, instruction: str, observation: str) -> Plan:
        """Plan ``instruction`` on the initial page.

        Args:
            instruction (`str`):
                The user task ``q``.
            observation (`str`):
                The initial page ``o~_0`` as text (a Playwright snapshot).

        Returns:
            `Plan`:
                The subtasks (the whole task as one subtask if the reply
                cannot be parsed) and the reserved first action.
        """
        reply = await complete(self.model, self.formatter, render(
            "plan_and_first_action", instruction=instruction,
            observation=observation))
        plan = parse_plan(reply)
        return plan if plan.subtasks else Plan([Subtask(instruction)])
