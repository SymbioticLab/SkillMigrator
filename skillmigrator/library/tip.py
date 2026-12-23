# -*- coding: utf-8 -*-
"""Transferable interaction patterns (TIPs) and the skill library.

A TIP is the tuple ``k = (iota_k, sigma_k, Phi_k, tau_k)`` of Eq. (2): a
natural-language intent, an operation template, a slot schema and the cleaned
accessibility-tree skeleton of the induction-time page.  It stores no
``ref=eN`` identifiers -- those are properties of the live page.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

TEMPLATES = ("search", "fill_and_submit", "fill", "click_by_text")
"""The operation-template inventory ``Sigma`` mined from training action
shapes: a typed query followed by a submit (``search``), fills followed by
a submit (``fill_and_submit``), fills without a submit (``fill``), and a
click on a labelled control (``click_by_text``).  Each template has a
fixed plan, see :func:`skillmigrator.grounding.executor.emit_plan`."""


@dataclass
class Slot:
    """One slot ``xi`` of the schema ``Phi_k``."""

    key: str
    """Slot key, e.g. ``post_title``."""
    descriptor: str
    """One-line descriptor ``d_xi``."""
    synonyms: list[str] = field(default_factory=list)
    """Synonym set ``T_xi``: names of the field across websites, written by
    the skill writer from the labels of co-clustered trajectories."""
    role: str = "textbox"
    """Role of the control the slot was bound to at induction time."""
    op: str = "type"
    """Primitive the plan applies to the slot: ``type``, ``select`` or
    ``click``."""

    def text(self) -> str:
        """``d_xi || T_xi``, the string embedded in Stages A and B."""
        return " ".join([self.descriptor, *self.synonyms]).strip()


@dataclass
class TIP:
    """A transferable interaction pattern (one skill)."""

    skill_id: str
    intent: str
    """``iota_k``: one-sentence intent."""
    template: str
    """``sigma_k``: one of :data:`TEMPLATES`."""
    slots: list[Slot]
    """``Phi_k``: the slot schema."""
    tree: list[dict]
    """``tau_k``: cleaned skeleton of the induction-time snapshot."""
    websites: list[str] = field(default_factory=list)

    @property
    def submit(self) -> bool:
        """Whether the plan of ``sigma_k`` ends with a submit."""
        return self.template in ("search", "fill_and_submit")

    def descriptor(self) -> str:
        """``delta_k = iota_k || U_xi (d_xi || T_xi)`` for the text signal."""
        return " ".join([self.intent, *(s.text() for s in self.slots)])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TIP":
        data = dict(data)
        data["slots"] = [Slot(**s) for s in data.get("slots", [])]
        return cls(**data)


class SkillLibrary:
    """An ordered collection of TIPs persisted as one JSON file.

    ``evidence`` maps a skill id to what the skill writer reads about its
    cluster (see :func:`skillmigrator.library.induction.cluster_evidence`);
    it is filled by induction and not saved.
    """

    def __init__(self, skills: list[TIP] | None = None) -> None:
        self.skills: list[TIP] = list(skills or [])
        self.evidence: dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self.skills)

    def __iter__(self):
        return iter(self.skills)

    def add(self, skill: TIP) -> None:
        self.skills.append(skill)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(
            {"skills": [s.to_dict() for s in self.skills]},
            indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SkillLibrary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([TIP.from_dict(s) for s in data["skills"]])
