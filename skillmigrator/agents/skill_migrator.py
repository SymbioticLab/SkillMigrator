# -*- coding: utf-8 -*-
"""SkillMigrator inference for one subtask (Algorithm 1 of the paper)."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..environment.snapshot import Snapshot
from ..grounding.binder import bind_controls
from ..grounding.executor import Primitive, emit_plan
from ..grounding.values import parse_values
from ..library.tip import SkillLibrary
from ..retrieval.encoder import get_encoder
from ..retrieval.retriever import Retrieval, SkillRetriever


@dataclass
class StepResult:
    """Outcome of :meth:`SkillMigrator.step`."""

    retrieval: Retrieval
    primitives: list[Primitive] = field(default_factory=list)
    """Primitives emitted by the skill plan (executed with zero LLM calls)."""
    escalation: str = ""
    """Why the policy ``pi_theta`` must (also) act; ``""`` when the skill
    completes the subtask."""

    @property
    def used_skill(self) -> bool:
        return bool(self.primitives)


class SkillMigrator:
    """Retrieve a TIP for ``(s_i, o_{i-1})``, bind it and emit its plan.

    Args:
        library (`SkillLibrary`):
            The TIP library ``K``.
        alpha (`float`, defaults to `0.6`):
            Text/layout mixing weight of Eq. 3.
        beta (`float`, defaults to `0.20`):
            Gate threshold that opens skill mode.
        top_k (`int`, defaults to `1`):
            Skills above the gate tried in score order.
    """

    def __init__(self, library: SkillLibrary, alpha: float = 0.6,
                 beta: float = 0.20, top_k: int = 1) -> None:
        self.encoder = get_encoder()
        self.retriever = SkillRetriever(library, self.encoder, alpha, beta)
        self.top_k = top_k

    def step(self, subtask: str, snapshot: Snapshot,
             instantiation: dict | None = None) -> StepResult:
        """Run Algorithm 1 for one subtask.

        Args:
            subtask (`str`):
                The planner's subtask ``s_i``.
            snapshot (`Snapshot`):
                The observation ``o_{i-1}`` before the subtask.
            instantiation (`dict | None`, optional):
                The planner's instantiation dict ``D``.

        Returns:
            `StepResult`:
                The retrieval and the primitives; ``escalation`` tells
                whether the policy must take over.
        """
        ranked = self.retriever.rank(subtask, snapshot, self.top_k)
        if not ranked or not ranked[0].gate_open:
            return StepResult(ranked[0] if ranked else Retrieval(None),
                              escalation="below_gate")
        first = None
        for retrieval in ranked:
            if not retrieval.gate_open:
                break
            result = self._bind(retrieval, subtask, snapshot, instantiation)
            if result.used_skill:
                return result
            first = first or result
        return first

    def _bind(self, retrieval: Retrieval, subtask: str, snapshot: Snapshot,
              instantiation: dict | None) -> StepResult:
        """Stages A and B for the retrieved skill, then its plan."""
        skill = retrieval.skill
        values, left_over = parse_values(skill, subtask, instantiation,
                                         self.encoder)
        if not values:
            return StepResult(retrieval, escalation="no_slot_values")
        if left_over:
            return StepResult(retrieval, escalation="uncovered_values")
        bindings = bind_controls(skill, values, snapshot, self.encoder)
        primitives, escalation = emit_plan(skill, values, bindings, snapshot)
        return StepResult(retrieval, primitives, escalation)
