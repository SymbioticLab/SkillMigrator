# -*- coding: utf-8 -*-
"""Layout-conditioned skill retrieval (Eq. 3 of the paper).

    score(k, s, o) = alpha * e(s || rho(o))^T e(delta_k)
                     + (1 - alpha) * (1 - TED(tau_k, tau(o)) / max(|tau_k|, |tau(o)|))

The top-1 skill opens *skill mode* only if its score reaches the gate
``beta``; otherwise the agent stays in react mode.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..environment.snapshot import Snapshot
from ..library.tip import TIP, SkillLibrary
from .encoder import Encoder
from .layout import layout_similarity


@dataclass
class Retrieval:
    """Result of scoring the library for one ``(subtask, snapshot)`` pair."""

    skill: TIP | None
    gate_open: bool = False


class SkillRetriever:
    """Scores every TIP with Eq. 3 and applies the gate ``beta``."""

    def __init__(self, library: SkillLibrary, encoder: Encoder, alpha: float,
                 beta: float) -> None:
        self.library = library
        self.encoder = encoder
        self.alpha, self.beta = alpha, beta
        self._embeddings = np.zeros((0, 1), dtype=np.float32)

    def _skill_embeddings(self) -> np.ndarray:
        # Embed the skill descriptors on first use.
        if len(self._embeddings) != len(self.library):
            self._embeddings = self.encoder.encode(
                [k.descriptor() for k in self.library])
        return self._embeddings

    def rank(self, subtask: str, snapshot: Snapshot,
             k: int) -> list[Retrieval]:
        """The ``k`` best skills under Eq. 3, best first, each flagged with
        whether it passes the gate."""
        skills = self.library.skills
        if not skills:
            return []
        query = self.encoder.encode([f"{subtask} | {snapshot.summary}"])[0]
        text = self._skill_embeddings() @ query
        layout = np.array([layout_similarity(s.tree, snapshot.skeleton)
                           for s in skills])
        score = self.alpha * text + (1 - self.alpha) * layout
        return [Retrieval(skills[i], bool(score[i] >= self.beta))
                for i in np.argsort(-score, kind="stable")[:k]]
