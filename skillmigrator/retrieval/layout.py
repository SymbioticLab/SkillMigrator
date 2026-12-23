# -*- coding: utf-8 -*-
"""Layout signal of Eq. 3: one minus the normalised tree edit distance
between the skill skeleton ``tau_k`` and the page skeleton ``tau(o)``."""
from __future__ import annotations

from apted import APTED, Config

class _TreeNode:
    __slots__ = ("role", "name", "children")

    def __init__(self, role: str, name: str) -> None:
        self.role, self.name, self.children = role, name, []


class _RoleNameCost(Config):
    """Unit insert/delete; relabel is free for identical (role, name), 0.4
    for the same role under another name, 1 across roles."""

    def rename(self, a: _TreeNode, b: _TreeNode) -> float:
        if a.role != b.role:
            return 1.0
        return 0.0 if a.name == b.name else 0.4

    def children(self, node: _TreeNode) -> list:
        return node.children


def _to_apted(tree: list[dict]) -> _TreeNode:
    root = _TreeNode("root", "")
    nodes = {n["id"]: _TreeNode(n["role"], n["name"].lower()[:32])
             for n in tree}
    for n in tree:
        parent = nodes.get(n["parent"], root)
        parent.children.append(nodes[n["id"]])
    return root


def layout_similarity(tau_k: list[dict], tau_o: list[dict]) -> float:
    """``L = 1 - TED(tau_k, tau_o) / max(|tau_k|, |tau_o|)`` via APTED."""
    if not tau_k or not tau_o:
        return 0.0
    ted = APTED(_to_apted(tau_k), _to_apted(tau_o),
                _RoleNameCost()).compute_edit_distance()
    return max(0.0, 1.0 - ted / max(len(tau_k), len(tau_o)))
