# -*- coding: utf-8 -*-
"""Mind2Web data access.

``scripts/prepare_mind2web.py`` converts the Hugging Face release into one
``jsonl.gz`` file per split.  Each line is a task::

    {"annotation_id", "website", "confirmed_task",
     "steps": [{"op", "value", "gold_ref", "action_repr", "html"}, ...]}

where ``html`` is the cleaned HTML observed *before* the step and
``gold_ref`` is ``e<backend_node_id>`` of the target element.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Iterator

from ..environment.snapshot import Snapshot
from ..library.induction import Action, Trajectory

_REPR = re.compile(r"^\s*\[(?P<tag>[^\]]*)\]\s*(?P<name>.*?)\s*->\s*"
                   r"(?P<op>[A-Z_]+)(?::\s*(?P<value>.*))?\s*$")


def split_path(data_dir: str | Path, split: str) -> Path:
    """File of a split (``train``, ``test_task``, ``test_website`` or
    ``test_domain``)."""
    return Path(data_dir) / f"{split}.jsonl.gz"


def iter_split(path: str | Path) -> Iterator[dict]:
    """Tasks of a split file."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def to_trajectory(task: dict) -> Trajectory:
    """Ground every gold action on its snapshot.

    The role, name and ref of an action are those of the interactive node
    that the gold element belongs to (Mind2Web often records a ``<span>``
    inside the actual button), falling back to the annotation itself.
    """
    actions, snapshots = [], []
    for step in task["steps"]:
        snapshot = Snapshot.parse(step["html"])
        m = _REPR.match(step.get("action_repr", ""))
        role = (m.group("tag").strip().lower() if m else "") or "generic"
        name = m.group("name").strip() if m else ""
        ref = step.get("gold_ref", "")
        node = snapshot.anchor(ref) if ref else None
        if node is not None:
            role, name, ref = node.role, node.name or name, node.ref
        actions.append(Action(op=step["op"], role=role, name=name,
                              value=step.get("value", ""), ref=ref))
        snapshots.append(snapshot)
    return Trajectory(task=task["confirmed_task"], actions=actions,
                      snapshots=snapshots, website=task.get("website", ""))
