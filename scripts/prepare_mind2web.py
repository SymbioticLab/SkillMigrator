# -*- coding: utf-8 -*-
"""Download Mind2Web and write its training and test splits.

The files (``data/mind2web/<split>.jsonl.gz``) are read by
``skillmigrator.benchmarks.mind2web``.

Training tasks come from ``osunlp/Mind2Web`` (``data/train/*.json``); the
three test splits from the public release in ``osunlp/Multimodal-Mind2Web``
(parquet, one row per action; screenshots are not read).  Each output line
is one task with its steps; tasks are sorted by ``annotation_id``.  Mind2Web
records an Enter press as ``CLICK`` (``original_op`` ``ENTER``); we keep it
as ``ENTER``.

Example::

    python scripts/prepare_mind2web.py --out data/mind2web
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from huggingface_hub import snapshot_download

SPLITS = ("train", "test_task", "test_website", "test_domain")
_TEST_COLUMNS = ["annotation_id", "website", "confirmed_task",
                 "action_reprs", "target_action_index", "operation",
                 "pos_candidates", "cleaned_html"]


def _gold_ref(candidates: list | None) -> str:
    """``e<backend_node_id>`` of the annotated target element."""
    items = [json.loads(c) if isinstance(c, str) else c
             for c in candidates or []]
    best = next((c for c in items if c.get("is_original_target")),
                items[0] if items else None)
    return f"e{best['backend_node_id']}" if best else ""


def _task(meta: dict, actions: list[dict]) -> dict:
    reprs = list(meta.get("action_reprs") or [])
    steps = []
    for i, action in enumerate(actions):
        op = action["operation"]
        op = json.loads(op) if isinstance(op, str) else op
        name = "ENTER" if op.get("original_op") == "ENTER" else op["op"]
        steps.append({"op": name, "value": op.get("value", ""),
                      "gold_ref": _gold_ref(action.get("pos_candidates")),
                      "action_repr": reprs[i] if i < len(reprs) else "",
                      "html": action["cleaned_html"]})
    return {key: meta[key] for key in ("annotation_id", "website",
                                       "confirmed_task")} | {"steps": steps}


def train_tasks() -> Iterator[dict]:
    root = Path(snapshot_download("osunlp/Mind2Web", repo_type="dataset",
                                  allow_patterns=["data/train/*.json"]))
    for path in sorted((root / "data" / "train").glob("*.json")):
        for task in json.loads(path.read_text(encoding="utf-8")):
            yield _task(task, task["actions"])


def test_tasks(split: str) -> Iterator[dict]:
    import pyarrow.parquet as pq

    root = Path(snapshot_download("osunlp/Multimodal-Mind2Web",
                                  repo_type="dataset",
                                  allow_patterns=[f"data/{split}-*.parquet"]))
    rows: dict[str, list[dict]] = defaultdict(list)
    for path in sorted((root / "data").glob(f"{split}-*.parquet")):
        for row in pq.read_table(path, columns=_TEST_COLUMNS).to_pylist():
            rows[row["annotation_id"]].append(row)
    for actions in rows.values():
        actions.sort(key=lambda r: int(r["target_action_index"]))
        yield _task(actions[0], actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/mind2web")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        tasks = train_tasks() if split == "train" else test_tasks(split)
        tasks = sorted(tasks, key=lambda t: t["annotation_id"])
        with gzip.open(out / f"{split}.jsonl.gz", "wt", encoding="utf-8") as fh:
            for task in tasks:
                fh.write(json.dumps(task, ensure_ascii=False) + "\n")
        print(f"{split}: {len(tasks)} tasks, "
              f"{sum(len(t['steps']) for t in tasks)} steps -> {out}")


if __name__ == "__main__":
    main()
