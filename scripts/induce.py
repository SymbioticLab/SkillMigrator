# -*- coding: utf-8 -*-
"""Induce a static TIP library from Mind2Web training trajectories.

Clustering fixes the executable part of every TIP; the LLM skill writer then
writes its intent, slot descriptors and synonyms (one call per TIP).

Example::

    python scripts/induce.py --out skills/mind2web.json --llm dashscope
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillmigrator.benchmarks.mind2web import (  # noqa: E402
    iter_split, split_path, to_trajectory)
from skillmigrator.library import (  # noqa: E402
    extract_candidates, induce, write_skills)
from skillmigrator.utils.model import build_model, complete  # noqa: E402


def _candidates(task: dict) -> list:
    return extract_candidates(to_trajectory(task))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="data/mind2web")
    parser.add_argument("--out", default="skills/mind2web.json")
    parser.add_argument("--max-skills", type=int, default=40,
                        help="library budget |K|")
    parser.add_argument("--llm", default="dashscope",
                        choices=["dashscope", "openai"],
                        help="LLM that writes the skills")
    parser.add_argument("--model", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Pool() as pool:
        candidates = [c for cs in pool.imap(
            _candidates, iter_split(split_path(args.data_dir, "train")),
            chunksize=4) for c in cs]
    library = induce(candidates, args.max_skills)
    model, formatter = build_model(args.llm, args.model)
    written = asyncio.run(write_skills(
        library, lambda prompt: complete(model, formatter, prompt)))
    library.save(args.out)
    print(f"{len(candidates)} candidates -> {len(library)} TIPs saved to "
          f"{args.out}")
    if written < len(library):
        print(f"warning: {len(library) - written} TIPs have no valid writer "
              "reply")


if __name__ == "__main__":
    main()
