# -*- coding: utf-8 -*-
"""Run SkillMigrator on a live website (AgentScope + Playwright MCP).

The first LLM call plans the task on the start page and reserves a first
action.  Each subtask is matched against the TIP library on the live
accessibility snapshot (Algorithm 1); retrieved skills run as Playwright
primitives without LLM calls, and everything else is handled by the
AgentScope ReAct policy, which starts from the reserved action when no
skill acts on the start page.

Example::

    export DASHSCOPE_API_KEY=...
    python main.py --library skills/mind2web.json \
        --start-url https://www.example.com --task "Find ..."

The library comes from ``scripts/induce.py``.  The policy's steps are
printed as they happen; ``--out`` saves the episode as JSON.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from skillmigrator.agents import SkillMigratorBrowserAgent
from skillmigrator.environment import Browser
from skillmigrator.library import SkillLibrary
from skillmigrator.utils.model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="the user instruction")
    parser.add_argument("--start-url", default=None)
    parser.add_argument("--library", default="skills/mind2web.json",
                        help="TIP library from scripts/induce.py")
    parser.add_argument("--llm", default="dashscope",
                        choices=["dashscope", "openai"])
    parser.add_argument("--model", default=None,
                        help="model name (default: qwen-max / gpt-4.1)")
    parser.add_argument("--top-k", type=int, default=1,
                        help="skills above the gate tried in order")
    parser.add_argument("--react-only", action="store_true",
                        help="baseline: the ReAct policy alone, no planner "
                             "and no skills")
    parser.add_argument("--out", default=None, help="write the episode JSON")
    return parser.parse_args()


async def run(args: argparse.Namespace) -> int:
    if args.react_only:
        library = SkillLibrary()
    elif Path(args.library).exists():
        library = SkillLibrary.load(args.library)
    else:
        print(f"no TIP library at {args.library}; induce one first with "
              "scripts/induce.py (see README)", file=sys.stderr)
        return 2
    model, formatter = build_model(args.llm, args.model)
    async with Browser() as browser:
        agent = SkillMigratorBrowserAgent(library, model, formatter, browser,
                                          top_k=args.top_k)
        episode = await agent.run(args.task, args.start_url,
                                  react_only=args.react_only)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            episode.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")
    for i, t in enumerate(episode.subtasks, 1):
        how = (f"skill {t.skill} ran {t.executed} action(s)"
               if t.executed else "no skill action")
        first = f"; first action {t.first_action}" if t.first_action else ""
        print(f"[{i}] {t.subtask}\n    {how}{first}; policy actions: "
              f"{t.policy_actions}" + (f" ({t.escalation})" if t.escalation
                                       else ""), file=sys.stderr)
    print(f"LLM-action count N = {episode.n} ({episode.initial_calls} "
          f"first call [plan + first action] + {episode.policy_actions} "
          f"policy actions)", file=sys.stderr)
    if episode.answer:
        print(f"answer: {episode.answer}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run(parse_args())))
