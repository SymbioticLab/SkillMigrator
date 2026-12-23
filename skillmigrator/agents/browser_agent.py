# -*- coding: utf-8 -*-
"""Live SkillMigrator agent on AgentScope and the Playwright MCP server.

The first LLM call plans the task on the initial page and reserves a first
action (:mod:`skillmigrator.agents.planner`).  For each subtask the agent
reads the accessibility snapshot, runs Algorithm 1
(:class:`~skillmigrator.agents.skill_migrator.SkillMigrator`), executes the
emitted primitives through the MCP tools without any LLM call and, unless
the skill completes the subtask, hands it to the policy ``pi_theta``: an
AgentScope ``ReActAgent`` over the tools of
:data:`~skillmigrator.environment.browser.POLICY_TOOLS`.  When no skill
acts on the page of ``s_1``, the reserved action is the policy's first
step.

``N = 1 + sum_i N(s_i)``: one initial call, then
one LLM call per browser action the policy issues (snapshots and the final
``generate_response`` are not counted).
"""
from __future__ import annotations

import copy
import json
import uuid
from dataclasses import asdict, dataclass, field

from agentscope.agent import ReActAgent
from agentscope.formatter import FormatterBase
from agentscope.memory import InMemoryMemory
from agentscope.message import Msg, ToolResultBlock, ToolUseBlock
from agentscope.model import ChatModelBase
from agentscope.tool import Toolkit

from ..environment.browser import POLICY_TOOLS, Browser
from ..environment.snapshot import Node, Snapshot
from ..grounding.executor import Primitive, suggestions_open
from ..library.tip import SkillLibrary
from ..utils.prompts import render
from ..utils.text import normalize
from .planner import Plan, Planner, Subtask
from .skill_migrator import SkillMigrator, StepResult

SKILL_STATUS = {
    "below_gate": "No stored skill matches this subtask.",
    "no_slot_values": "No stored skill matches this subtask.",
    "uncovered_values": "No stored skill covers every value of this subtask.",
    "unbound_target": "A stored skill matched, but its target is not on "
                      "this page.",
    "unbound_slots": "A stored skill matched, but some fields are not on "
                     "this page.",
    "unbound_submit": "A stored skill filled the form but found no submit "
                      "button.",
    "no_submit": "A stored skill filled the form; the rest of the subtask "
                 "is yours.",
    "suggestions_open": "A stored skill typed a value and a suggestion list "
                        "opened; pick the matching suggestion or submit.",
    "primitive_failed": "A stored skill action failed on this page.",
}
"""What the policy is told about the skill attempt, by escalation reason."""


@dataclass
class SubtaskTrace:
    """What happened for one subtask."""

    subtask: str
    instantiation: dict
    skill: str | None = None
    primitives: list[dict] = field(default_factory=list)
    executed: int = 0
    """Skill primitives that ran successfully."""
    escalation: str = ""
    """Why the policy took over (``""`` if the skill finished the subtask)."""
    first_action: str = ""
    """For ``s_1``: ``used`` or ``discarded`` (the reserved action)."""
    policy_actions: int = 0
    """Browser actions issued by policy LLM calls (``N(s_i)``)."""


@dataclass
class Episode:
    """Result of one task."""

    task: str
    subtasks: list[SubtaskTrace] = field(default_factory=list)
    initial_calls: int = 1
    """The planning call (0 for the ReAct-only baseline)."""
    answer: str = ""

    @property
    def policy_actions(self) -> int:
        return sum(t.policy_actions for t in self.subtasks)

    @property
    def n(self) -> int:
        """``N = 1 + sum_i N(s_i)``."""
        return self.initial_calls + self.policy_actions

    def to_dict(self) -> dict:
        return {"task": self.task, "N": self.n,
                "initial_calls": self.initial_calls,
                "policy_actions": self.policy_actions,
                "answer": self.answer,
                "subtasks": [asdict(t) for t in self.subtasks]}


class SkillMigratorBrowserAgent:
    """First call + Algorithm 1 + ReAct fallback on a live browser.

    Args:
        library (`SkillLibrary`):
            The TIP library.
        model (`ChatModelBase`):
            LLM shared by the first call and the policy.
        formatter (`FormatterBase`):
            Formatter matching ``model``.
        browser (`Browser`):
            A connected Playwright MCP browser.
        top_k (`int`, defaults to `1`):
            See :class:`~skillmigrator.agents.skill_migrator.SkillMigrator`.
        max_iters (`int`, defaults to `10`):
            ReAct steps allowed per escalated subtask.
        react_max_iters (`int`, defaults to `30`):
            ReAct steps allowed for the whole task with ``react_only``.
    """

    def __init__(self, library: SkillLibrary, model: ChatModelBase,
                 formatter: FormatterBase, browser: Browser, top_k: int = 1,
                 max_iters: int = 10, react_max_iters: int = 30) -> None:
        self.browser = browser
        self.migrator = SkillMigrator(library, top_k=top_k)
        self.planner = Planner(model, formatter)
        self.max_iters, self.react_max_iters = max_iters, react_max_iters
        toolkit = Toolkit()  # own copy: ReActAgent adds generate_response
        for tool in browser.toolkit.tools.values():
            toolkit.register_tool_function(
                tool.original_func,
                json_schema=copy.deepcopy(tool.json_schema))
        self.policy = ReActAgent(
            name="policy", sys_prompt=render("react_policy"),
            model=model, formatter=formatter, toolkit=toolkit,
            memory=InMemoryMemory())

    async def run(self, task: str, start_url: str | None = None,
                  react_only: bool = False) -> Episode:
        """Plan ``task`` and execute every subtask.  With ``react_only``
        (the ReAct baseline) the policy solves the whole task alone."""
        episode = Episode(task, initial_calls=0 if react_only else 1)
        self.policy.max_iters = (self.react_max_iters if react_only
                                 else self.max_iters)
        if start_url:
            ok, text = await self.browser.call("browser_navigate",
                                               url=start_url)
            if not ok:
                raise RuntimeError(f"cannot open {start_url}: {text[:200]}")
        if react_only:
            trace = SubtaskTrace(task, {}, escalation="react_only")
            trace.policy_actions = await self._policy(
                task, Subtask(task), trace, episode)
            episode.subtasks.append(trace)
        else:
            page = await self.browser.snapshot()
            plan = await self.planner.plan(task, page)
            for i, sub in enumerate(plan.subtasks):
                episode.subtasks.append(await self._subtask(
                    task, sub, episode, plan if i == 0 else None))
        return episode

    async def _subtask(self, task: str, sub: Subtask, episode: Episode,
                       plan: Plan | None = None) -> SubtaskTrace:
        """Algorithm 1 for one subtask, then the policy if needed.  ``plan``
        is given for ``s_1`` only, with the reserved first action."""
        page = Snapshot.parse(await self.browser.snapshot())
        step = self.migrator.step(sub.subtask, page, sub.instantiation_dict)
        trace = _trace(sub, step)
        trace.executed, failure = await self._execute(step.primitives, page)
        trace.escalation = failure or trace.escalation
        # A skill that acted (even with a failed primitive) may have changed
        # the page, so the reserved action is used only if none did.
        reserved = (plan.first_action if plan is not None
                    and not step.used_skill else None)
        if not step.used_skill or trace.escalation:
            trace.policy_actions = await self._policy(task, sub, trace,
                                                      episode, reserved)
        if plan is not None and plan.first_action is not None:
            trace.first_action = "used" if reserved else "discarded"
        return trace

    async def _execute(self, primitives: list[Primitive],
                       snapshot: Snapshot) -> tuple[int, str]:
        """Run skill primitives in order.  Returns how many ran and why the
        plan stopped early (``""`` if it ran to the end).  A guarded fill
        compares the page after it with the page right before it."""
        before, stale = snapshot, False  # the page as last observed
        for done, p in enumerate(primitives, start=1):
            if p.guard and stale:
                before = Snapshot.parse(await self.browser.snapshot())
            ok, _ = await self.browser.call(p.tool, **p.args)
            if not ok:
                ok = await self._retry(p, snapshot.by_ref[p.args["ref"]])
            if not ok:
                return done - 1, "primitive_failed"
            stale = True
            if p.guard:
                after = Snapshot.parse(await self.browser.snapshot())
                if suggestions_open(after, snapshot.by_ref[p.args["ref"]],
                                    p.args["text"], before=before):
                    return done, "suggestions_open"
                before, stale = after, False
        return len(primitives), ""

    async def _retry(self, p: Primitive, node: Node) -> bool:
        """Repeat a failed primitive once if the page replaced its element
        (e.g. a search box re-rendered after typing): the old ref is gone
        and exactly one element with the same role and name is there."""
        page = Snapshot.parse(await self.browser.snapshot())
        same = [n for n in page.nodes if n.role == node.role
                and normalize(n.name) == normalize(node.name)]
        if node.ref in page.by_ref or len(same) != 1:
            return False
        ok, _ = await self.browser.call(p.tool,
                                        **{**p.args, "ref": same[0].ref})
        return ok

    async def _policy(self, task: str, sub: Subtask, trace: SubtaskTrace,
                      episode: Episode, reserved: dict | None = None) -> int:
        """Let the ReAct policy finish the subtask.  A ``reserved`` first
        action is executed as the policy's first step without an LLM call.
        Returns ``N(s_i)``: the browser actions issued by policy calls."""
        await self.policy.memory.clear()
        done = [f"- {t.subtask}" for t in episode.subtasks]
        skill = SKILL_STATUS.get(trace.escalation, "")
        if trace.executed:
            skill += " Actions it executed: " + json.dumps(
                trace.primitives[:trace.executed], ensure_ascii=False)
        prompt = Msg("user", render(
            "react_subtask", instruction=task, subtask=sub.subtask,
            values=json.dumps(sub.instantiation_dict, ensure_ascii=False)
            if sub.instantiation_dict else "(none)",
            history="\n".join(done) or "(none)",
            skill=skill.strip() or "(none)",
            snapshot=await self.browser.snapshot()), "user")
        if reserved is None:
            reply = await self.policy(prompt)
        else:
            await self.policy.memory.add(prompt)
            await self._replay(reserved)
            reply = await self.policy()
        episode.answer = reply.get_text_content() or episode.answer
        actions = sum(1 for m in await self.policy.memory.get_memory()
                      if m.role == "assistant"
                      for b in m.get_content_blocks("tool_use")
                      if b["name"] in POLICY_TOOLS
                      and b["name"] != "browser_snapshot")
        return actions - (reserved is not None)

    async def _replay(self, action: dict) -> None:
        """Execute a reserved action as if the policy had issued it: the
        tool call and its result are added to the policy's memory."""
        call = ToolUseBlock(type="tool_use", id=uuid.uuid4().hex,
                            name=action["tool"], input=dict(action["args"]))
        await self.policy.memory.add(Msg(self.policy.name, [call],
                                         "assistant"))
        output: list = []
        async for chunk in await self.policy.toolkit.call_tool_function(call):
            output = chunk.content
        await self.policy.memory.add(Msg("system", [ToolResultBlock(
            type="tool_result", id=call["id"], name=call["name"],
            output=output)], "system"))


def _trace(sub: Subtask, step: StepResult) -> SubtaskTrace:
    r = step.retrieval
    return SubtaskTrace(
        subtask=sub.subtask, instantiation=dict(sub.instantiation_dict),
        skill=r.skill.skill_id if r.skill else None,
        primitives=[{"tool": p.tool, **p.args} for p in step.primitives],
        escalation=step.escalation)
