# -*- coding: utf-8 -*-
"""Template plans: bound slots -> Playwright primitives (Section 3.2).

Each operation template has a fixed plan.  Slots that do not bind are
escalated to the policy; a fill that opens an autocomplete list stops the
plan so that the policy picks the suggestion.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..environment.snapshot import FILLABLE_ROLES, FORM_ROLES, Node, Snapshot
from ..library.tip import TIP
from ..utils.text import is_icon_label, is_submit_label, normalize, tokens
from .binder import match_option, options_of


@dataclass
class Primitive:
    """One Playwright MCP tool call emitted by a skill plan."""

    tool: str
    args: dict = field(default_factory=dict)
    guard: bool = False
    """For a fill followed by more primitives: the executor stops after it
    if typing opened an autocomplete list (see :func:`suggestions_open`)."""


def find_submit(snapshot: Snapshot, field_refs: list[str],
                icon_ok: bool) -> Node | None:
    """The submit button of the form holding ``field_refs``: the nearest
    button labelled with a submit keyword, searched outwards from the
    fields' common container but not beyond their ``search`` landmark.  A
    button inside another form or search landmark does not count.  With
    ``icon_ok`` (search template) an icon-only button also counts."""
    chains = [snapshot.ancestors(r) for r in field_refs]
    rest = [set(c) for c in chains[1:]]
    common = [a for a in chains[0] if all(a in c for c in rest)][:6]
    for i, a in enumerate(common):  # a search landmark bounds the walk
        if snapshot.by_ref[a].role == "search":
            common = common[:i + 1]
            break
    own = set().union(*chains)  # every ancestor of the fields

    def other_form(n: Node) -> bool:
        return any(snapshot.by_ref[a].role in FORM_ROLES and a not in own
                   for a in snapshot.ancestors(n.ref))

    last = max(snapshot.order[r] for r in field_refs)
    for container in common:
        found = [n for n in snapshot.subtree(container)
                 if n.role == "button" and (
                     is_submit_label(n.name)
                     or (icon_ok and is_icon_label(n.name)))
                 and not other_form(n)]
        if found:  # prefer the closest button after the last field
            return min(found, key=lambda n: (
                snapshot.order[n.ref] < last,
                abs(snapshot.order[n.ref] - last)))
    return None


def suggestions_open(snapshot: Snapshot, field: Node, value: str,
                     before: Snapshot) -> bool:
    """Whether typing ``value`` into ``field`` opened an autocomplete list:
    an option, or a node shortly after the field, whose label contains every
    typed word and that was not on the page ``before`` the fill (same role
    and name).  The plan then stops before its next primitive so that the
    policy picks a suggestion (or submits) instead of the skill committing
    a submit the page does not expect."""
    words = set(tokens(value))
    if not words:
        return False
    same = [n for n in snapshot.nodes if n.ref == field.ref] or [
        n for n in snapshot.nodes
        if n.role == field.role and normalize(n.name) == normalize(field.name)]
    start = snapshot.order[same[0].ref] if same else len(snapshot.nodes)
    field_ref = same[0].ref if same else field.ref
    seen = {(n.role, normalize(n.name)) for n in before.nodes}

    def other_dropdown(n: Node) -> bool:  # e.g. an option of a native select
        select = snapshot.select_of(n) if n.role == "option" else None
        return select is not None and select.ref != field_ref

    return any(
        n.name and n.role not in FILLABLE_ROLES and not other_dropdown(n)
        and (n.role, normalize(n.name)) not in seen
        and words <= set(tokens(n.name))
        and (n.role == "option" or 0 < snapshot.order[n.ref] - start <= 20)
        for n in snapshot.nodes)


# --------------------------------------------------------------------- plan
def emit_plan(skill: TIP, values: dict[str, str], bindings: dict[str, Node],
              snapshot: Snapshot) -> tuple[list[Primitive], str]:
    """Plan of ``sigma_k``: the primitives to execute and an escalation
    reason (``""`` when the skill completes the subtask on its own).

    * search: fill the query, then click the submit button, or press Enter
      when no submit button binds;
    * fill_and_submit: one fill per bound slot in declared order, then click
      the button labelled with a submit keyword;
    * fill: one fill per bound slot in declared order; the policy finishes
      the subtask (``no_submit``), e.g. by picking a suggestion;
    * click_by_text: click the bound control (select it, for an option of
      a native select).

    A slot with a value that does not bind is escalated to the policy; the
    plan then stops before submitting so the policy can finish the form.
    """
    if skill.template == "click_by_text":
        node = next(iter(bindings.values()), None)
        if node is None:
            return [], "unbound_target"
        select = snapshot.select_of(node) if node.role == "option" else None
        if select is not None:  # an option of a native select is selected
            return [Primitive("browser_select_option", {
                "element": select.name, "ref": select.ref,
                "values": [node.name]})], ""
        return [Primitive("browser_click",
                          {"element": node.name, "ref": node.ref})], ""

    primitives = []
    for slot in skill.slots:
        node = bindings.get(slot.key)
        if node is None:
            continue
        if slot.op == "select":
            option = match_option(values[slot.key], options_of(snapshot, node))
            primitives.append(Primitive("browser_select_option", {
                "element": node.name, "ref": node.ref,
                "values": [option or values[slot.key]]}))
        else:
            primitives.append(Primitive("browser_type", {
                "element": node.name, "ref": node.ref,
                "text": values[slot.key]}))
    if not primitives:
        return [], "unbound_slots"
    escalation = "unbound_slots" if len(bindings) < len(values) else ""
    if skill.template == "fill" and not escalation:
        escalation = "no_submit"  # the policy finishes the subtask
    if skill.submit and not escalation:
        submit = find_submit(snapshot, [n.ref for n in bindings.values()],
                             icon_ok=skill.template == "search")
        if submit is not None:
            primitives.append(Primitive("browser_click", {
                "element": submit.name, "ref": submit.ref}))
        elif skill.template == "search":
            primitives[-1].args["submit"] = True  # type, then press Enter
        else:
            escalation = "unbound_submit"
    for p in primitives[:-1]:
        p.guard = p.tool == "browser_type"
    return primitives, escalation
