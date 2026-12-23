# -*- coding: utf-8 -*-
"""Skill induction: training trajectories -> a library of TIPs.

1. **Segment** every trajectory into chunks by action shape: one or more
   fills (``TYPE``/``SELECT``, each optionally preceded by a focus click on
   the same control) and the submit that follows them, if any.  A single
   typed query with a submit is a ``search``, any other run of fills with
   a submit is a ``fill_and_submit``, and a run of fills without one is a
   ``fill``.  A click on a labelled control is a ``click_by_text``.
   Anything else stays with the policy.
2. **Build** a candidate TIP per chunk: slots from the filled controls, the
   template from the action shape, and ``tau_k`` from the cleaned skeleton
   of the page the chunk started on.  The candidate keeps the raw labels
   and actions of its chunk as evidence for the skill writer.
3. **Cluster** candidates by operation template and slot families, keep the
   best-supported clusters under a library budget (round-robin over
   templates), and merge each cluster (``tau_k`` is the medoid member
   tree).
4. **Write** every retained TIP with the LLM skill writer
   (:mod:`skillmigrator.library.writer`): intent, slot descriptors and
   synonym sets ``T_xi``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..environment.snapshot import CLICKABLE_ROLES, FILLABLE_ROLES, Snapshot
from ..retrieval.layout import layout_similarity
from ..utils.text import is_icon_label, is_submit_label, normalize, tokens
from .tip import TEMPLATES, TIP, Slot, SkillLibrary


@dataclass
class Action:
    """One primitive action of a trajectory, grounded on the snapshot."""

    op: str
    """``CLICK``, ``TYPE``, ``SELECT``, ``ENTER``, ``HOVER``, ..."""
    role: str = ""
    name: str = ""
    value: str = ""
    ref: str = ""


@dataclass
class Trajectory:
    """A successful demonstration: one snapshot before every action."""

    task: str
    actions: list[Action]
    snapshots: list[Snapshot]
    website: str = ""


@dataclass
class Chunk:
    template: str
    """A template of ``Sigma`` or ``"other"`` (left to the policy)."""
    start: int
    actions: list[Action]
    fills: list[Action] = field(default_factory=list)
    submit: Action | None = None


@dataclass
class Candidate:
    """The candidate TIP of one chunk with the evidence the skill writer
    reads about it."""

    tip: TIP
    labels: list[str]
    """Accessible name of the control behind each slot."""
    submit: str = ""
    """Label of the submit control (``Enter`` for a key press)."""
    task: str = ""
    """Instruction of the trajectory the chunk comes from."""
    steps: list[str] = field(default_factory=list)
    """The chunk's actions, e.g. ``[textbox] Search -> TYPE: laptops``."""


# ------------------------------------------------------------ segmentation
def _is_fill(a: Action) -> bool:
    return a.op == "SELECT" or (a.op == "TYPE" and a.role in FILLABLE_ROLES)


def _same_control(a: Action, b: Action) -> bool:
    # Consecutive actions come from different snapshots: Playwright refs are
    # stable across them, Mind2Web node ids are not, so fall back to the
    # control's role and accessible name.
    return (bool(a.ref) and a.ref == b.ref) or (
        a.role == b.role and bool(normalize(a.name))
        and normalize(a.name) == normalize(b.name))


def _is_submit(a: Action, fills: list[Action]) -> bool:
    """ENTER, or a click on a button labelled with a submit keyword.  After
    a single typed query an icon-only button (no word in its label, e.g. a
    magnifier glyph) is the search button."""
    if a.op == "ENTER":
        return True
    if a.op != "CLICK" or a.role not in ("button", "link"):
        return False
    if is_submit_label(a.name):
        return True
    return (a.role == "button" and len(fills) == 1 and fills[0].op == "TYPE"
            and is_icon_label(a.name))


def segment(actions: list[Action]) -> list[Chunk]:
    """Greedy segmentation of a trajectory into operation-template chunks."""
    chunks, i, n = [], 0, len(actions)
    while i < n:
        j, fills = i, []
        while j < n:
            if _is_fill(actions[j]):
                fills.append(actions[j])
            elif not (actions[j].op == "CLICK" and j + 1 < n
                      and _is_fill(actions[j + 1])
                      and _same_control(actions[j], actions[j + 1])):
                break  # neither a fill nor a focus click on the next fill
            j += 1
        if fills:
            submit = (actions[j] if j < n and _is_submit(actions[j], fills)
                      else None)
            j += submit is not None
            template = ("fill" if submit is None else
                        "search" if len(fills) == 1 and fills[0].op == "TYPE"
                        else "fill_and_submit")
            chunks.append(Chunk(template, i, actions[i:j], fills, submit))
            i = j
            continue
        a = actions[i]
        clickable = a.op == "CLICK" and a.role in CLICKABLE_ROLES and a.name
        chunks.append(Chunk("click_by_text" if clickable else "other", i, [a]))
        i += 1
    return chunks


# ---------------------------------------------------------- candidate TIPs
_STOPWORDS = frozenset({
    "a", "an", "the", "your", "my", "our", "please", "enter", "type",
    "select", "choose", "input", "field", "required", "optional", "here",
    "of", "for", "to", "or", "and", "in", "on", "at", "by", "with", "is",
    "are", "be", "you", "we", "it", "this", "that", "what", "how", "which",
    "many", "much", "do", "want", "would", "like", "can", "will", "e", "g",
    "ex", "eg", "etc", "click", "press", "button",
})
_FAMILIES = [  # checked in order; the first family sharing a token wins
    ("sort", {"sort", "sortby", "order"}),
    ("price", {"price", "cost", "budget", "max", "min", "maximum", "minimum"}),
    ("time", {"date", "dates", "time", "hour", "minute", "minutes", "am", "pm",
              "month", "day", "checkin", "checkout", "when"}),
    ("count", {"guests", "adults", "children", "travelers", "travellers",
               "passengers", "rooms", "quantity", "qty", "people", "party"}),
    ("origin", {"from", "origin", "departure", "depart", "leaving", "pickup",
                "pick"}),
    ("destination", {"to", "destination", "arrival", "where", "going",
                     "dropoff", "drop"}),
    ("location", {"location", "city", "address", "zip", "zipcode", "postal",
                  "near", "state", "country", "town", "station"}),
    ("query", {"search", "query", "keyword", "keywords", "find", "term",
               "looking"}),
    ("title", {"title", "headline", "subject", "summary", "topic"}),
    ("content", {"body", "content", "description", "message", "comment",
                 "review", "details"}),
    ("name", {"name", "first", "last", "firstname", "lastname", "surname"}),
    ("email", {"email", "mail"}),
    ("password", {"password", "passcode"}),
    ("phone", {"phone", "telephone", "mobile"}),
]


def label_tokens(name: str) -> list[str]:
    """Content tokens of a control label."""
    return [t for t in dict.fromkeys(tokens(name))
            if t not in _STOPWORDS and len(t) > 1 and not t.isdigit()][:8]


def slot_family(name: str) -> str:
    """Coarse semantic family of a field label (Title/Headline -> title);
    labels outside every family share the family ``value``.  ``from`` and
    ``to`` only count in short labels ("From", "Flying to"), not inside a
    sentence ("Select how often to receive an alert")."""
    toks = set(tokens(name))
    if len(toks) > 3:
        toks -= {"from", "to"}
    return next((family for family, aliases in _FAMILIES if toks & aliases),
                "value")


def build_tip(chunk: Chunk, snapshot: Snapshot, website: str) -> TIP:
    """Candidate TIP of one chunk."""
    if chunk.template == "click_by_text":
        a = chunk.actions[0]
        slots = [Slot("target_value",
                      f"the visible label of the {a.role} to click",
                      ["target_value", *label_tokens(a.name)], a.role, "click")]
        intent = f"Click a {a.role} identified by its visible label"
    else:
        slots = []
        for f in chunk.fills:
            op = "select" if f.op == "SELECT" else "type"
            family = slot_family(f.name)
            n = sum(s.key.split("_")[0] == family for s in slots)
            verb = "the option to choose in" if op == "select" else "the text for"
            key = family if n == 0 else f"{family}_{n + 1}"
            slots.append(Slot(key, f"{verb} the {f.role} labelled {f.name}".strip(),
                              [family, *label_tokens(f.name)], f.role, op))
        labels = ", ".join(f.name for f in chunk.fills if f.name) or "input"
        intent = (f"Enter a value into the {labels} field"
                  if chunk.template == "search"
                  else f"Fill in the form fields {labels}")
        if chunk.submit is not None:
            label = chunk.submit.name if chunk.submit.op != "ENTER" else ""
            intent += f" and submit with {label or 'Enter'}"
    return TIP(skill_id="", intent=intent, template=chunk.template,
               slots=slots, tree=snapshot.skeleton,
               websites=[website] if website else [])


def signature(tip: TIP) -> tuple:
    """Clustering key: the action shape (template, primitive per slot)
    refined by slot families so that e.g. login and search forms with the
    same shape stay apart."""
    if tip.template == "click_by_text":
        return (tip.template, tip.slots[0].role)
    return (tip.template, tuple((s.op, s.key) for s in tip.slots))


def _medoid_tree(trees: list[list[dict]]) -> list[dict]:
    trees = [t for t in trees if t][:8]
    if len(trees) <= 2:
        return trees[0] if trees else []
    total = [sum(layout_similarity(a, b) for b in trees) for a in trees]
    return trees[max(range(len(trees)), key=total.__getitem__)]


def merge_cluster(members: list[TIP], skill_id: str) -> TIP:
    """Merge a cluster of candidate TIPs into one record."""
    base = members[0]
    slots = []
    for i, slot in enumerate(base.slots):
        column = [m.slots[i] for m in members]
        synonyms = Counter(t for s in column for t in s.synonyms)
        slots.append(Slot(
            slot.key, Counter(s.descriptor for s in column).most_common(1)[0][0],
            [t for t, _ in synonyms.most_common(12)],
            Counter(s.role for s in column).most_common(1)[0][0], slot.op))
    intent = Counter(m.intent for m in members).most_common(1)[0][0]
    return TIP(skill_id=skill_id, intent=intent, template=base.template,
               slots=slots, tree=_medoid_tree([m.tree for m in members]),
               websites=sorted({w for m in members for w in m.websites}))


def _step(a: Action) -> str:
    return f"[{a.role}] {a.name} -> {a.op}" + (f": {a.value}" if a.value else "")


def extract_candidates(trajectory: Trajectory) -> list[Candidate]:
    """One candidate TIP per template chunk of a trajectory."""
    out = []
    for chunk in segment(trajectory.actions):
        if chunk.template not in TEMPLATES:
            continue
        fills = chunk.fills or chunk.actions[:1]  # click: the clicked control
        submit = chunk.submit
        out.append(Candidate(
            build_tip(chunk, trajectory.snapshots[chunk.start],
                      trajectory.website),
            labels=[a.name for a in fills],
            submit=("" if submit is None else
                    "Enter" if submit.op == "ENTER" else submit.name),
            task=trajectory.task, steps=[_step(a) for a in chunk.actions]))
    return out


def cluster_evidence(tip: TIP, members: list[Candidate]) -> dict:
    """What the skill writer sees about a cluster: its action shape, the
    labels behind each slot across websites, and member chunks from
    different websites."""
    slots = []
    for i, slot in enumerate(tip.slots):
        labels = Counter(" ".join(m.labels[i].split())[:80] for m in members
                         if i < len(m.labels) and m.labels[i].strip())
        slots.append({"key": slot.key, "op": slot.op, "role": slot.role,
                      "observed_labels": dict(labels.most_common(15))})
    submits = Counter(m.submit for m in members if m.submit)
    examples, sites = [], set()
    for m in members:
        site = next(iter(m.tip.websites), "")
        if site not in sites and len(examples) < 8:
            sites.add(site)
            examples.append({"website": site, "task": m.task,
                             "steps": m.steps})
    return {"template": tip.template, "submit": tip.submit,
            "support": len(members), "websites": len(tip.websites),
            "slots": slots, "submit_labels": dict(submits.most_common(5)),
            "examples": examples}


def induce(candidates: list[Candidate], max_skills: int = 40,
           min_support: int = 2) -> SkillLibrary:
    """Cluster candidate TIPs into a static library.

    Args:
        candidates (`list[Candidate]`):
            Output of :func:`extract_candidates` over the training
            trajectories.
        max_skills (`int`, defaults to `40`):
            Library budget (the library-cost regulariser of Eq. 1), spent
            round-robin over templates, best-supported clusters first.
        min_support (`int`, defaults to `2`):
            A pattern must recur in at least this many chunks.

    Returns:
        `SkillLibrary`:
            The library with the evidence of every cluster; its intents,
            descriptors and synonyms are written next by
            :func:`skillmigrator.library.writer.write_skills`.
    """
    clusters: dict[tuple, list[Candidate]] = defaultdict(list)
    for c in candidates:
        clusters[signature(c.tip)].append(c)
    ranked: dict[str, list[list[Candidate]]] = defaultdict(list)
    for sig, members in sorted(clusters.items(),
                               key=lambda kv: (-len(kv[1]), str(kv[0]))):
        if len(members) >= min_support:
            ranked[sig[0]].append(members)
    chosen: list[list[Candidate]] = []
    while len(chosen) < max_skills and any(ranked.values()):
        for template in TEMPLATES:
            if ranked[template] and len(chosen) < max_skills:
                chosen.append(ranked[template].pop(0))
    library = SkillLibrary()
    for i, members in enumerate(chosen):
        tip = merge_cluster([m.tip for m in members],
                            f"tip_{i:03d}_{members[0].tip.template}")
        library.add(tip)
        library.evidence[tip.skill_id] = cluster_evidence(tip, members)
    return library

