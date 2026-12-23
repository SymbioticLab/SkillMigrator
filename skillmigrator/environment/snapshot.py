# -*- coding: utf-8 -*-
"""Accessibility-snapshot preprocessing (Section 3.1 of the paper).

A snapshot ``o`` is parsed into a flat, document-ordered list of
accessibility nodes (role, accessible name, agent-addressable ``ref`` and
parent).  From it we deterministically derive

* ``V(o)``   -- the interactive nodes the grounding stage may act on,
* ``rho(o)`` -- a one-line page summary: the page heading, the labelled
  controls inside the principal form and the primary button labels,
* ``tau(o)`` -- the cleaned tree skeleton consumed by the TED layout signal.

Two input formats are supported: the YAML accessibility snapshot returned by
the Playwright MCP server (live runs) and the cleaned HTML shipped with
Mind2Web (offline induction), whose ``backend_node_id`` becomes
the ``ref``.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from html.parser import HTMLParser

INTERACTIVE_ROLES = frozenset({
    "textbox", "searchbox", "combobox", "spinbutton", "button", "link",
    "checkbox", "radio", "switch", "menuitem", "menubutton", "option", "tab",
    "slider",
})
FILLABLE_ROLES = frozenset({"textbox", "searchbox", "combobox", "spinbutton"})
CLICKABLE_ROLES = frozenset({
    "link", "button", "tab", "menuitem", "menubutton", "option", "checkbox",
    "radio", "switch",
})
LABELABLE_ROLES = FILLABLE_ROLES | {"checkbox", "radio", "switch", "slider",
                                   "button"}  # what a <label> activates
FORM_ROLES = frozenset({"form", "search"})
MAX_TREE_NODES = 40

# Truncation priority for tau (applied to named nodes first, then to unnamed
# ones): fillable controls, then checkboxes, radios and switches, then
# buttons, then headings and form containers, then the rest.
_KEEP_PRIORITY = {
    **dict.fromkeys(FILLABLE_ROLES, 0),
    **dict.fromkeys(("checkbox", "radio", "switch"), 1),
    **dict.fromkeys(("button", "menubutton"), 2),
    **dict.fromkeys(("heading", "form", "search"), 3),
}


@dataclass
class Node:
    """One accessibility node."""

    ref: str
    """Agent-addressable reference, e.g. ``e42``."""
    role: str
    name: str = ""
    parent: str = ""
    """Reference of the parent node, ``""`` for top-level nodes."""
    disabled: bool = False
    tag: str = ""
    """HTML tag of the element (``""`` in Playwright snapshots)."""

    @property
    def addressable(self) -> bool:
        """Whether a primitive can target the node: it carries a page ref
        (nodes without one get a local ``_N`` id) and is not disabled."""
        return not self.ref.startswith("_") and not self.disabled


class Snapshot:
    """A parsed accessibility snapshot with the derived views of Section 3.1."""

    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = nodes
        self.by_ref = {n.ref: n for n in nodes}
        self.order = {n.ref: i for i, n in enumerate(nodes)}
        self.children: dict[str, list[str]] = {}
        for n in nodes:
            self.children.setdefault(n.parent, []).append(n.ref)

    @classmethod
    def parse(cls, text: str) -> "Snapshot":
        """Parse a Playwright YAML snapshot or a Mind2Web cleaned-HTML page."""
        text = text or ""
        if text.lstrip()[:1] == "<":
            return cls(_parse_html(text))
        return cls(_parse_yaml(text))

    # ------------------------------------------------------------------ tree
    def ancestors(self, ref: str) -> list[str]:
        """Parent chain of ``ref``, nearest first."""
        out, node = [], self.by_ref.get(ref)
        while node is not None and node.parent and node.parent not in out:
            out.append(node.parent)
            node = self.by_ref.get(node.parent)
        return out

    def subtree(self, root: str) -> list[Node]:
        """Nodes under ``root`` (inclusive) in document order."""
        out, stack = [], [root]
        while stack:
            ref = stack.pop()
            if ref in self.by_ref:
                out.append(self.by_ref[ref])
            stack.extend(reversed(self.children.get(ref, [])))
        return out

    def anchor(self, ref: str) -> Node | None:
        """The control that a click on ``ref`` activates: the interactive
        node at or above ``ref`` or, failing that, the first labelable
        control inside the nearest ``<label>`` at or above it (``None`` if
        a list item lies on the way, e.g. a suggestion inside the label)."""
        path = [self.by_ref[r] for r in (ref, *self.ancestors(ref))
                if r in self.by_ref]
        for node in path:
            if node.role in INTERACTIVE_ROLES:
                return node
        for node in path:
            if node.role == "listitem":
                return None
            if node.role == "label":
                return next((n for n in self.subtree(node.ref)[1:]
                             if n.role in LABELABLE_ROLES), None)
        return None

    # ----------------------------------------------------------------- views
    @cached_property
    def interactive(self) -> list[Node]:
        """``V(o)``: every interactive node a primitive can target.  Options
        of a native select are reached through the select itself (Playwright
        gives them no ref), so they are not in ``V``."""
        return [n for n in self.nodes
                if n.role in INTERACTIVE_ROLES and n.addressable
                and not (n.role == "option" and self.select_of(n))]

    def select_of(self, node: Node) -> Node | None:
        """The native select (combobox) listing ``node``, if any.

        In cleaned HTML it must be a ``<select>`` element.  Playwright
        snapshots carry no tags, so there an option inside a ``listbox``, or
        under a combobox that also holds a text field, belongs to an ARIA
        widget and is clicked like any other control.
        """
        for ref in self.ancestors(node.ref):
            parent = self.by_ref.get(ref)
            if parent is None or parent.role == "listbox":
                return None
            if parent.role == "combobox":
                if parent.tag:
                    return parent if parent.tag == "select" else None
                return None if any(n.role in FILLABLE_ROLES
                                   for n in self.subtree(ref)[1:]) else parent
            if parent.role in INTERACTIVE_ROLES:
                return None
        return None

    @cached_property
    def form_root(self) -> str:
        """Container of the page's *principal form* (``""`` if none).

        An explicit ``form``/``search`` container holding the most fillable
        controls wins, unless a Playwright snapshot (which shows an unnamed
        ``<form>`` as ``generic``) has containers with a button outside it
        that hold more: then the densest of those wins.  Without an explicit
        form, the densest container holding fillable controls and at least
        one button wins.  Density is ``#fillable - 0.05 * #interactive``, so
        the whole page never beats the form it contains.
        """
        fillable, buttons, interactive = Counter(), Counter(), Counter()
        for n in self.interactive:
            for a in self.ancestors(n.ref):
                interactive[a] += 1
                fillable[a] += n.role in FILLABLE_ROLES
                buttons[a] += n.role == "button"
        forms = [a for a in fillable if fillable[a]
                 and self.by_ref[a].role in FORM_ROLES]
        boxes = [a for a in fillable if fillable[a] and buttons[a]]
        if forms:
            best = max(forms, key=lambda a: (fillable[a], -self.order[a]))
            above = set(self.ancestors(best))
            # tagged nodes come from cleaned HTML, which shows every <form>
            boxes = [a for a in boxes if not self.by_ref[a].tag
                     and a not in above and fillable[a] > fillable[best]]
            if not boxes:
                return best
        if not boxes:
            return ""
        return max(boxes, key=lambda a: (
            fillable[a] - 0.05 * interactive[a], self.order[a]))

    @cached_property
    def skeleton(self) -> list[dict]:
        """``tau(o)``: the cleaned skeleton of the whole page.

        Interactive nodes, headings and form containers are kept, every kept
        node is linked to its nearest kept ancestor, and the result is
        truncated to ``MAX_TREE_NODES`` (named nodes first, fillable
        controls first among them).  Node ids are local (``n0``, ``n1``,
        ...); page refs are never stored in a skill.
        """
        keep = [n for n in self.nodes if n.role in INTERACTIVE_ROLES
                or n.role == "heading" or n.role in FORM_ROLES]
        if len(keep) > MAX_TREE_NODES:
            ranked = sorted(keep, key=lambda n: (
                not n.name, _KEEP_PRIORITY.get(n.role, 4), self.order[n.ref]))
            keep = sorted(ranked[:MAX_TREE_NODES],
                          key=lambda n: self.order[n.ref])
        ids = {n.ref: f"n{i}" for i, n in enumerate(keep)}
        return [{"id": ids[n.ref], "role": n.role, "name": n.name[:80],
                 "parent": next((ids[a] for a in self.ancestors(n.ref)
                                 if a in ids), "")}
                for n in keep]

    @cached_property
    def summary(self) -> str:
        """``rho(o)``: heading | labelled form controls | primary buttons."""
        heading = next((n.name for n in self.nodes
                        if n.role == "heading" and n.name), "")
        scope = self.subtree(self.form_root) if self.form_root else self.nodes
        fields = _unique(n.name for n in scope
                         if n.role in FILLABLE_ROLES and n.name)
        buttons = _unique(n.name for n in scope
                          if n.role == "button" and n.name) or _unique(
            n.name for n in self.interactive if n.role == "button" and n.name)
        parts = [heading[:120]]
        if fields:
            parts.append("fields: " + ", ".join(fields[:8]))
        if buttons:
            parts.append("buttons: " + ", ".join(buttons[:8]))
        return " | ".join(p for p in parts if p)

    def render(self, max_lines: int = 300) -> str:
        """The page as text for the LLM, in the style of a Playwright
        snapshot: one ``- role "name" [ref=eN]`` line per interactive node,
        heading or landmark, indented under its nearest shown ancestor."""
        shown = [n for n in self.nodes if n.addressable and (
            n.role in INTERACTIVE_ROLES or n.role in _RENDER_ROLES)]
        keep = {n.ref for n in shown}
        lines = []
        for n in shown:
            depth = sum(a in keep for a in self.ancestors(n.ref))
            name = f' "{n.name[:100]}"' if n.name else ""
            flags = " [disabled]" if n.disabled else ""
            lines.append(f"{'  ' * depth}- {n.role}{name} [ref={n.ref}]{flags}")
        if len(lines) > max_lines:
            lines = lines[:max_lines] + [
                f"- ... ({len(lines) - max_lines} more elements)"]
        return "\n".join(lines)


_RENDER_ROLES = frozenset({"heading", "form", "search", "navigation",
                           "dialog"})


def _unique(names) -> list[str]:
    return list(dict.fromkeys(name[:80] for name in names))


# --------------------------------------------------------- Playwright YAML
_YAML_LINE = re.compile(
    r"^(?P<indent>\s*)-\s+'?(?P<role>[A-Za-z][\w-]*)"
    r'(?:\s+"(?P<name>(?:[^"\\]|\\.)*)")?'
    r"(?P<attrs>(?:\s*\[[^\]]*\])*)'?\s*(?::\s*(?P<text>.*))?$",
)
_YAML_ATTR = re.compile(r"\[([\w-]+)(?:=([^\]]*))?\]")


def _parse_yaml(text: str) -> list[Node]:
    fenced = re.search(r"```yaml\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    nodes: list[Node] = []
    stack: list[tuple[int, str]] = []
    for line in text.splitlines():
        m = _YAML_LINE.match(line)
        if m is None:
            continue
        attrs = dict(_YAML_ATTR.findall(m.group("attrs") or ""))
        ref = attrs.get("ref") or f"_{len(nodes)}"
        indent = len(m.group("indent"))
        while stack and stack[-1][0] >= indent:
            stack.pop()
        name = (m.group("name") or "").replace('\\"', '"')
        inline = (m.group("text") or "").strip().strip('"')
        nodes.append(Node(ref=ref, role=m.group("role").lower(),
                          name=(name or inline)[:200],
                          parent=stack[-1][1] if stack else "",
                          disabled="disabled" in attrs))
        stack.append((indent, ref))
    return nodes


# ------------------------------------------------------ Mind2Web cleaned HTML
_TAG_ROLES = {
    "a": "link", "button": "button", "select": "combobox",
    "textarea": "textbox", "option": "option", "form": "form",
    "label": "label", "li": "listitem", "img": "img", "svg": "img",
    "nav": "navigation", "dialog": "dialog",
    **{f"h{i}": "heading" for i in range(1, 7)},
}
_INPUT_ROLES = {
    "search": "searchbox", "number": "spinbutton", "checkbox": "checkbox",
    "radio": "radio", "submit": "button", "button": "button",
    "reset": "button", "image": "button", "file": "button", "range": "slider",
}
_LABEL_ATTRS = ("aria_label", "aria-label", "placeholder", "title", "alt",
                "role")
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})


class _HTMLToAX(HTMLParser):
    """Approximates the browser's accessibility tree from cleaned HTML.

    Accessible names follow the usual precedence (aria-label, placeholder,
    title, alt, text content; the value of an input button); an unnamed form
    control takes the text of the ``<label>`` wrapping it, and a fillable one
    also that of the label just before it.  Mind2Web strips
    ``type="hidden"``, so an untyped, unlabelled ``<input>`` carrying a value
    is treated as a hidden field.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[Node] = []
        self.stack: list[dict] = []
        self.hidden = 0
        self.label: tuple[str, str] | None = None  # (text, parent ref)
        self.fallback: dict[str, str] = {}  # control ref -> name attribute

    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = {k.lower(): (v or "") for k, v in attrs}
        kind = a.get("type", "").lower()
        if self.hidden or kind == "hidden" or "hidden" in a \
                or a.get("aria_hidden", a.get("aria-hidden")) == "true" \
                or (tag == "input" and not kind and (a.get("value") or a.get(
                    "input_value")) and not any(a.get(k) for k in _LABEL_ATTRS)):
            self.hidden += tag not in _VOID_TAGS
            return
        role = a.get("role", "").lower() or (
            _INPUT_ROLES.get(kind or "text", "textbox")
            if tag == "input" else _TAG_ROLES.get(tag, "generic"))
        name = (a.get("aria_label") or a.get("aria-label")
                or a.get("placeholder") or a.get("title") or a.get("alt") or "")
        if tag == "input" and kind in ("submit", "reset", "button", "image"):
            name = name or a.get("value") or a.get("input_value") or {
                "submit": "Submit", "reset": "Reset"}.get(kind, "")
        ref = (f"e{a['backend_node_id']}" if a.get("backend_node_id")
               else f"_{len(self.nodes)}")
        node = Node(ref=ref, role=role, name=name.strip()[:200],
                    parent=self.stack[-1]["node"].ref if self.stack else "",
                    disabled="disabled" in a, tag=tag)
        self.nodes.append(node)
        if role in FILLABLE_ROLES:
            self._name_control(node, a)
        elif role in ("checkbox", "radio", "switch"):  # wrapping label only
            labels = [e for e in self.stack if e["tag"] == "label"]
            if labels:
                labels[-1]["controls"].append(node)
        if tag not in _VOID_TAGS:
            self.stack.append({"tag": tag, "node": node, "text": [],
                               "controls": []})
        elif name and self.stack and role not in FILLABLE_ROLES:
            self.stack[-1]["text"].append(name)

    def _name_control(self, node: Node, attrs: dict) -> None:
        open_labels = [e for e in self.stack if e["tag"] == "label"]
        outer = {e["node"].ref for e in self.stack}
        if open_labels:
            open_labels[-1]["controls"].append(node)
        elif self.label and self.label[1] in outer:
            if not node.name:
                node.name = self.label[0]
            self.label = None
        if attrs.get("name"):
            self.fallback[node.ref] = attrs["name"]

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            self.hidden -= tag not in _VOID_TAGS  # as counted on the way in
            return
        if not any(e["tag"] == tag for e in self.stack):
            return
        while self.stack[-1]["tag"] != tag:
            self._close(self.stack.pop())
        self._close(self.stack.pop())

    def _close(self, entry: dict) -> None:
        node, text = entry["node"], " ".join(entry["text"]).strip()[:200]
        if entry["tag"] == "label":
            for control in entry["controls"]:
                control.name = control.name or text
            if not entry["controls"]:
                self.label = (text, node.parent)
        if not node.name and node.role not in FILLABLE_ROLES | FORM_ROLES:
            node.name = text  # forms are named by their author, not content
        if self.stack and node.role not in FILLABLE_ROLES:
            bubbled = text or node.name
            if bubbled:
                self.stack[-1]["text"].append(bubbled)

    def handle_data(self, data: str) -> None:
        if not self.hidden and self.stack and data.strip():
            self.stack[-1]["text"].append(data.strip())

    def finish(self) -> list[Node]:
        while self.stack:
            self._close(self.stack.pop())
        for node in self.nodes:
            if not node.name and node.ref in self.fallback:
                node.name = self.fallback[node.ref]
        return self.nodes


def _parse_html(text: str) -> list[Node]:
    parser = _HTMLToAX()
    try:
        parser.feed(text)
    except Exception:  # noqa: BLE001 - malformed pages keep the partial tree
        pass
    return parser.finish()
