# -*- coding: utf-8 -*-
"""The browser: a Playwright MCP server reached through AgentScope.

The policy acts through the MCP tools of :data:`POLICY_TOOLS`; every action
returns the page as it is after the action.
"""
from __future__ import annotations

import copy
import re

from agentscope.mcp import StdIOStatefulClient
from agentscope.message import TextBlock
from agentscope.tool import Toolkit, ToolResponse

POLICY_TOOLS = (
    "browser_snapshot", "browser_click", "browser_type",
    "browser_select_option", "browser_press_key", "browser_hover",
    "browser_navigate", "browser_navigate_back", "browser_tabs",
    "browser_wait_for", "browser_handle_dialog", "browser_file_upload",
)
"""Playwright MCP tools of the policy's action space (click, fill, select,
press, hover, navigation, tab focus, wait), plus the two tools that close a
dialog or a file chooser: while one is open, Playwright MCP refuses every
other page tool.  ``browser_snapshot`` only observes."""


class Browser:
    """A Playwright MCP server reached through AgentScope's MCP client.

    The policy's toolkit wraps every MCP tool of :data:`POLICY_TOOLS` so that
    an action returns the page *after* the action (Playwright MCP >= 0.0.70
    writes post-action snapshots to files; the server runs with
    ``--snapshot-mode none`` and the wrapper appends ``browser_snapshot``).
    """

    def __init__(self) -> None:
        self.client = StdIOStatefulClient(
            "playwright", "npx", ["@playwright/mcp@0.0.77", "--isolated",
                                  "--snapshot-mode", "none", "--headless"])
        self.toolkit = Toolkit()
        self._funcs: dict = {}

    async def __aenter__(self) -> "Browser":
        await self.client.connect()
        for tool in await self.client.list_tools():
            if tool.name not in POLICY_TOOLS:
                continue
            func = await self.client.get_callable_function(
                tool.name, wrap_tool_result=False)
            self._funcs[tool.name] = func
            self.toolkit.register_tool_function(
                self._observed(tool.name),
                json_schema=copy.deepcopy(func.json_schema))
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.client.close()

    async def call(self, tool: str, **args: object) -> tuple[bool, str]:
        """Call one MCP tool and return ``(ok, text of the result)``."""
        if "ref" in args:  # skill primitives name the element by ref
            args["target"] = args.pop("ref")
        result = await self._funcs[tool](**args)
        text = "\n".join(getattr(b, "text", "") or ""
                         for b in result.content or [])
        return not result.isError, text

    async def snapshot(self) -> str:
        """The current page: URL, title and YAML accessibility snapshot.  A
        dialog or file chooser left open blocks it: the dialog is accepted,
        the file chooser cancelled, and the snapshot retried once."""
        ok, text = await self.call("browser_snapshot")
        if not ok and "### Modal state" in text:
            if "browser_handle_dialog" in text:
                await self.call("browser_handle_dialog", accept=True)
            if "browser_file_upload" in text:  # no paths: cancel
                await self.call("browser_file_upload")
            ok, text = await self.call("browser_snapshot")
        if not ok:
            raise RuntimeError(f"browser_snapshot failed: {text[:200]}")
        return text

    def _observed(self, tool: str):
        """Toolkit function for ``tool`` whose result ends with the page as
        it is after the call, or with the error that kept it from being
        read.  A call that leaves a dialog or file chooser open returns
        without the page: its outcome names the tool that closes it."""

        async def run(**kwargs: object) -> ToolResponse:
            ok, text = await self.call(tool, **kwargs)
            if tool != "browser_snapshot":
                text = _action_outcome(text)
                if ok and "### Modal state" not in text:
                    _, page = await self.call("browser_snapshot")
                    text = f"{text}\n{page}".strip()
            return ToolResponse(content=[TextBlock(type="text", text=text)])

        run.__name__ = tool
        return run


def _action_outcome(text: str) -> str:
    """Keep the outcome sections of an MCP action response (errors, result,
    generated code, dialogs); the page itself is appended separately."""
    keep = ("Error", "Result", "Ran Playwright code", "Modal state")
    parts = re.split(r"(?m)^### ", text)
    out = [p for p in parts[1:] if p.split("\n", 1)[0].strip() in keep]
    return "".join("### " + p for p in out).strip() or parts[0].strip()
