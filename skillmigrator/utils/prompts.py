# -*- coding: utf-8 -*-
"""Prompt templates stored as Markdown files in ``build_in_prompt/``."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[2] / "build_in_prompt"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Read ``build_in_prompt/<name>.md``."""
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(name: str, **variables: object) -> str:
    """Load a template and substitute its ``{variable}`` placeholders in one
    pass (text inserted for one placeholder is never substituted again)."""
    return re.sub(r"\{(\w+)\}", lambda m: str(variables[m.group(1)]),
                  load_prompt(name))
