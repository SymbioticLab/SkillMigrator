# -*- coding: utf-8 -*-
"""Chat models used by the planner, the fallback policy and induction.

``build_model`` returns an AgentScope model/formatter pair for DashScope
(default) or any OpenAI-compatible endpoint.
"""
from __future__ import annotations

import os

from agentscope.formatter import (
    DashScopeChatFormatter,
    FormatterBase,
    OpenAIChatFormatter,
)
from agentscope.message import Msg
from agentscope.model import ChatModelBase, DashScopeChatModel, OpenAIChatModel


def build_model(provider: str = "dashscope", model_name: str | None = None,
                temperature: float = 0.1,
                ) -> tuple[ChatModelBase, FormatterBase]:
    """Create a model and its formatter.

    Args:
        provider (`str`, defaults to `"dashscope"`):
            ``dashscope`` (reads ``DASHSCOPE_API_KEY``) or ``openai`` (reads
            ``OPENAI_API_KEY`` and optional ``OPENAI_BASE_URL``).
        model_name (`str | None`, optional):
            Defaults to ``qwen-max`` (DashScope) or ``gpt-4.1`` (OpenAI).
        temperature (`float`, defaults to `0.1`):
            Sampling temperature.
    """
    if provider == "dashscope":
        return DashScopeChatModel(
            model_name=model_name or "qwen-max",
            api_key=os.environ["DASHSCOPE_API_KEY"], stream=False,
            generate_kwargs={"temperature": temperature},
        ), DashScopeChatFormatter()
    if provider == "openai":
        return OpenAIChatModel(
            model_name=model_name or "gpt-4.1",
            api_key=os.environ["OPENAI_API_KEY"], stream=False,
            generate_kwargs={"temperature": temperature},
        ), OpenAIChatFormatter()
    raise ValueError(f"unknown provider: {provider}")


async def complete(model: ChatModelBase, formatter: FormatterBase,
                   prompt: str) -> str:
    """One text-only chat completion."""
    response = await model(await formatter.format([Msg("user", prompt,
                                                       "user")]))
    return "".join(block.get("text", "") for block in response.content
                   if block.get("type") == "text")
