"""OpenAI provider (GPT-5.5, GPT-4.1).

GPT-5.5 uses the Responses API with `reasoning.effort`. GPT-4.1 is non-reasoning.
"""

from __future__ import annotations

import os
import time
from typing import Any

from openai import AsyncOpenAI

from .base import GenerationResult, Provider, register


@register("openai")
class OpenAIProvider(Provider):
    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        reasoning_effort: str | None = "high",
        **extra: Any,
    ) -> GenerationResult:
        is_reasoning = model.startswith(("gpt-5", "o"))

        kwargs: dict[str, Any] = {
            "model": model,
            "input": prompt,
            "max_output_tokens": max_tokens,
        }
        if is_reasoning and reasoning_effort:
            # OpenAI's Responses API accepts {"effort": "low|medium|high|xhigh"}.
            kwargs["reasoning"] = {"effort": reasoning_effort}
            # Reasoning models reject custom temperature; omit it.
        else:
            kwargs["temperature"] = temperature

        t0 = time.monotonic()
        resp = await self.client.responses.create(**kwargs)
        latency = time.monotonic() - t0

        text = resp.output_text or ""

        usage = resp.usage
        input_tokens = getattr(usage, "input_tokens", 0)
        output_tokens = getattr(usage, "output_tokens", 0)
        reasoning_tokens = None
        details = getattr(usage, "output_tokens_details", None)
        if details is not None:
            reasoning_tokens = getattr(details, "reasoning_tokens", None)

        finish_reason = getattr(resp, "status", None)
        truncated = finish_reason == "incomplete"

        raw_params = {
            "temperature": temperature if not is_reasoning else None,
            "max_output_tokens": max_tokens,
            "reasoning_effort": reasoning_effort if is_reasoning else None,
        }

        return GenerationResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_s=latency,
            finish_reason=finish_reason,
            truncated=truncated,
            raw_params=raw_params,
        )
