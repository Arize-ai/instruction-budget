"""Google provider (Gemini 3.1 Pro, Gemini 2.5 Pro)."""

from __future__ import annotations

import os
import time
from typing import Any

from google import genai
from google.genai import types

from .base import GenerationResult, Provider, register

# thinking_budget in tokens. Gemini 3.1 Pro supports up to 32k thinking tokens.
_THINKING_BUDGETS = {
    "low": 4_000,
    "medium": 8_000,
    "high": 16_000,
    "max": 32_000,
}


@register("google")
class GoogleProvider(Provider):
    def __init__(self) -> None:
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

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
        thinking_config = None
        if reasoning_effort:
            budget = _THINKING_BUDGETS.get(reasoning_effort, 16_000)
            thinking_config = types.ThinkingConfig(
                include_thoughts=False,
                thinking_budget=budget,
            )

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            thinking_config=thinking_config,
        )

        t0 = time.monotonic()
        resp = await self.client.aio.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        latency = time.monotonic() - t0

        text = resp.text or ""

        usage = resp.usage_metadata
        input_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0
        reasoning_tokens = getattr(usage, "thoughts_token_count", None)

        # candidates[0].finish_reason — may be FinishReason enum
        finish_reason = None
        truncated = False
        if resp.candidates:
            fr = resp.candidates[0].finish_reason
            finish_reason = str(fr) if fr is not None else None
            truncated = finish_reason in ("MAX_TOKENS", "FinishReason.MAX_TOKENS")

        raw_params = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "thinking_budget": _THINKING_BUDGETS.get(reasoning_effort) if reasoning_effort else None,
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
