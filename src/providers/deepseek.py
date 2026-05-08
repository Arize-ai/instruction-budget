"""DeepSeek provider (DeepSeek V4 Pro Think Max).

DeepSeek exposes an OpenAI-compatible chat completions endpoint at
https://api.deepseek.com. The "Think Max" mode is selected via a
provider-specific param; verify against current docs before week-3 runs.
"""

from __future__ import annotations

import os
import time
from typing import Any

from openai import AsyncOpenAI

from .base import GenerationResult, Provider, register


@register("deepseek")
class DeepSeekProvider(Provider):
    def __init__(self) -> None:
        self.client = AsyncOpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com/v1",
        )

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
        # DeepSeek's reasoning is selected via the model name (e.g. "deepseek-reasoner")
        # rather than an effort knob. Pass reasoning_effort through extra_body in
        # case a future API surfaces it.
        extra_body: dict[str, Any] = {}
        if reasoning_effort and "reason" in model:
            extra_body["reasoning"] = {"effort": reasoning_effort}

        t0 = time.monotonic()
        resp = await self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body or None,
        )
        latency = time.monotonic() - t0

        choice = resp.choices[0]
        text = choice.message.content or ""

        usage = resp.usage
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        # DeepSeek exposes reasoning_content separately; reasoning_tokens may
        # appear in completion_tokens_details on newer API versions.
        reasoning_tokens = None
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            reasoning_tokens = getattr(details, "reasoning_tokens", None)

        finish_reason = choice.finish_reason
        truncated = finish_reason == "length"

        raw_params = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "extra_body": extra_body,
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
