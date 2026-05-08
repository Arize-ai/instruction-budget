"""Anthropic provider (Claude Opus 4.7, Claude Sonnet 4)."""

from __future__ import annotations

import os
import time
from typing import Any

from anthropic import AsyncAnthropic

from .base import GenerationResult, Provider, register

# Opus 4.7 uses adaptive thinking with effort levels. Older Sonnet models use
# the legacy enabled+budget_tokens API. We branch on model id.
_LEGACY_THINKING_BUDGETS = {
    "low": 4_000,
    "medium": 8_000,
    "high": 16_000,
    "max": 32_000,
}

# Anthropic's adaptive effort levels.
_ADAPTIVE_EFFORT = {"low", "medium", "high", "max"}


def _uses_adaptive_thinking(model: str) -> bool:
    # Opus 4.7+ and Sonnet 4.6+ use the adaptive API. Older models use legacy.
    return model.startswith("claude-opus-4-7") or model.startswith("claude-sonnet-4-6")


@register("anthropic")
class AnthropicProvider(Provider):
    def __init__(self) -> None:
        self.client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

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
        thinking: dict[str, Any] | None = None
        output_config: dict[str, Any] | None = None
        effective_temperature = temperature

        if reasoning_effort:
            if _uses_adaptive_thinking(model):
                effort = reasoning_effort if reasoning_effort in _ADAPTIVE_EFFORT else "high"
                thinking = {"type": "adaptive"}
                output_config = {"effort": effort}
                # Adaptive thinking still requires temperature=1.0.
                effective_temperature = 1.0
            else:
                budget = _LEGACY_THINKING_BUDGETS.get(reasoning_effort, 16_000)
                if max_tokens <= budget:
                    max_tokens = budget + 8_192
                thinking = {"type": "enabled", "budget_tokens": budget}
                effective_temperature = 1.0

        kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        # Adaptive-thinking models deprecated explicit temperature; omit it
        # entirely. For others, keep our standard parameter.
        if not _uses_adaptive_thinking(model):
            kwargs["temperature"] = effective_temperature
        if thinking:
            kwargs["thinking"] = thinking
        if output_config:
            kwargs["output_config"] = output_config

        # Stream to avoid the SDK's 10-minute non-streaming cap. Required
        # whenever extended thinking is enabled at meaningful budgets.
        t0 = time.monotonic()
        async with self.client.messages.stream(**kwargs) as stream:
            msg = await stream.get_final_message()
        latency = time.monotonic() - t0

        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")

        # Anthropic doesn't expose a separate "reasoning_tokens" field; thinking
        # tokens are folded into output_tokens. Document this in the writeup.
        reasoning_tokens: int | None = None

        raw_params = {
            "temperature": effective_temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "thinking": thinking,
        }

        return GenerationResult(
            text=text,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_s=latency,
            finish_reason=msg.stop_reason,
            truncated=msg.stop_reason == "max_tokens",
            raw_params=raw_params,
        )
