"""Provider interface. Each provider hits its native API directly.

Per plan §4.3, every request sets temperature, max_tokens, and reasoning_effort
explicitly, and the result records the actual values used.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int | None  # None when the provider doesn't expose it
    latency_s: float
    finish_reason: str | None
    truncated: bool
    raw_params: dict[str, Any] = field(default_factory=dict)


class Provider(ABC):
    """Async generation interface. Implementations live in sibling modules."""

    name: str  # e.g. "anthropic", "openai", "google", "deepseek"

    @abstractmethod
    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        reasoning_effort: str | None = "high",
        **extra: Any,
    ) -> GenerationResult: ...


# Lazy registry — providers import their SDKs lazily so missing optional deps
# don't break unrelated providers.
_REGISTRY: dict[str, type[Provider]] = {}


def register(name: str):
    def decorator(cls: type[Provider]) -> type[Provider]:
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_provider(name: str) -> Provider:
    # Trigger imports so decorators run.
    from . import anthropic, deepseek, google, openai  # noqa: F401

    if name not in _REGISTRY:
        raise ValueError(f"Unknown provider: {name}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()
