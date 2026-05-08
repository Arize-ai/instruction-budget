"""Arize AX tracing setup. Required — the runner refuses to start without
ARIZE_SPACE_ID and ARIZE_API_KEY in the environment.

Uses arize-otel for OTLP export and OpenInference instrumentation libraries
for automatic span creation around provider SDK calls. The runner adds
manual spans on top with experiment metadata (model, density, seed, etc.).
"""

from __future__ import annotations

import os

from arize.otel import register
from openinference.instrumentation.anthropic import AnthropicInstrumentor
from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

PROJECT_NAME = "ifscale-2026"

_tracer_provider: TracerProvider | None = None


def init_tracing(project_name: str = PROJECT_NAME) -> TracerProvider:
    """Initialize Arize AX tracing. Idempotent. Fail fast if creds missing."""
    global _tracer_provider
    if _tracer_provider is not None:
        return _tracer_provider

    space_id = os.environ.get("ARIZE_SPACE_ID")
    api_key = os.environ.get("ARIZE_API_KEY")
    if not space_id or not api_key:
        raise RuntimeError(
            "ARIZE_SPACE_ID and ARIZE_API_KEY must be set. Tracing is required, "
            "not optional — see plan §4.8."
        )

    _tracer_provider = register(
        space_id=space_id,
        api_key=api_key,
        project_name=project_name,
    )

    # Auto-instrument the three SDK providers. DeepSeek uses the OpenAI SDK
    # against an alternate base_url; OpenAIInstrumentor covers it.
    AnthropicInstrumentor().instrument(tracer_provider=_tracer_provider)
    OpenAIInstrumentor().instrument(tracer_provider=_tracer_provider)
    GoogleGenAIInstrumentor().instrument(tracer_provider=_tracer_provider)

    return _tracer_provider


def get_tracer(name: str = "ifscale.runner"):
    if _tracer_provider is None:
        init_tracing()
    return trace.get_tracer(name)
