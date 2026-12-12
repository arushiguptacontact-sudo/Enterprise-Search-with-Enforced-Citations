"""Arize tracing via OpenTelemetry + OpenInference.

- Every OpenAI-SDK call is auto-traced. That covers OpenRouter embeddings and Claude chat,
  with model, token counts and latency.
- Pipeline stages get manual spans through `span("retrieve", kind="RETRIEVER", ...)`.
- Tracing is a no-op when Arize credentials are missing, so tests and offline runs never
  try to export.

`python -m es.tracing` sends one test trace to verify credentials.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from opentelemetry import trace

from es.config import get_settings

PROJECT = "enterprise-search"


@lru_cache
def init_tracing(project: str = PROJECT) -> bool:
    """Idempotent. Returns True if spans are exported to Arize."""
    s = get_settings()
    if not (s.arize_space_id and s.arize_api_key):
        return False
    from arize.otel import register
    from openinference.instrumentation.openai import OpenAIInstrumentor

    provider = register(
        space_id=s.arize_space_id,
        api_key=s.arize_api_key,
        project_name=project,
        verbose=False,
    )
    OpenAIInstrumentor().instrument(tracer_provider=provider)
    return True


def tracer() -> trace.Tracer:
    return trace.get_tracer("es")


@contextlib.contextmanager
def span(name: str, kind: str = "CHAIN", **attrs: Any) -> Iterator[trace.Span]:
    """Manual span with an OpenInference kind (CHAIN, RETRIEVER, RERANKER, LLM, EMBEDDING)."""
    with tracer().start_as_current_span(name) as sp:
        sp.set_attribute("openinference.span.kind", kind)
        for k, v in attrs.items():
            if v is not None:
                sp.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else str(v))
        yield sp


def main() -> None:
    if not init_tracing():
        raise SystemExit("ARIZE_SPACE_ID / ARIZE_API_KEY not set")
    with span("tracing_check", kind="CHAIN", **{"input.value": "ping", "output.value": "pong"}):
        pass
    trace.get_tracer_provider().force_flush(timeout_millis=15_000)  # type: ignore[attr-defined]
    print(f"sent test span to Arize project '{PROJECT}'. It should appear within a minute.")


if __name__ == "__main__":
    main()
