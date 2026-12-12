"""One place that knows which vendor endpoint serves embeddings, chat, and rerank.

provider = "openrouter" (default): a single OpenRouter key. Embeddings and chat use the
OpenAI-compatible API at openrouter.ai; rerank uses OpenRouter's /rerank endpoint.
provider = "native": OpenAI for embeddings, Anthropic for Claude, Cohere for rerank.

`python -m es.providers` runs a live check of all three and prints what works.
"""

from __future__ import annotations

import sys
import time
from functools import lru_cache

import httpx
from openai import AsyncOpenAI, OpenAI

from es.config import get_settings

# Config uses vendor-native ids; OpenRouter namespaces them and uses dotted versions.
OPENROUTER_IDS = {
    "text-embedding-3-large": "openai/text-embedding-3-large",
    "text-embedding-3-small": "openai/text-embedding-3-small",
    "claude-sonnet-5-5": "anthropic/claude-sonnet-5.5",
    "claude-opus-5-5": "anthropic/claude-opus-5.5",
    "claude-haiku-5-5": "anthropic/claude-haiku-5.5",
    "rerank-v4.0-pro": "cohere/rerank-v4.0-pro",
}


def model_id(native_id: str) -> str:
    """Config ids may be vendor-native ('claude-sonnet-5-5') or already namespaced
    ('qwen/qwen3-embedding-8b'); namespaced ids pass through unchanged."""
    if get_settings().provider == "openrouter":
        return OPENROUTER_IDS.get(native_id, native_id)
    return native_id


def embed_kwargs() -> dict:
    """OpenAI-models accept `dimensions`; for others we truncate locally (see embed.fit_dims)."""
    s = get_settings()
    return {"dimensions": s.embed_dims} if "text-embedding-3" in s.embed_model else {}


def format_query(q: str) -> str:
    s = get_settings()
    if "qwen3-embedding" in s.embed_model.lower():
        return f"Instruct: {s.embed_query_instruction}\nQuery: {q}"
    return q


def _openai_kwargs() -> dict:
    s = get_settings()
    if s.provider == "openrouter":
        if not s.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (add it to .env)")
        return {"api_key": s.openrouter_api_key, "base_url": s.openrouter_base_url}
    if not s.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set (add it to .env)")
    return {"api_key": s.openai_api_key}


# Embedding clients do NOT retry internally: the caller owns retries, so a request is never
# resent by two stacked retry layers (a timed-out request may still be billed upstream).
@lru_cache
def embed_client() -> OpenAI:
    return OpenAI(**_openai_kwargs(), max_retries=0, timeout=300)


@lru_cache
def aembed_client() -> AsyncOpenAI:
    return AsyncOpenAI(**_openai_kwargs(), max_retries=0, timeout=300)


def embed_extra_body() -> dict:
    """OpenRouter routing: cheapest provider first, hard price ceiling, and report the
    billed cost in `usage.cost` so spend is measured, not estimated."""
    s = get_settings()
    if s.provider != "openrouter":
        return {}
    return {
        "provider": {"sort": "price", "max_price": {"prompt": s.embed_max_price_per_m}},
        "usage": {"include": True},
    }


@lru_cache
def chat_client() -> OpenAI:
    """OpenAI-compatible chat client. Native provider uses Anthropic's OpenAI-compatible
    endpoint so generation code is identical across providers."""
    s = get_settings()
    if s.provider == "openrouter":
        return OpenAI(**_openai_kwargs(), max_retries=3, timeout=s.llm_timeout)
    return OpenAI(
        api_key=s.anthropic_api_key,
        base_url="https://api.anthropic.com/v1/",
        max_retries=3,
        timeout=s.llm_timeout,
    )


def rerank(
    query: str, documents: list[str], top_n: int, model: str | None = None
) -> list[tuple[int, float]]:
    """Cohere rerank. Returns [(index into documents, relevance score)] best first.
    Uses the native Cohere API when COHERE_API_KEY is set (trial keys work), else OpenRouter."""
    s = get_settings()
    if s.cohere_api_key:
        url, key, mid = (
            "https://api.cohere.com/v2/rerank",
            s.cohere_api_key,
            model or s.rerank_model,
        )
    else:
        url, key = f"{s.openrouter_base_url}/rerank", s.openrouter_api_key
        mid = OPENROUTER_IDS.get(model or s.rerank_model, model or s.rerank_model)
    r = httpx.post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": mid,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        },
        timeout=s.rerank_timeout,
    )
    r.raise_for_status()
    return [(x["index"], x["relevance_score"]) for x in r.json()["results"]]


def check() -> int:
    """Live smoke test of every capability the pipeline needs."""
    s = get_settings()
    print(f"provider={s.provider}")
    ok = True

    def step(name: str, fn) -> None:
        nonlocal ok
        t0 = time.time()
        try:
            msg = fn()
            print(f"  OK   {name:28} {msg} ({(time.time() - t0) * 1000:.0f} ms)")
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            ok = False
            print(f"  FAIL {name:28} {type(e).__name__}: {str(e)[:300]}")

    def emb() -> str:
        r = embed_client().embeddings.create(
            model=model_id(s.embed_model), input=["hello", "world"], **embed_kwargs()
        )
        n = len(r.data[0].embedding)
        if n < s.embed_dims:
            raise RuntimeError(f"model returns {n}-d vectors, smaller than embed_dims")
        how = "API" if n == s.embed_dims else f"local truncation {n}->{s.embed_dims}"
        return f"{model_id(s.embed_model)}: {n}-d ({how}), usage={getattr(r.usage, 'total_tokens', '?')}"

    def emb_b64() -> str:
        r = embed_client().embeddings.create(
            model=model_id(s.embed_model), input=["x"], encoding_format="base64", **embed_kwargs()
        )
        e = r.data[0].embedding
        return f"returns {type(e).__name__}" + (" (base64 supported)" if isinstance(e, str) else "")

    def emb_quality() -> str:
        import numpy as np

        from es.ingest.embed import fit_dims

        docs = [
            "The API gateway autoscaler warmup caused a 5xx surge in the evening.",
            "Team lunch is moved to Thursday at the Italian place.",
        ]
        q = format_query("why did we see 5xx errors at night?")
        r = embed_client().embeddings.create(
            model=model_id(s.embed_model), input=[q, *docs], **embed_kwargs()
        )
        m = fit_dims(np.array([d.embedding for d in r.data], dtype=np.float32))
        sims = m[1:] @ m[0]
        if sims[0] <= sims[1]:
            raise RuntimeError(f"relevant doc not ranked first: {sims}")
        return f"cosine relevant={sims[0]:.3f} vs irrelevant={sims[1]:.3f} at {m.shape[1]}-d"

    def chat() -> str:
        r = chat_client().chat.completions.create(
            model=model_id(s.gen_model),
            max_tokens=20,
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        )
        return f"{model_id(s.gen_model)} -> {r.choices[0].message.content!r}"

    def rr() -> str:
        res = rerank("gpu autoscaler warmup", ["lunch menu", "autoscaler warmup caused 5xx"], 2)
        if res[0][0] != 1:
            raise RuntimeError(f"unexpected order {res}")
        return f"{model_id(s.rerank_model)} -> {res}"

    step("embeddings", emb)
    step("embeddings (base64)", emb_b64)
    step("embeddings (sanity ranking)", emb_quality)
    step("chat (generator)", chat)
    step("rerank", rr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(check())
