"""Rerankers behind one interface, with a per-(model, query, chunk) score cache.

- `cohere:<model>`: Cohere Rerank (e.g. rerank-v4.0-pro) through OpenRouter or the native
  Cohere API (es.providers.rerank). Needs COHERE_API_KEY for the native path; the trial key is
  rate-limited, so the cache matters.
- `local:<fastembed model>`: ONNX cross-encoder on CPU, free (e.g. BAAI/bge-reranker-v2-m3-int8).

Both score each (query, passage) pair independently, so cached scores are reusable across
candidate-pool sizes: a top-N sweep (25/50/100) costs one scoring pass at the largest N.
On failure or timeout, `rerank_hits` falls back to the fused order rather than failing the
request (resilience requirement in the PRD).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from functools import lru_cache

from es.config import get_settings
from es.retrieval.search import Hit

MAX_PASSAGE_CHARS = 2000  # ~512 tokens: cross-encoders truncate anyway; keeps payloads small


_LOCK = threading.Lock()  # one shared connection; API requests run in several threads


@lru_cache
def _cache() -> sqlite3.Connection:
    p = get_settings().cache_dir / "rerank_scores.sqlite"
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p, check_same_thread=False)
    con.execute(
        "CREATE TABLE IF NOT EXISTS scores (model TEXT, qhash TEXT, chunk_id TEXT, score REAL,"
        " PRIMARY KEY (model, qhash, chunk_id))"
    )
    return con


def _qhash(query: str) -> str:
    return hashlib.sha256(query.encode()).hexdigest()[:24]


@lru_cache
def _local_model(name: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(name)


def _score_uncached(model: str, query: str, passages: list[str]) -> list[float]:
    kind, _, name = model.partition(":")
    if kind == "local":
        return [float(x) for x in _local_model(name).rerank(query, passages, batch_size=16)]
    if kind == "cohere":
        from es.providers import rerank as api_rerank

        scored = api_rerank(query, passages, top_n=len(passages), model=name)
        out = [0.0] * len(passages)
        for idx, sc in scored:
            out[idx] = sc
        return out
    raise ValueError(f"unknown reranker {model!r} (use local:<name> or cohere:<name>)")


def score(model: str, query: str, hits: list[Hit]) -> tuple[list[float], dict]:
    """Relevance score per hit (same order). Returns (scores, stats)."""
    con, qh = _cache(), _qhash(query)
    ids = [h.chunk_id for h in hits]
    with _LOCK:
        cached = (
            dict(
                con.execute(
                    f"SELECT chunk_id, score FROM scores WHERE model=? AND qhash=? AND chunk_id IN "
                    f"({','.join('?' * len(ids))})",
                    [model, qh, *ids],
                ).fetchall()
            )
            if ids
            else {}
        )
    missing = [h for h in hits if h.chunk_id not in cached]
    t0 = time.perf_counter()
    if missing:
        passages = [_passage(h) for h in missing]
        new = _score_uncached(model, query, passages)
        with _LOCK, con:
            con.executemany(
                "INSERT OR REPLACE INTO scores VALUES (?,?,?,?)",
                [(model, qh, h.chunk_id, s) for h, s in zip(missing, new, strict=True)],
            )
        cached.update({h.chunk_id: s for h, s in zip(missing, new, strict=True)})
    ms = (time.perf_counter() - t0) * 1000
    return [cached[i] for i in ids], {
        "scored": len(missing),
        "cached": len(hits) - len(missing),
        "ms": ms,
    }


def _passage(h: Hit) -> str:
    head = h.payload.get("title", "")
    return f"{head}\n{h.text}"[:MAX_PASSAGE_CHARS]


def keep_top(ranked: list[Hit], fused: list[Hit], keep: int, top_n: int) -> list[Hit]:
    """The reranker's order, but search's first `keep` results always get a slot."""
    protected = fused[: min(keep, top_n)]
    ids = {h.chunk_id for h in protected}
    out = ranked[:top_n]
    missing = [h for h in protected if h.chunk_id not in {x.chunk_id for x in out}]
    for _ in missing:  # make room by dropping the lowest-ranked unprotected results
        out.pop(max(i for i, h in enumerate(out) if h.chunk_id not in ids))
    return out + missing


def rerank_hits(
    query: str, hits: list[Hit], top_n: int | None = None, model: str | None = None
) -> tuple[list[Hit], dict]:
    """Reorder hits by reranker score. Falls back to fused order on any reranker error."""
    s = get_settings()
    model = model or s.reranker
    top_n = top_n or s.rerank_top_n
    if not hits:
        return [], {"fallback": False}
    if model.startswith("llm:"):  # listwise: one call orders the whole pool (ADR 007)
        from es.retrieval.llm_rerank import llm_rerank

        ranked, info = llm_rerank(query, hits, top_n=max(top_n, 16), model=model[4:])
        return keep_top(ranked, hits, s.rerank_keep_top, top_n), info
    try:
        scores, stats = score(model, query, hits)
    except Exception as e:  # noqa: BLE001 - degrade, never fail the request
        return hits[:top_n], {"fallback": True, "error": f"{type(e).__name__}: {e}"[:200]}
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    out = []
    for i in order[:top_n]:
        h = hits[i]
        h.payload = {**h.payload, "rerank_score": scores[i]}
        out.append(h)
    return out, {"fallback": False, **stats}


def cache_stats() -> dict:
    rows = _cache().execute("SELECT model, COUNT(*) FROM scores GROUP BY model").fetchall()
    return {m: n for m, n in rows}


if __name__ == "__main__":
    print(json.dumps(cache_stats(), indent=1))
