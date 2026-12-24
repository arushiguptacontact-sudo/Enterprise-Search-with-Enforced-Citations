"""Dense embeddings for chunk shards: `python -m es.ingest.embed --strategy source_aware`.

Output: .cache/emb/<model>-<dims>/<strategy>/<shard>.npy, float16, one row per chunk in
shard order (chunk ids are deterministic, so shard row order is the cache key).
Shards that already have an .npy are skipped, so re-runs never pay twice.

Modes
- batch (default): OpenAI Batch API, 50% cheaper, ~minutes to hours of latency. One batch
  per shard, at most --inflight batches queued at once (org enqueued-token limits). State is
  persisted in batches.json so the command can be killed and resumed.
- sync: concurrent /v1/embeddings calls with a token-per-minute throttle.

Query-time embedding (single strings) lives in `embed_query`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gzip
import hashlib
import io
import json
import time
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np
import openai
from openai import AsyncOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from es.config import get_settings
from es.ingest.chunk_corpus import chunks_dir
from es.ingest.chunking import Chunk
from es.providers import (
    aembed_client,
    embed_client,
    embed_extra_body,
    embed_kwargs,
    format_query,
    model_id,
)

MAX_INPUT_TOKENS = 8191


def emb_dir(strategy: str) -> Path:
    s = get_settings()
    d = s.cache_dir / "emb" / f"{s.embed_model.replace('/', '__')}-{s.embed_dims}" / strategy
    d.mkdir(parents=True, exist_ok=True)
    return d


def shard_paths(strategy: str) -> list[Path]:
    return sorted(chunks_dir(strategy).glob("*.jsonl.gz"))


def read_shard(path: Path) -> Iterator[Chunk]:
    with gzip.open(path, "rt") as f:
        for line in f:
            yield Chunk.model_validate_json(line)


def npy_path(strategy: str, shard: Path) -> Path:
    return emb_dir(strategy) / shard.name.replace(".jsonl.gz", ".npy")


def _decode(item) -> np.ndarray:
    emb = item.embedding if hasattr(item, "embedding") else item["embedding"]
    if isinstance(emb, str):  # base64 float32
        return np.frombuffer(base64.b64decode(emb), dtype=np.float32)
    return np.asarray(emb, dtype=np.float32)


def fit_dims(m: np.ndarray) -> np.ndarray:
    """Truncate to embed_dims (Matryoshka) and L2-normalize, float32."""
    m = m[:, : get_settings().embed_dims]
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _normalize(m: np.ndarray) -> np.ndarray:
    # API vectors are unit-norm at full size; truncated `dimensions` are re-normalized by the
    # API, but normalize again so float16 rounding never skews cosine scores.
    return fit_dims(m).astype(np.float16)


# ---------------------------------------------------------------- query time


QUERY_TIMEOUT_S = 15.0  # a user is waiting; bulk indexing keeps the 300 s client default


def _query_cache_file(text: str) -> Path:
    s = get_settings()
    d = s.cache_dir / "query_emb" / f"{s.embed_model.replace('/', '__')}-{s.embed_dims}"
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha256(text.encode()).hexdigest()[:24] + ".json")


@lru_cache(maxsize=4096)
def _embed_query_cached(text: str) -> tuple[float, ...]:
    f = _query_cache_file(text)
    if f.exists():
        return tuple(json.loads(f.read_text()))
    s = get_settings()

    @retry(
        retry=retry_if_exception_type(TRANSIENT),
        wait=wait_random_exponential(min=0.5, max=4),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def call():
        return embed_client().embeddings.create(
            model=model_id(s.embed_model),
            input=[format_query(text)],
            timeout=QUERY_TIMEOUT_S,
            **embed_kwargs(),
        )

    v = fit_dims(np.array([call().data[0].embedding], dtype=np.float32))[0].tolist()
    f.write_text(json.dumps(v))
    return tuple(v)


def embed_query(text: str) -> list[float]:
    """Query embedding with a short timeout, retries on transient errors, and a cache
    (in memory + on disk) so repeated questions skip the network. The cache is keyed by the
    raw question; the query instruction and model are fixed per cache directory."""
    return list(_embed_query_cached(text))


def embed_passage(text: str) -> list[float]:
    """Embed document-like text at query time: Qwen3 gets no instruction for documents."""
    s = get_settings()
    r = embed_client().embeddings.create(
        model=model_id(s.embed_model), input=[text], timeout=QUERY_TIMEOUT_S, **embed_kwargs()
    )
    return fit_dims(np.array([r.data[0].embedding], dtype=np.float32))[0].tolist()


async def aembed_query(text: str) -> list[float]:
    s = get_settings()
    r = await aembed_client().embeddings.create(
        model=model_id(s.embed_model), input=[format_query(text)], **embed_kwargs()
    )
    return fit_dims(np.array([r.data[0].embedding], dtype=np.float32))[0].tolist()


# ---------------------------------------------------------------- batch mode


def _batch_requests(shard: Path) -> tuple[bytes, int]:
    s = get_settings()
    texts = [c.embed_text for c in read_shard(shard)]
    buf = io.StringIO()
    for start in range(0, len(texts), s.embed_batch):
        body = {
            "model": s.embed_model,
            "input": texts[start : start + s.embed_batch],
            "dimensions": s.embed_dims,
            "encoding_format": "base64",
        }
        line = {"custom_id": f"{start}", "method": "POST", "url": "/v1/embeddings", "body": body}
        buf.write(json.dumps(line) + "\n")
    return buf.getvalue().encode(), len(texts)


def run_batch(strategy: str, inflight: int, poll_s: int) -> None:
    s = get_settings()
    if s.provider != "native":
        raise SystemExit("batch mode needs ES_PROVIDER=native (OpenRouter has no Batch API)")
    client = embed_client()
    state_path = emb_dir(strategy) / "batches.json"
    state: dict[str, dict] = json.loads(state_path.read_text()) if state_path.exists() else {}

    def save() -> None:
        state_path.write_text(json.dumps(state, indent=1))

    todo = [p for p in shard_paths(strategy) if not npy_path(strategy, p).exists()]
    print(f"{len(todo)} shards need embeddings")
    while True:
        active = {k: v for k, v in state.items() if v["status"] in ("submitted",)}
        pending = [p for p in todo if p.name not in state or state[p.name]["status"] == "retry"]

        # submit
        for p in pending[: max(0, inflight - len(active))]:
            payload, n = _batch_requests(p)
            f = client.files.create(file=(p.name + ".req.jsonl", payload), purpose="batch")
            b = client.batches.create(
                input_file_id=f.id, endpoint="/v1/embeddings", completion_window="24h"
            )
            state[p.name] = {"status": "submitted", "batch_id": b.id, "file_id": f.id, "n": n}
            save()
            print(f"submitted {p.name}: {n} chunks -> {b.id}", flush=True)

        # poll
        for name, st in list(state.items()):
            if st["status"] != "submitted":
                continue
            b = client.batches.retrieve(st["batch_id"])
            if b.status == "completed" and b.output_file_id:
                rows: dict[int, list[np.ndarray]] = {}
                text = client.files.content(b.output_file_id).text
                for line in text.splitlines():
                    r = json.loads(line)
                    if r.get("error") or r["response"]["status_code"] != 200:
                        raise RuntimeError(f"{name}: request {r['custom_id']} failed: {r}")
                    data = sorted(r["response"]["body"]["data"], key=lambda d: d["index"])
                    rows[int(r["custom_id"])] = [_decode(d) for d in data]
                mat = np.vstack([v for _, vs in sorted(rows.items()) for v in vs])
                if mat.shape[0] != st["n"]:
                    raise RuntimeError(f"{name}: got {mat.shape[0]} rows, expected {st['n']}")
                shard = chunks_dir(strategy) / name
                save_atomic(npy_path(strategy, shard), _normalize(mat))
                st["status"] = "done"
                usage = getattr(b, "usage", None)
                st["tokens"] = getattr(usage, "total_tokens", None)
                save()
                print(f"done {name}: {mat.shape}", flush=True)
            elif b.status in ("failed", "expired", "cancelled"):
                errs = [e.code for e in (b.errors.data if b.errors else [])]
                print(f"{name}: batch {b.status} {errs}; will retry", flush=True)
                st["status"] = "retry"
                save()

        remaining = [p for p in todo if state.get(p.name, {}).get("status") != "done"]
        if not remaining:
            print("all shards embedded")
            return
        done = sum(1 for p in todo if state.get(p.name, {}).get("status") == "done")
        print(
            f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} done, "
            f"{sum(1 for v in state.values() if v['status'] == 'submitted')} in flight",
            flush=True,
        )
        time.sleep(poll_s)


# ---------------------------------------------------------------- sync mode


class PartialResponse(RuntimeError):
    """Provider returned fewer embeddings than inputs (seen occasionally via routers)."""


# Only transient failures are retried. 4xx like 401/403 (bad key, spend limit) fail fast.
TRANSIENT = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
    PartialResponse,
)


class Spend:
    """Billed cost reported by OpenRouter (`usage.cost`) plus actual token counts."""

    def __init__(self) -> None:
        self.cost = 0.0
        self.tokens = 0
        self.requests = 0
        self.unreported = 0  # responses without a cost field

    def add(self, usage) -> None:
        self.requests += 1
        if usage is None:
            self.unreported += 1
            return
        self.tokens += getattr(usage, "prompt_tokens", 0) or getattr(usage, "total_tokens", 0) or 0
        extra = getattr(usage, "model_extra", None) or {}
        cost = extra.get("cost")
        if cost is None:
            self.unreported += 1
        else:
            self.cost += float(cost)


async def _embed_texts(
    client: AsyncOpenAI,
    texts: list[str],
    sem: asyncio.Semaphore,
    throttle: _Throttle,
    spend: Spend,
) -> np.ndarray:
    s = get_settings()

    @retry(
        retry=retry_if_exception_type(TRANSIENT),
        wait=wait_random_exponential(min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def one(batch: list[str]) -> list[np.ndarray]:
        async with sem:
            await throttle.take(sum(len(t) for t in batch) // 4)
            # base64 cuts response size ~4x; _decode also accepts float lists if ignored.
            r = await client.embeddings.create(
                model=model_id(s.embed_model),
                input=batch,
                encoding_format="base64",
                extra_body=embed_extra_body(),
                **embed_kwargs(),
            )
            spend.add(r.usage)
            data = sorted(r.data or [], key=lambda d: d.index)
            if len(data) != len(batch):
                raise PartialResponse(f"got {len(data)} embeddings for {len(batch)} inputs")
            # Truncate now so we never hold 4096-d float32 for a whole shard in memory.
            return list(fit_dims(np.vstack([_decode(d) for d in data])))

    parts = await asyncio.gather(
        *[one(texts[i : i + s.embed_batch]) for i in range(0, len(texts), s.embed_batch)]
    )
    return np.vstack([v for p in parts for v in p])


class _Throttle:
    """Token bucket: at most `tpm` estimated tokens per rolling minute."""

    def __init__(self, tpm: int) -> None:
        self.tpm, self.window, self.lock = tpm, [], asyncio.Lock()

    async def take(self, tokens: int) -> None:
        while True:
            async with self.lock:
                now = time.monotonic()
                self.window = [(t, n) for t, n in self.window if now - t < 60]
                if sum(n for _, n in self.window) + tokens <= self.tpm:
                    self.window.append((now, tokens))
                    return
            await asyncio.sleep(1)


def save_atomic(path: Path, arr: np.ndarray) -> None:
    """Write then rename, so a concurrent indexer never sees a partial .npy."""
    tmp = path.with_suffix(".npy.tmp")
    with tmp.open("wb") as f:
        np.save(f, arr)
    tmp.replace(path)


def ledger_path() -> Path:
    p = get_settings().results_dir / "embed_spend.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def spent_so_far() -> float:
    p = ledger_path()
    if not p.exists():
        return 0.0
    return sum(json.loads(line).get("cost_usd") or 0.0 for line in p.read_text().splitlines())


async def run_sync(strategy: str, concurrency: int, only: str = "", budget: float = 0.0) -> None:
    s = get_settings()
    budget = budget or s.embed_budget_usd
    client = aembed_client()
    sem, throttle = asyncio.Semaphore(concurrency), _Throttle(s.embed_sync_tpm)
    todo = [p for p in shard_paths(strategy) if not npy_path(strategy, p).exists()]
    if only:
        todo = [p for p in todo if p.name.startswith(only)]
    spent = spent_so_far()
    print(f"{len(todo)} shards to embed; ledger spend so far ${spent:.4f} of ${budget:.2f} budget")
    for i, p in enumerate(todo, 1):
        if spent >= budget:
            print(f"budget reached (${spent:.4f} >= ${budget:.2f}); stopping before {p.name}")
            return
        t0 = time.time()
        spend = Spend()
        texts = [c.embed_text for c in read_shard(p)]
        try:
            mat = await _embed_texts(client, texts, sem, throttle, spend)
        finally:
            # Record spend even when the shard fails: failed shards can still be billed.
            with ledger_path().open("a") as f:
                f.write(
                    json.dumps(
                        {
                            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "shard": p.name,
                            "model": s.embed_model,
                            "requests": spend.requests,
                            "tokens": spend.tokens,
                            "cost_usd": round(spend.cost, 6),
                            "unreported": spend.unreported,
                        }
                    )
                    + "\n"
                )
        spent += spend.cost
        save_atomic(npy_path(strategy, p), _normalize(mat))
        per_m = spend.cost / spend.tokens * 1e6 if spend.tokens else float("nan")
        print(
            f"[{i}/{len(todo)}] {p.name}: {mat.shape} in {time.time() - t0:.0f}s | "
            f"{spend.tokens:,} tok, ${spend.cost:.4f} (${per_m:.4f}/1M), total ${spent:.4f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="source_aware")
    ap.add_argument("--mode", choices=["batch", "sync"], default=None)
    ap.add_argument("--inflight", type=int, default=8, help="batch mode: concurrent batches")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=32, help="sync mode: parallel requests")
    ap.add_argument("--only", default="", help="only shards whose name starts with this")
    ap.add_argument("--budget", type=float, default=0.0, help="USD cap (default from config)")
    args = ap.parse_args()
    s = get_settings()
    if (args.mode or s.embed_mode) == "batch":
        run_batch(args.strategy, args.inflight, args.poll)
    else:
        asyncio.run(run_sync(args.strategy, args.concurrency, args.only, args.budget))


if __name__ == "__main__":
    main()
