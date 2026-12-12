"""Embedding comparison on a fixed candidate pool (ADR 003): `python -m evals.embed_compare`.

Re-embedding 1.45M chunks per variant is expensive, so variants are compared on a pool per
dev question: current dense top-50 + BM25 top-50 + all gold chunks. Every variant ranks the
SAME pool, so differences come only from the embedding:

  qwen-4096-hdr   Qwen3-Embedding-8B, full size, contextual header
  qwen-1024-hdr   ... truncated to 1024 (what the index uses)
  qwen-1024-nohdr ... without the contextual header
  oai-3072-hdr    text-embedding-3-large, full size
  oai-1024-hdr    ... truncated to 1024

Metric: within-pool recall@10 / MRR at doc level. Pool recall is 1.0 by construction (gold is
included), so this measures ranking against hard negatives, not candidate generation.
Embeddings are cached on disk; spend goes to results/embed_spend.jsonl.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential

from es.config import get_settings
from es.ingest.docstore import docstore_path
from es.ingest.embed import TRANSIENT
from es.providers import embed_client
from es.retrieval.search import search
from evals.dataset import load_split
from evals.metrics import context_recall, dedupe_docs, mrr
from evals.retrieval_eval import cached_query_vector

QWEN, OAI = "qwen/qwen3-embedding-8b", "openai/text-embedding-3-large"
PRICE_CAP = {QWEN: 0.02, OAI: 0.14}  # USD per 1M tokens, enforced by OpenRouter routing


def _cache_dir():
    d = get_settings().cache_dir / "embed_compare"
    d.mkdir(parents=True, exist_ok=True)
    return d


def embed_many(model: str, texts: list[str], spend: dict) -> np.ndarray:
    """Full-size, L2-normalized float32 embeddings with a per-text disk cache."""
    d = _cache_dir() / model.replace("/", "__")
    d.mkdir(exist_ok=True)
    keys = [hashlib.sha256(t.encode()).hexdigest()[:32] for t in texts]
    todo = [
        (i, t)
        for i, (k, t) in enumerate(zip(keys, texts, strict=True))
        if not (d / f"{k}.npy").exists()
    ]

    # Shared upstream TPM limits (e.g. OpenAI behind OpenRouter) return brief 429s.
    @retry(
        retry=retry_if_exception_type(TRANSIENT),
        wait=wait_random_exponential(min=1, max=60),
        stop=stop_after_attempt(8),
        reraise=True,
    )
    def call(batch: list[str]):
        return embed_client().embeddings.create(
            model=model,
            input=batch,
            extra_body={
                "provider": {"sort": "price", "max_price": {"prompt": PRICE_CAP[model]}},
                "usage": {"include": True},
            },
        )

    for start in range(0, len(todo), 32):
        part = todo[start : start + 32]
        r = call([t for _, t in part])
        extra = getattr(r.usage, "model_extra", None) or {}
        spend[model] = spend.get(model, 0.0) + float(extra.get("cost") or 0.0)
        for (i, _), e in zip(part, sorted(r.data, key=lambda x: x.index), strict=True):
            np.save(d / f"{keys[i]}.npy", np.asarray(e.embedding, dtype=np.float32))
    m = np.vstack([np.load(d / f"{k}.npy") for k in keys])
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def trunc(m: np.ndarray, dims: int) -> np.ndarray:
    m = m[:, :dims]
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def load_chunks(chunk_ids: list[str]) -> dict[str, tuple[str, str, str]]:
    """chunk_id -> (doc_id, header, text) straight from the docstore."""
    import sqlite3
    import zlib

    con = sqlite3.connect(docstore_path())
    out = {}
    for i in range(0, len(chunk_ids), 500):
        part = chunk_ids[i : i + 500]
        q = f"SELECT chunk_id, doc_id, data_z FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})"
        for cid, did, z in con.execute(q, part):
            header, _, text = zlib.decompress(z).decode().partition("\x00")
            out[cid] = (did, header, text)
    return out


def gold_chunk_ids(doc_ids: list[str]) -> list[str]:
    import sqlite3

    con = sqlite3.connect(docstore_path())
    q = f"SELECT chunk_id FROM chunks WHERE doc_id IN ({','.join('?' * len(doc_ids))})"
    return [r[0] for r in con.execute(q, doc_ids)]


def main() -> None:
    s = get_settings()
    qs = [q for q in load_split("dev") if q.has_gold_docs]
    t0 = time.time()

    # 1. Build pools from the live index.
    pools: dict[str, list[str]] = {}
    for q in qs:
        dense = search(
            q.question, mode="dense", limit=50, dense_vector=cached_query_vector(q.question)
        )
        sparse = search(q.question, mode="sparse", limit=50)
        ids = [h.chunk_id for h in dense.hits + sparse.hits] + gold_chunk_ids(q.expected_doc_ids)
        pools[q.question_id] = list(dict.fromkeys(ids))
    all_ids = sorted({c for p in pools.values() for c in p})
    chunks = load_chunks(all_ids)
    print(
        f"{len(qs)} questions, {len(all_ids):,} unique pool chunks "
        f"(avg pool {np.mean([len(p) for p in pools.values()]):.0f})",
        flush=True,
    )

    with_hdr = [f"{chunks[c][1]}\n\n{chunks[c][2]}" for c in all_ids]
    no_hdr = [chunks[c][2] for c in all_ids]
    row = {c: i for i, c in enumerate(all_ids)}

    # 2. Embed pool + queries per model (cached).
    spend: dict[str, float] = {}
    qwen_hdr = embed_many(QWEN, with_hdr, spend)
    qwen_nohdr = embed_many(QWEN, no_hdr, spend)
    oai_hdr = embed_many(OAI, with_hdr, spend)
    instr = f"Instruct: {s.embed_query_instruction}\nQuery: "
    q_qwen = embed_many(QWEN, [instr + q.question for q in qs], spend)
    q_oai = embed_many(OAI, [q.question for q in qs], spend)

    variants = {
        "qwen-4096-hdr": (q_qwen, qwen_hdr),
        "qwen-1024-hdr": (trunc(q_qwen, 1024), trunc(qwen_hdr, 1024)),
        "qwen-1024-nohdr": (trunc(q_qwen, 1024), trunc(qwen_nohdr, 1024)),
        "oai-3072-hdr": (q_oai, oai_hdr),
        "oai-1024-hdr": (trunc(q_oai, 1024), trunc(oai_hdr, 1024)),
    }

    # 3. Rank each pool with each variant.
    results = {}
    for name, (qm, cm) in variants.items():
        rec, mr, sem = [], [], []
        for qi, q in enumerate(qs):
            ids = pools[q.question_id]
            sims = cm[[row[c] for c in ids]] @ qm[qi]
            ranked = dedupe_docs([chunks[ids[j]][0] for j in np.argsort(-sims)])
            gold = set(q.expected_doc_ids)
            r = context_recall(ranked, gold, 10)
            rec.append(r)
            mr.append(mrr(ranked, gold))
            if q.question_type == "semantic":
                sem.append(r)
        results[name] = {
            "recall@10": round(float(np.mean(rec)), 4),
            "mrr": round(float(np.mean(mr)), 4),
            "semantic_recall@10": round(float(np.mean(sem)), 4),
        }
        print(
            f"{name:16} recall@10={results[name]['recall@10']:.3f}  mrr={results[name]['mrr']:.3f}"
            f"  semantic={results[name]['semantic_recall@10']:.3f}",
            flush=True,
        )

    # 4. Record.
    with (s.results_dir / "embed_spend.jsonl").open("a") as f:
        for m, c in spend.items():
            f.write(
                json.dumps(
                    {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "shard": "embed_compare",
                        "model": m,
                        "cost_usd": round(c, 6),
                        "tokens": None,
                        "requests": None,
                        "unreported": None,
                    }
                )
                + "\n"
            )
    out = {
        "run": time.strftime("%Y%m%d-%H%M%S"),
        "split": "dev",
        "n": len(qs),
        "pool_chunks": len(all_ids),
        "results": results,
        "spend_usd": spend,
    }
    with (s.results_dir / "embed_compare_runs.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    print(
        f"spend: {json.dumps({k: round(v, 4) for k, v in spend.items()})}  "
        f"elapsed {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
