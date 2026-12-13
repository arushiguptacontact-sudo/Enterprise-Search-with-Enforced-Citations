"""LLM rerank eval on dev: `python -m evals.llm_rerank_eval --pool 100 --budget 1`.

Same metric as ADR 005/006: share of gold docs among the chunks sent to the answer model
(8 and 16), paired against the current setup (hybrid RRF, no rerank) on the same questions.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from es.config import get_settings
from es.retrieval.llm_rerank import llm_rerank
from es.retrieval.search import search
from evals.dataset import load_split
from evals.retrieval_eval import cached_query_vector


def gold_in(hits, gold):
    return len({h.doc_id for h in hits} & gold) / len(gold)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--snippet", type=int, default=600)
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    ap.add_argument("--budget", type=float, default=1.0)
    a = ap.parse_args()
    qs = [q for q in load_split("dev") if q.has_gold_docs]
    spent, lat, fallbacks = 0.0, [], 0
    base = {8: [], 16: []}
    new = {8: [], 16: []}
    pool_rec = []
    by_type: dict[str, list] = {}
    for i, q in enumerate(qs, 1):
        if spent >= a.budget:
            print(f"budget reached (${spent:.3f}) after {i - 1} questions")
            qs = qs[: i - 1]
            break
        g = set(q.expected_doc_ids)
        vec = cached_query_vector(q.question)
        cur = search(q.question, mode="hybrid", limit=50, dense_vector=vec).hits
        pool = search(
            q.question, mode="hybrid", limit=a.pool, with_text=True, dense_vector=vec
        ).hits
        ranked, info = llm_rerank(
            q.question, pool, top_n=16, model=a.model, snippet_chars=a.snippet
        )
        spent += info.get("cost_usd", 0.0)
        fallbacks += info.get("fallback", False)
        if not info.get("cached") and info.get("ms"):
            lat.append(info["ms"])
        pool_rec.append(gold_in(pool, g))
        for k in (8, 16):
            base[k].append(gold_in(cur[:k], g))
            new[k].append(gold_in(ranked[:k], g))
        by_type.setdefault(q.question_type, []).append((base[8][-1], new[8][-1]))
        if i % 10 == 0:
            print(f"  {i}/{len(qs)} spent ${spent:.3f}", flush=True)

    rng = np.random.default_rng(0)
    n = len(base[8])
    idx = rng.integers(0, n, (10000, n))
    print(f"\n{n} dev questions | pool={a.pool} snippet={a.snippet} model={a.model}")
    print(f"pool ceiling (gold docs anywhere in pool): {np.mean(pool_rec):.3f}")
    out = {
        "run": time.strftime("%Y%m%d-%H%M%S"),
        "pool": a.pool,
        "snippet": a.snippet,
        "model": a.model,
        "n": n,
        "spent_usd": round(spent, 4),
        "fallbacks": fallbacks,
    }
    for k in (8, 16):
        b, x = np.array(base[k]), np.array(new[k])
        d = x - b
        bs = d[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(
            f"{k:2d} chunks: current {b.mean():.3f} -> LLM rerank {x.mean():.3f}  "
            f"{d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  better {int((d > 0).sum())} worse {int((d < 0).sum())}"
        )
        out[f"k{k}"] = {
            "current": round(b.mean(), 4),
            "rerank": round(x.mean(), 4),
            "diff": round(d.mean(), 4),
            "ci": [round(lo, 4), round(hi, 4)],
        }
    print("8 chunks by type (current -> rerank):")
    for t, v in sorted(by_type.items()):
        print(
            f"  {t:26} n={len(v):2}  {np.mean([a for a, _ in v]):.2f} -> {np.mean([b for _, b in v]):.2f}"
        )
    if lat:
        lat.sort()
        out["latency_ms_p50"] = round(statistics.median(lat))
        out["latency_ms_p95"] = round(lat[int(len(lat) * 0.95)])
        print(
            f"rerank latency p50 {out['latency_ms_p50']} ms, p95 {out['latency_ms_p95']} ms | "
            f"cost ${spent:.3f} (${spent / max(1, len(lat)):.4f}/question) | fallbacks {fallbacks}"
        )
    with (get_settings().results_dir / "llm_rerank_runs.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
