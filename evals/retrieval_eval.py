"""Retrieval eval: `python -m evals.retrieval_eval --split dev --modes dense,sparse,hybrid`.

For each question with gold docs, retrieve `--candidates` chunks, collapse to documents and
score context recall / precision @k, MRR and hit@k. Questions without gold docs
(high_level, info_not_found) are skipped here; they are covered by the generation eval.

Writes results/retrieval_<run_id>.jsonl (per question) and appends a summary row, with
config snapshot and git SHA, to results/retrieval_runs.jsonl so every number is reproducible.
Query embeddings are cached in .cache/query_emb so re-runs and mode sweeps cost nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import time
from collections import defaultdict

from es.config import get_settings
from es.ingest.embed import embed_query
from es.retrieval.search import search
from evals.dataset import load_split
from evals.metrics import context_precision, context_recall, hit_at, mrr

KS = (5, 10, 20)


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001 - no commits yet
        return "uncommitted"


def config_snapshot() -> dict:
    s = get_settings()
    keys = [
        "collection",
        "chunker",
        "embed_model",
        "embed_dims",
        "hnsw_m",
        "hnsw_ef_construct",
        "hnsw_ef",
        "quantization",
        "fusion",
        "prefetch_k",
        "sparse_model",
    ]
    return {k: getattr(s, k) for k in keys}


def cached_query_vector(q: str) -> list[float]:
    s = get_settings()
    d = s.cache_dir / "query_emb" / f"{s.embed_model.replace('/', '__')}-{s.embed_dims}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / (hashlib.sha256(q.encode()).hexdigest()[:24] + ".json")
    if f.exists():
        return json.loads(f.read_text())
    v = embed_query(q)
    f.write_text(json.dumps(v))
    return v


def run(split: str, modes: list[str], candidates: int, groups: list[str] | None) -> list[dict]:
    s = get_settings()
    qs = [q for q in load_split(split) if q.has_gold_docs]
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = s.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for mode in modes:
        rows = []
        for q in qs:
            vec = cached_query_vector(q.question) if mode != "sparse" else None
            t0 = time.perf_counter()
            res = search(q.question, mode=mode, limit=candidates, groups=groups, dense_vector=vec)
            ms = (time.perf_counter() - t0) * 1000
            ranked = res.doc_ids()
            gold = set(q.expected_doc_ids)
            row = {
                "question_id": q.question_id,
                "type": q.question_type,
                "mode": mode,
                "n_gold": len(gold),
                "latency_ms": ms,
                "mrr": mrr(ranked, gold),
                "retrieved": ranked[:20],
                **{f"recall@{k}": context_recall(ranked, gold, k) for k in KS},
                **{f"precision@{k}": context_precision(ranked, gold, k) for k in KS},
                **{f"hit@{k}": hit_at(ranked, gold, k) for k in KS},
            }
            rows.append(row)
        path = out_dir / f"retrieval_{run_id}_{mode}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows))
        summaries.append(summarize(rows, mode, split, run_id, candidates))
    with (out_dir / "retrieval_runs.jsonl").open("a") as f:
        for sm in summaries:
            f.write(json.dumps(sm) + "\n")
    return summaries


def _mean(xs: list[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def summarize(rows: list[dict], mode: str, split: str, run_id: str, candidates: int) -> dict:
    metrics = [k for k in rows[0] if "@" in k] + ["mrr"]
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    lat = [r["latency_ms"] for r in rows]
    return {
        "run_id": run_id,
        "git_sha": git_sha(),
        "split": split,
        "mode": mode,
        "n": len(rows),
        "candidates": candidates,
        "config": config_snapshot(),
        **{m: round(_mean([r[m] for r in rows]), 4) for m in metrics},
        "recall@10_by_type": {
            t: round(_mean([r["recall@10"] for r in rs]), 3) for t, rs in sorted(by_type.items())
        },
        "latency_p50_ms": round(statistics.median(lat), 1),
        "latency_p95_ms": round(_pct(lat, 0.95), 1),
    }


def print_table(summaries: list[dict]) -> None:
    cols = [
        "recall@5",
        "recall@10",
        "recall@20",
        "precision@10",
        "mrr",
        "hit@10",
        "latency_p50_ms",
        "latency_p95_ms",
    ]
    print(f"\n{'mode':8} {'n':>4} " + " ".join(f"{c:>14}" for c in cols))
    for sm in summaries:
        print(f"{sm['mode']:8} {sm['n']:4d} " + " ".join(f"{sm[c]:14.3f}" for c in cols))
    print("\nrecall@10 by question type:")
    types = sorted(summaries[0]["recall@10_by_type"])
    print(f"{'mode':8} " + " ".join(f"{t[:12]:>12}" for t in types))
    for sm in summaries:
        print(f"{sm['mode']:8} " + " ".join(f"{sm['recall@10_by_type'][t]:12.3f}" for t in types))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "smoke", "all"])
    ap.add_argument("--modes", default="dense,sparse,hybrid")
    ap.add_argument("--candidates", type=int, default=50, help="chunks retrieved per query")
    ap.add_argument("--groups", default="", help="comma-separated ACL groups (default admin)")
    a = ap.parse_args()
    groups = a.groups.split(",") if a.groups else None
    print_table(run(a.split, a.modes.split(","), a.candidates, groups))
    print(
        f"\nper-question rows in {get_settings().results_dir}/; summary appended to retrieval_runs.jsonl"
    )


if __name__ == "__main__":
    main()
