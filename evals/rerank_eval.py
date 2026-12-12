"""Rerank eval: `python -m evals.rerank_eval --split dev --rerankers local:BAAI/bge-reranker-v2-m3-int8`.

For each question: hybrid top-`--max-n` chunks (one Qdrant call, cached query vector), score
all candidates once per reranker (pairwise scores are cached), then sweep
candidate pool N in {25, 50, 100} x final cutoff k in {5, 8, 10, 20} offline:

    ranked = sort(first N fused candidates, by rerank score) -> docs -> metrics @k

Also reports the pool ceiling (recall of the N fused candidates themselves): a reranker can
only reorder what retrieval found, so ceiling - reranked recall is what's left to gain from
reranking, and 1 - ceiling is what only better candidate generation can fix (ADR 003).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from es.config import get_settings
from es.retrieval.rerank import score
from es.retrieval.search import search
from evals.dataset import load_split
from evals.metrics import context_precision, context_recall, dedupe_docs, mrr
from evals.retrieval_eval import cached_query_vector, config_snapshot, git_sha

NS = (25, 50, 100)
KS = (5, 8, 10, 20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--rerankers", default="local:BAAI/bge-reranker-v2-m3-int8")
    ap.add_argument("--max-n", type=int, default=100)
    a = ap.parse_args()
    s = get_settings()
    qs = [q for q in load_split(a.split) if q.has_gold_docs]
    rerankers = a.rerankers.split(",")
    ns = tuple(n for n in NS if n <= a.max_n)  # only sweep pool sizes actually scored

    # 1. Candidates (shared by all rerankers).
    cands = {}
    for q in qs:
        r = search(
            q.question,
            mode="hybrid",
            limit=a.max_n,
            with_text=True,
            dense_vector=cached_query_vector(q.question),
        )
        cands[q.question_id] = r.hits
    print(f"{len(qs)} questions, {a.max_n} hybrid candidates each", flush=True)

    rows = []
    # Baseline: fused order, no rerank.
    for n in ns:
        for k in KS:
            rec, prec, mr = [], [], []
            for q in qs:
                docs = dedupe_docs([h.doc_id for h in cands[q.question_id][:n]])
                g = set(q.expected_doc_ids)
                rec.append(context_recall(docs, g, k))
                prec.append(context_precision(docs, g, k))
                mr.append(mrr(docs, g))
            rows.append(
                {
                    "reranker": "none",
                    "N": n,
                    "k": k,
                    "recall": statistics.mean(rec),
                    "precision": statistics.mean(prec),
                    "mrr": statistics.mean(mr),
                }
            )
    ceilings = {
        n: statistics.mean(
            context_recall(
                dedupe_docs([h.doc_id for h in cands[q.question_id][:n]]),
                set(q.expected_doc_ids),
                10**6,
            )
            for q in qs
        )
        for n in ns
    }

    timing: dict[str, list[float]] = {}
    for model in rerankers:
        t_model = time.time()
        per_q_scores = {}
        lat = []
        for i, q in enumerate(qs, 1):
            hits = cands[q.question_id]
            sc, st = score(model, q.question, hits)
            per_q_scores[q.question_id] = sc
            if st["scored"]:
                lat.append(st["ms"] / st["scored"] * 50)  # normalized: ms per 50 passages
            if i % 10 == 0:
                print(f"  {model}: {i}/{len(qs)} ({time.time() - t_model:.0f}s)", flush=True)
        timing[model] = lat
        for n in ns:
            for k in KS:
                rec, prec, mr = [], [], []
                for q in qs:
                    hits, sc = cands[q.question_id][:n], per_q_scores[q.question_id][:n]
                    order = sorted(range(len(hits)), key=lambda j: -sc[j])
                    docs = dedupe_docs([hits[j].doc_id for j in order])
                    g = set(q.expected_doc_ids)
                    rec.append(context_recall(docs, g, k))
                    prec.append(context_precision(docs, g, k))
                    mr.append(mrr(docs, g))
                rows.append(
                    {
                        "reranker": model,
                        "N": n,
                        "k": k,
                        "recall": statistics.mean(rec),
                        "precision": statistics.mean(prec),
                        "mrr": statistics.mean(mr),
                    }
                )

    # Report.
    print(
        "\npool ceiling (recall of N fused candidates): "
        + ", ".join(f"N={n}: {c:.3f}" for n, c in ceilings.items())
    )
    for model, lat in timing.items():
        if lat:
            lat.sort()
            print(
                f"{model}: latency per 50 passages p50={statistics.median(lat):.0f} ms "
                f"p95={lat[int(len(lat) * 0.95)]:.0f} ms (CPU / API)"
            )
    print(
        f"\n{'reranker':42} {'N':>4} "
        + " ".join(f"{'R@' + str(k):>7}" for k in KS)
        + f" {'P@8':>7} {'MRR':>7}"
    )
    for model in ["none", *rerankers]:
        for n in ns:
            sel = {r["k"]: r for r in rows if r["reranker"] == model and r["N"] == n}
            print(
                f"{model[:42]:42} {n:4d} "
                + " ".join(f"{sel[k]['recall']:7.3f}" for k in KS)
                + f" {sel[8]['precision']:7.3f} {sel[8]['mrr']:7.3f}"
            )

    out = {
        "run_id": time.strftime("%Y%m%d-%H%M%S"),
        "git_sha": git_sha(),
        "split": a.split,
        "n": len(qs),
        "config": config_snapshot(),
        "ceilings": ceilings,
        "rows": rows,
        "latency_ms_per_50": {m: statistics.median(v) if v else None for m, v in timing.items()},
    }
    with (s.results_dir / "rerank_runs.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
