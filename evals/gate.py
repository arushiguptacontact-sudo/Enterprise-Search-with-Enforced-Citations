"""Regression gate on the smoke split: `python -m evals.gate [--update-baseline] [--with-answers]`.

Measures the served retrieval path on the 50 smoke questions (a subset of dev):
- hybrid_recall@10 / hybrid_mrr: fused dense + BM25, before reranking
- context_gold: share of gold docs among the chunks the answer model would get after
  rewording and Haiku reranking (rerank responses are cached for dev questions, so this is ~free)
With --with-answers it also runs the full answer pipeline + judge (paid, ~$2.50).

Compares against evals/baselines/smoke.json and exits 1 if any metric drops by more than its
tolerance: --max-drop (default 0.02) for the deterministic search metrics, and a wider band
for metrics that go through an LLM. Re-running the identical config moved context_gold by
3.7 points: Haiku's ranking varies between calls, so a 2-point limit would fail at random. --update-baseline writes the current numbers instead.
Needs the index (local Qdrant or ES_QDRANT_URL), so CI can only run it once Qdrant is hosted.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from es.config import get_settings
from es.retrieval.rerank import rerank_hits
from es.retrieval.rewrite import rewrite
from es.retrieval.search import search
from evals.dataset import load_split
from evals.metrics import context_recall, dedupe_docs, mrr
from evals.retrieval_eval import cached_query_vector, git_sha

BASELINE = Path(__file__).parent / "baselines" / "smoke.json"


def retrieval_metrics() -> dict:
    s = get_settings()
    qs = [q for q in load_split("smoke") if q.has_gold_docs]
    rec, mr, ctx, fallbacks = [], [], [], 0
    for q in qs:
        g = set(q.expected_doc_ids)
        vec = cached_query_vector(q.question)
        fused = search(q.question, mode="hybrid", limit=50, dense_vector=vec)
        # Rank fusion gives equal scores to results at the same rank in the two lists, and Qdrant
        # returns ties in any order. That alone moved MRR by 3.4 points between identical runs,
        # so ties are broken by chunk id here.
        ordered = sorted(fused.hits, key=lambda h: (-h.score, h.chunk_id))
        docs = dedupe_docs([h.doc_id for h in ordered])
        rec.append(context_recall(docs, g, 10))
        mr.append(mrr(docs, g))
        pool = search(
            q.question,
            mode="hybrid",
            limit=s.rerank_pool,
            with_text=True,
            dense_vector=vec,
            rewording=rewrite(q.question) if s.rewrite_queries else None,
        )
        top, info = rerank_hits(q.question, pool.hits, top_n=s.rerank_top_n)
        fallbacks += bool(info.get("fallback"))
        ctx.append(len({h.doc_id for h in top} & g) / len(g))
    return {
        "n": len(qs),
        "hybrid_recall@10": round(statistics.mean(rec), 4),
        "hybrid_mrr": round(statistics.mean(mr), 4),
        "context_gold": round(statistics.mean(ctx), 4),
        "rerank_fallbacks": fallbacks,
    }


def answer_metrics() -> dict:
    from es.pipeline import ask
    from evals.generation_eval import judge, score_row

    rows = []
    for q in load_split("smoke"):
        res = ask(q.question, dense_vector=cached_query_vector(q.question)).to_dict()
        grade, _ = judge(q, res["answer"])
        rows.append(score_row(q, res, grade))
    ans = [r for r in rows if r["type"] != "info_not_found"]
    return {
        "answer_correct": round(statistics.mean(r["correct"] for r in ans), 4),
        "answer_contradiction": round(statistics.mean(r["contradictions"] > 0 for r in ans), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--with-answers", action="store_true", help="paid: ~$2.50")
    ap.add_argument("--max-drop", type=float, default=0.02)
    a = ap.parse_args()
    cur = retrieval_metrics()
    if a.with_answers:
        cur.update(answer_metrics())
    cur["git_sha"] = git_sha()
    if a.update_baseline:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(cur, indent=1) + "\n")
        print(f"baseline written to {BASELINE}:\n{json.dumps(cur, indent=1)}")
        return
    if not BASELINE.exists():
        sys.exit(f"no baseline at {BASELINE}; run with --update-baseline first")
    base = json.loads(BASELINE.read_text())
    lower_is_better = {"answer_contradiction", "rerank_fallbacks"}
    # LLM-dependent metrics get a band above measured run-to-run noise (provisional: one
    # identical re-run moved context_gold by 0.037 on 45 questions).
    tolerance = {"context_gold": 0.06, "answer_correct": 0.08, "answer_contradiction": 0.08}
    failed = []
    for k, v in cur.items():
        if k in ("n", "git_sha") or k not in base:
            continue
        delta = v - base[k]
        tol = tolerance.get(k, a.max_drop)
        worse = delta > tol if k in lower_is_better else -delta > tol
        flag = "FAIL" if worse else "ok"
        print(f"{flag:4} {k:22} baseline {base[k]:.4f}  now {v:.4f}  ({delta:+.4f}, tol {tol})")
        if worse:
            failed.append(k)
    if failed:
        sys.exit(f"regression gate FAILED on: {', '.join(failed)}")
    print("regression gate passed")


if __name__ == "__main__":
    main()
