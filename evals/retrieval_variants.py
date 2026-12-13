"""Offline retrieval variants on dev: `python -m evals.retrieval_variants`.

Fetches raw dense and BM25 top-200 per question once (cached query vectors, so no API cost),
then scores fusion and context-selection variants on the same lists:

- RRF with different k and different dense:BM25 weights
- DBSF (score normalization, mean ± 3 std per list)
- document-first selection: rank documents by their best chunk, then fill the context with
  each top document's best chunk before any second chunks, so one document can't fill every
  slot with near-duplicates

Metric: share of gold docs among the chunks actually sent to the LLM (8 and 16), which is what
the generation eval showed limits answers. Paired bootstrap against the current setup.
"""

from __future__ import annotations

import json
import pickle
from collections import defaultdict

import numpy as np
from qdrant_client import models

from es.config import get_settings
from es.qdrant import get_client
from es.retrieval.search import _search_params, sparse_query
from evals.dataset import load_split
from evals.retrieval_eval import cached_query_vector

DEPTH = 200


def fetch(qs) -> dict:
    s = get_settings()
    path = s.cache_dir / "variants_raw_dev.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    c = get_client()
    raw = {}
    for q in qs:
        out = {}
        for name, query, using, params in (
            ("dense", cached_query_vector(q.question), "dense", _search_params()),
            ("sparse", sparse_query(q.question), "sparse", None),
        ):
            pts = c.query_points(
                s.collection,
                query=query,
                using=using,
                limit=DEPTH,
                search_params=params,
                with_payload=["doc_id"],
            ).points
            out[name] = [(p.id, p.payload["doc_id"], p.score) for p in pts]
        hyb = c.query_points(
            s.collection,
            prefetch=[
                models.Prefetch(
                    query=cached_query_vector(q.question),
                    using="dense",
                    limit=50,
                    params=_search_params(),
                ),
                models.Prefetch(query=sparse_query(q.question), using="sparse", limit=50),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=50,
            with_payload=["doc_id"],
        ).points
        out["qdrant_rrf"] = [(p.id, p.payload["doc_id"], p.score) for p in hyb]
        raw[q.question_id] = out
    path.write_bytes(pickle.dumps(raw))
    return raw


def rrf(lists, weights, k, depth):
    score, doc = defaultdict(float), {}
    for lst, w in zip(lists, weights, strict=True):
        for rank, (pid, did, _) in enumerate(lst[:depth], 1):
            score[pid] += w / (k + rank)
            doc[pid] = did
    return [(p, doc[p], sc) for p, sc in sorted(score.items(), key=lambda x: -x[1])]


def dbsf(lists, weights, depth):
    score, doc = defaultdict(float), {}
    for lst, w in zip(lists, weights, strict=True):
        sc = np.array([x[2] for x in lst[:depth]])
        if len(sc) == 0:
            continue
        lo, hi = sc.mean() - 3 * sc.std(), sc.mean() + 3 * sc.std()
        for (pid, did, raw), _ in zip(lst[:depth], sc, strict=True):
            score[pid] += w * (raw - lo) / ((hi - lo) or 1)
            doc[pid] = did
    return [(p, doc[p], sc) for p, sc in sorted(score.items(), key=lambda x: -x[1])]


def doc_first(ranked, k_chunks):
    """Best chunk of each document in document rank order; second chunks only after."""
    by_doc: dict[str, list] = defaultdict(list)
    order: list[str] = []
    for item in ranked:
        if item[1] not in by_doc:
            order.append(item[1])
        by_doc[item[1]].append(item)
    out, rnd = [], 0
    while len(out) < k_chunks and rnd < 50:
        for d in order:
            if rnd < len(by_doc[d]):
                out.append(by_doc[d][rnd])
                if len(out) == k_chunks:
                    break
        rnd += 1
    return out


def gold_in_context(chunks, gold):
    return len({c[1] for c in chunks} & gold) / len(gold)


def main() -> None:
    qs = [q for q in load_split("dev") if q.has_gold_docs]
    raw = fetch(qs)
    variants = {"current (Qdrant RRF, 50+50)": lambda r: r["qdrant_rrf"]}
    for k in (10, 30, 60):
        for w in (1.0, 1.5, 2.0, 3.0):
            for depth in (50, 100, 200):
                variants[f"RRF k={k} bm25x{w} depth={depth}"] = lambda r, k=k, w=w, d=depth: rrf(
                    [r["dense"], r["sparse"]], [1.0, w], k, d
                )
    for w in (1.0, 1.5, 2.0):
        variants[f"DBSF bm25x{w} depth=100"] = lambda r, w=w: dbsf(
            [r["dense"], r["sparse"]], [1.0, w], 100
        )
    variants["BM25 only"] = lambda r: r["sparse"]

    results = {}
    for name, fn in variants.items():
        ranked = {q.question_id: fn(raw[q.question_id]) for q in qs}
        for sel in ("top", "doc-first"):
            for kc in (8, 16):
                vals = []
                for q in qs:
                    r = ranked[q.question_id]
                    ctx = r[:kc] if sel == "top" else doc_first(r, kc)
                    vals.append(gold_in_context(ctx, set(q.expected_doc_ids)))
                results[(name, sel, kc)] = np.array(vals)

    base8 = results[("current (Qdrant RRF, 50+50)", "top", 8)]
    base16 = results[("current (Qdrant RRF, 50+50)", "top", 16)]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(qs), (10000, len(qs)))

    def ci(x, b):
        d = x - b
        bs = d[idx].mean(1)
        return (
            d.mean(),
            np.percentile(bs, 2.5),
            np.percentile(bs, 97.5),
            int((d > 0).sum()),
            int((d < 0).sum()),
        )

    rows = []
    for (name, sel, kc), v in results.items():
        b = base8 if kc == 8 else base16
        m, lo, hi, up, dn = ci(v, b)
        rows.append(
            {
                "variant": name,
                "selection": sel,
                "chunks": kc,
                "gold_in_ctx": round(v.mean(), 4),
                "diff": round(m, 4),
                "ci": [round(lo, 4), round(hi, 4)],
                "up": up,
                "down": dn,
            }
        )
    for kc in (8, 16):
        print(
            f"\n=== {kc} chunks (current = {(base8 if kc == 8 else base16).mean():.3f}); top 12 by gold-in-context"
        )
        best = sorted([r for r in rows if r["chunks"] == kc], key=lambda r: -r["gold_in_ctx"])[:12]
        for r in best:
            print(
                f"{r['gold_in_ctx']:.3f}  {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] "
                f"up {r['up']:2d} down {r['down']:2d}  {r['selection']:9}  {r['variant']}"
            )
    s = get_settings()
    with (s.results_dir / "retrieval_variants.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"\n{len(variants)} fusion variants x 2 selections x 2 sizes; all rows in results/retrieval_variants.jsonl"
    )


if __name__ == "__main__":
    main()
