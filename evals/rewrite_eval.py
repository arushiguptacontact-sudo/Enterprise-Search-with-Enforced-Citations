"""Do reworded questions find documents the original misses? `python -m evals.rewrite_eval`

For each dev question, searches the original wording and three rewordings (es.retrieval.rewrite)
with dense and BM25, then measures the share of gold documents in the 100-candidate pool for
several ways of combining them. `--rerank NAME,...` then runs Haiku on chosen pools and reports
the share that reaches Claude, which is what matters (~$0.28 per pool).
"""

from __future__ import annotations

import argparse
import pickle
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from es.config import get_settings
from es.ingest.docstore import docstore_path
from es.ingest.embed import fit_dims
from es.providers import embed_client, model_id
from es.qdrant import get_client
from es.retrieval import llm_rerank as llm_module
from es.retrieval.rerank import keep_top
from es.retrieval.rewrite import FIELDS, rewrite
from es.retrieval.search import _search_params, sparse_query
from evals.dataset import load_split
from evals.rerank_selection import key_usage, load_hits
from evals.retrieval_eval import cached_query_vector

DEPTH, POOL, K = 100, 100, 8

# name -> weight of each wording: original, keywords, rephrased, passage
MIXES = {
    "original": (1, 0, 0, 0),
    "+ keywords": (1, 1, 0, 0),
    "+ rephrased": (1, 0, 1, 0),
    "+ passage": (1, 0, 0, 1),
    "all equal": (1, 1, 1, 1),
    "all, original x2": (2, 1, 1, 1),
    "all, original x3": (3, 1, 1, 1),
    "rewordings only": (0, 1, 1, 1),
}


def fetch(q) -> dict:
    s, c = get_settings(), get_client()
    words = rewrite(q.question)
    out = {"failed": words is None}
    texts = {"original": q.question, **(words or {})}
    for name, text in texts.items():
        if name == "passage":  # an imagined document: embedded without the query instruction
            r = embed_client().embeddings.create(
                model=model_id(s.embed_model), input=[text], timeout=30
            )
            vec = fit_dims(np.array([r.data[0].embedding], dtype=np.float32))[0].tolist()
        else:
            vec = cached_query_vector(text)
        for kind, query, params in (
            ("dense", vec, _search_params()),
            ("sparse", sparse_query(text), None),
        ):
            pts = c.query_points(
                s.collection,
                query=query,
                using=kind,
                limit=DEPTH,
                search_params=params,
                with_payload=["doc_id"],
            ).points
            out[name, kind] = [(str(p.id), p.payload["doc_id"]) for p in pts]
    return out


def pool(raw: dict, weights: tuple) -> list[tuple[str, str]]:
    """Qdrant's RRF (k = 2, rank from 0), with a weight per wording."""
    score: dict[str, float] = defaultdict(float)
    doc = {}
    for name, w in zip(("original", *FIELDS), weights, strict=True):
        for kind in ("dense", "sparse"):
            for rank, (pid, did) in enumerate(raw.get((name, kind), []) if w else []):
                score[pid] += w / (2 + rank)
                doc[pid] = did
    return [(p, doc[p]) for p, _ in sorted(score.items(), key=lambda x: -x[1])][:POOL]


def compare(base: np.ndarray, x: np.ndarray) -> str:
    d = x - base
    idx = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return (
        f"{x.mean():.3f}  {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  "
        f"better/worse {(d > 0).sum()}/{(d < 0).sum()}  none {(x == 0).sum()}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", default="")
    a = ap.parse_args()
    s = get_settings()
    client = llm_module.chat_client().with_options(max_retries=0, timeout=60)
    llm_module.chat_client = lambda: client
    qs = [q for q in load_split("dev") if q.has_gold_docs]
    path = s.cache_dir / "rewrite_raw_dev.pkl"
    start = key_usage()
    if path.exists():
        raw = pickle.loads(path.read_bytes())
    else:
        fetch(qs[0])  # load the BM25 model once, before the threads start
        with ThreadPoolExecutor(6) as ex:
            raw = dict(zip([q.question_id for q in qs], ex.map(fetch, qs), strict=True))
        path.write_bytes(pickle.dumps(raw))
    print(f"{len(qs)} questions, rewording failed for {sum(r['failed'] for r in raw.values())}")
    gold = [set(q.expected_doc_ids) for q in qs]

    def share(docs, g) -> float:
        return len(set(docs) & g) / len(g)

    print("\nshare of gold docs in the 100-candidate pool (diff vs original, 95% CI)")
    base = None
    for name, w in MIXES.items():
        pools = [pool(raw[q.question_id], w) for q in qs]
        x = np.array([share([d for _, d in p], g) for p, g in zip(pools, gold, strict=True)])
        base = x if base is None else base
        print(f"  {name:18} {compare(base, x)}")

    if a.rerank:
        print("\nafter reranking: share of gold docs in the 8 chunks chosen for Claude")
        con = sqlite3.connect(docstore_path())
        base = None
        for name in a.rerank.split(";"):
            hits = [load_hits(pool(raw[q.question_id], MIXES[name]), con) for q in qs]
            with ThreadPoolExecutor(6) as ex:
                out = list(
                    ex.map(
                        lambda qh: llm_module.llm_rerank(qh[0].question, qh[1]),
                        zip(qs, hits, strict=True),
                    )
                )
            failed = sum(i["fallback"] for _, i in out)
            if failed > 2:
                errors = {i.get("error") for _, i in out if i["fallback"]}
                print(f"  {name}: NOT SCORED, {failed} calls failed: {errors}")
                continue
            chosen = [
                keep_top(r, h, s.rerank_keep_top, K) for (r, _), h in zip(out, hits, strict=True)
            ]
            x = np.array(
                [share([h.doc_id for h in c], g) for c, g in zip(chosen, gold, strict=True)]
            )
            base = x if base is None else base
            print(f"  {name:18} {compare(base, x)}", flush=True)
            np.save(s.results_dir / f"rewrite_{name.replace(' ', '_')}.npy", x)
    print(f"\nbilled to the key: ${key_usage() - start:.3f}")


if __name__ == "__main__":
    main()
