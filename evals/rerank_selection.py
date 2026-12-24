"""How should reranked chunks be chosen? `python -m evals.rerank_selection` (~$0.60, no Qdrant).

9 of the 17 dev answers with no gold document in context failed because Haiku dropped a
document search had found. This compares, on identical candidate pools:
- how much of each passage Haiku reads (600 characters vs the whole chunk)
- keeping the first K search results no matter what Haiku says

Pools are rebuilt from the saved dense and BM25 lists (evals/retrieval_variants.py) with
Qdrant's RRF formula, and the text comes from the local docstore. `--check` compares the
rebuilt lists with the ones Qdrant returned.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import uuid
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

from es.config import get_settings
from es.ingest.docstore import docstore_path
from es.retrieval import llm_rerank as llm_module
from es.retrieval.llm_rerank import llm_rerank
from es.retrieval.rerank import keep_top
from es.retrieval.search import Hit
from evals.dataset import load_split

POOL, K = 100, 8


def qdrant_rrf(lists: list[list], k: int = 2) -> list[tuple[str, str]]:
    """Reciprocal rank fusion as Qdrant does it: 1 / (k + rank), rank from 0, k = 2."""
    score: dict[str, float] = defaultdict(float)
    doc = {}
    for lst in lists:
        for rank, (pid, did, _) in enumerate(lst):
            score[pid] += 1 / (k + rank)
            doc[pid] = did
    return [(p, doc[p]) for p, _ in sorted(score.items(), key=lambda x: -x[1])]


def key_usage() -> float:
    """Dollars billed to the OpenRouter key so far: the only number that includes retries."""
    s = get_settings()
    r = httpx.get(
        f"{s.openrouter_base_url}/key",
        headers={"Authorization": f"Bearer {s.openrouter_api_key}"},
        timeout=20,
    )
    return float(r.json()["data"]["usage"])


def load_hits(pool: list[tuple[str, str]], con: sqlite3.Connection) -> list[Hit]:
    docs = sorted({d for _, d in pool})
    rows = con.execute(
        f"SELECT chunk_id, doc_id, data_z FROM chunks WHERE doc_id IN ({','.join('?' * len(docs))})",
        docs,
    )
    by_point = {}
    for cid, did, z in rows:
        header, _, text = zlib.decompress(z).decode().partition("\x00")
        payload = {"title": header.splitlines()[0], "chunk_id": cid}
        by_point[str(uuid.uuid5(uuid.NAMESPACE_URL, cid))] = Hit(cid, did, 0.0, payload, text)
    return [by_point[str(p)] for p, _ in pool if str(p) in by_point]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--snippets", default="600,2400")
    a = ap.parse_args()
    s = get_settings()
    raw = pickle.loads((s.cache_dir / "variants_raw_dev.pkl").read_bytes())
    qs = [q for q in load_split("dev") if q.has_gold_docs]

    if a.check:
        same = []
        for q in qs:
            r = raw[q.question_id]
            mine = qdrant_rrf([r["dense"][:50], r["sparse"][:50]])[:50]
            same.append(len({p for p, _ in mine[:8]} & {p for p, _, _ in r["qdrant_rrf"][:8]}) / 8)
        print(f"overlap of the rebuilt top 8 with Qdrant's own: {np.mean(same):.3f}")
        return

    # No automatic retries: a retried call can be billed twice. Failed questions are simply
    # picked up by the next run, because completed ones are cached.
    client = llm_module.chat_client().with_options(max_retries=0, timeout=60)
    llm_module.chat_client = lambda: client
    con = sqlite3.connect(docstore_path())
    pools = {}
    for q in qs:
        r = raw[q.question_id]
        pools[q.question_id] = load_hits(
            qdrant_rrf([r["dense"][:POOL], r["sparse"][:POOL]])[:POOL], con
        )
    gold = {q.question_id: set(q.expected_doc_ids) for q in qs}

    def recall(hits: list[Hit], qid: str) -> float:
        return len({h.doc_id for h in hits} & gold[qid]) / len(gold[qid])

    res = {"search order only": [recall(pools[q.question_id][:K], q.question_id) for q in qs]}
    ceiling = np.mean([recall(pools[q.question_id], q.question_id) for q in qs])
    print(f"{len(qs)} questions; {ceiling:.3f} of gold docs are in the {POOL}-candidate pool")
    for chars in (int(x) for x in a.snippets.split(",")):

        def one(q, chars=chars):
            return llm_rerank(q.question, pools[q.question_id], top_n=16, snippet_chars=chars)

        before = key_usage()
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(one, qs))
        info = [i for _, i in out]
        ms = sorted(i["ms"] for i in info if i["ms"])
        print(
            f"{chars} chars: ${sum(i['cost_usd'] for i in info):.3f}, "
            f"fallbacks {sum(i['fallback'] for i in info)}, "
            f"p50 {ms[len(ms) // 2] / 1000 if ms else 0:.1f} s, "
            f"billed to the key ${key_usage() - before:.3f}",
            flush=True,
        )
        errors = Counter(str(i.get("error"))[:120] for i in info if i["fallback"])
        if sum(errors.values()) > 0.02 * len(qs):
            # A failed call returns plain search order, which would be scored as if Haiku chose it.
            print(f"  NOT SCORED, too many failed calls: {dict(errors)}")
            continue
        for keep in (0, 1, 2, 3):
            res[f"{chars} chars, keep top {keep}"] = [
                recall(keep_top(r, pools[q.question_id], keep, K), q.question_id)
                for q, (r, _) in zip(qs, out, strict=True)
            ]

    base = np.array(res.get("600 chars, keep top 0", res["search order only"]))
    idx = np.random.default_rng(0).integers(0, len(qs), (10000, len(qs)))
    print(f"\n{'setting':26} gold docs in 8 chunks   vs current (95% CI)      better/worse  none")
    for name, v in res.items():
        x = np.array(v)
        d = x - base
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        print(
            f"{name:26} {x.mean():.3f}   {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
            f"   {(d > 0).sum()}/{(d < 0).sum()}   {(x == 0).sum()}"
        )
    path = s.results_dir / "rerank_selection.json"
    path.write_text(
        json.dumps(
            {q.question_id: {n: v[i] for n, v in res.items()} for i, q in enumerate(qs)}, indent=1
        )
    )


if __name__ == "__main__":
    main()
