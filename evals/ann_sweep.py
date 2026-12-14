"""ANN accuracy vs speed on the full index: `python -m evals.ann_sweep`.

Ground truth per dev question = exact dense top-50 (brute force over the float16 originals,
quantization ignored). Each setting is scored on recall@50 against that list, plus the
document-level gold recall@10 it produces, plus latency. Query vectors are cached, so no API
cost. Index-build parameters (m, ef_construct) would need a full re-index and are not swept.
"""

from __future__ import annotations

import json
import statistics
import time

import numpy as np
from qdrant_client import models

from es.config import get_settings
from es.qdrant import get_client
from evals.dataset import load_split
from evals.metrics import context_recall, dedupe_docs
from evals.retrieval_eval import cached_query_vector

K = 50


def main() -> None:
    s = get_settings()
    c = get_client()
    qs = [q for q in load_split("dev") if q.has_gold_docs]
    vecs = {q.question_id: cached_query_vector(q.question) for q in qs}

    def query(v, params):
        t0 = time.perf_counter()
        pts = c.query_points(
            s.collection,
            query=v,
            using="dense",
            limit=K,
            search_params=params,
            with_payload=["doc_id"],
        ).points
        return [(p.id, p.payload["doc_id"]) for p in pts], (time.perf_counter() - t0) * 1000

    exact_params = models.SearchParams(
        exact=True, quantization=models.QuantizationSearchParams(ignore=True)
    )
    truth, exact_lat = {}, []
    for i, q in enumerate(qs, 1):
        res, ms = query(vecs[q.question_id], exact_params)
        truth[q.question_id] = res
        exact_lat.append(ms)
        if i % 20 == 0:
            print(f"  exact {i}/{len(qs)}", flush=True)

    settings = [("exact (brute force, float16)", exact_params)]
    for ef in (32, 64, 128, 256, 512):
        settings.append(
            (
                f"hnsw_ef={ef}, no quantization",
                models.SearchParams(
                    hnsw_ef=ef, quantization=models.QuantizationSearchParams(ignore=True)
                ),
            )
        )
        for ov in (1.0, 2.0, 4.0):
            settings.append(
                (
                    f"hnsw_ef={ef}, int8 + rescore x{ov:g}",
                    models.SearchParams(
                        hnsw_ef=ef,
                        quantization=models.QuantizationSearchParams(rescore=True, oversampling=ov),
                    ),
                )
            )
    settings.append(
        (
            "hnsw_ef=128, int8 no rescore",
            models.SearchParams(
                hnsw_ef=128, quantization=models.QuantizationSearchParams(rescore=False)
            ),
        )
    )

    rows = []
    for name, params in settings:
        rec50, gold10, lat = [], [], []
        if name.startswith("exact"):
            lat = exact_lat
            for q in qs:
                rec50.append(1.0)
                gold10.append(
                    context_recall(
                        dedupe_docs([d for _, d in truth[q.question_id]]),
                        set(q.expected_doc_ids),
                        10,
                    )
                )
        else:
            for _ in range(2):  # warm-up pass, discarded
                query(vecs[qs[0].question_id], params)
            for q in qs:
                res, ms = query(vecs[q.question_id], params)
                lat.append(ms)
                t = {pid for pid, _ in truth[q.question_id]}
                rec50.append(len(t & {pid for pid, _ in res}) / len(t))
                gold10.append(
                    context_recall(dedupe_docs([d for _, d in res]), set(q.expected_doc_ids), 10)
                )
        lat.sort()
        rows.append(
            {
                "setting": name,
                "recall_vs_exact@50": round(float(np.mean(rec50)), 4),
                "gold_recall@10": round(float(np.mean(gold10)), 4),
                "p50_ms": round(statistics.median(lat), 1),
                "p95_ms": round(lat[int(len(lat) * 0.95)], 1),
            }
        )
        r = rows[-1]
        print(
            f"{name:34} recall_vs_exact@50 {r['recall_vs_exact@50']:.3f}  gold@10 "
            f"{r['gold_recall@10']:.3f}  p50 {r['p50_ms']:7.1f} ms  p95 {r['p95_ms']:7.1f} ms",
            flush=True,
        )
    (s.results_dir / "ann_sweep.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
