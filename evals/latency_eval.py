"""Latency load test against a running server:
    uvicorn es.api.main:app --port 8000          (in another terminal)
    python -m evals.latency_eval --endpoint search --n 100 --concurrency 4
    python -m evals.latency_eval --endpoint ask --n 50 --concurrency 4 --key <api key>

Sends dev questions with a fixed number in flight and reports client-side end-to-end latency
(p50 / p95 / p99), error and rate-limit counts, throughput, and the server's per-stage timings
for /ask. The key comes from --key or the ES_LOADTEST_KEY env var; use a key with a rate limit
high enough for the test. /ask calls are paid (~$0.034 each); /search costs < $0.0001 each.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter

import httpx

from es.config import get_settings
from evals.dataset import load_split


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else float("nan")


async def run(url: str, key: str, endpoint: str, n: int, conc: int, split: str = "dev") -> dict:
    # Use questions that have never been run when measuring /ask: cached embeddings and rerank
    # results would hide real latency. Only timings are recorded; nothing is graded.
    qs = [q.question for q in load_split(split)]
    qs = (qs * (n // len(qs) + 1))[:n]
    sem = asyncio.Semaphore(conc)
    lat, codes, stages = [], Counter(), []
    async with httpx.AsyncClient(
        base_url=url, timeout=180, headers={"Authorization": f"Bearer {key}"}
    ) as c:

        async def one(q: str) -> None:
            async with sem:
                body = {"query": q, "limit": 20} if endpoint == "search" else {"question": q}
                t0 = time.perf_counter()
                try:
                    r = await c.post(f"/{endpoint}", json=body)
                    codes[r.status_code] += 1
                    if r.status_code == 200:
                        lat.append((time.perf_counter() - t0) * 1000)
                        stages.append(r.json().get("timings_ms", {}))
                except httpx.HTTPError as e:
                    codes[type(e).__name__] += 1

        t0 = time.perf_counter()
        await asyncio.gather(*[one(q) for q in qs])
        wall = time.perf_counter() - t0
    out = {
        "endpoint": endpoint,
        "n": n,
        "concurrency": conc,
        "ok": len(lat),
        "status_codes": dict(codes),
        "wall_s": round(wall, 1),
        "throughput_rps": round(len(lat) / wall, 2) if wall else None,
        "p50_ms": round(pct(lat, 0.50)),
        "p95_ms": round(pct(lat, 0.95)),
        "p99_ms": round(pct(lat, 0.99)),
        "max_ms": round(max(lat)) if lat else None,
    }
    keys = sorted({k for st in stages for k in st})
    out["server_stages_p50_p95_ms"] = {
        k: [
            round(pct([st[k] for st in stages if k in st], 0.5)),
            round(pct([st[k] for st in stages if k in st], 0.95)),
        ]
        for k in keys
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default=os.getenv("ES_LOADTEST_KEY", ""))
    ap.add_argument("--endpoint", choices=["search", "ask"], default="search")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--split", default="dev", help="question source (test = never cached)")
    a = ap.parse_args()
    if not a.key:
        raise SystemExit("pass --key or set ES_LOADTEST_KEY (python -m es.api.auth add ...)")
    out = asyncio.run(run(a.url, a.key, a.endpoint, a.n, a.concurrency, a.split))
    out["split"] = a.split
    out["run"] = time.strftime("%Y%m%d-%H%M%S")
    print(json.dumps(out, indent=1))
    with (get_settings().results_dir / "latency_runs.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
