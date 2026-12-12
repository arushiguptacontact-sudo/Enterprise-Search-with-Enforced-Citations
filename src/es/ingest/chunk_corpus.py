"""Chunk the whole corpus in parallel: `python -m es.ingest.chunk_corpus --strategy source_aware`.

One worker per zip slice -> data/chunks/<strategy>/<slice>.jsonl.gz, plus summary.json with
per-source chunk / token counts used to size embedding cost and Qdrant storage.
Re-running skips slices whose shard already exists (use --force to redo).
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from es.config import get_settings
from es.ingest.chunking import chunk_document
from es.ingest.loaders import find_colliding_ids, iter_zip_documents, load_index


def chunks_dir(strategy: str) -> Path:
    return get_settings().data_dir / "chunks" / strategy


def _work(zip_path: str, strategy: str, colliding: frozenset[str], force: bool) -> dict:
    out = chunks_dir(strategy) / (Path(zip_path).stem + ".jsonl.gz")
    stats_path = out.with_suffix("").with_suffix(".stats.json")
    if out.exists() and stats_path.exists() and not force:
        return json.loads(stats_path.read_text())
    index = load_index()
    docs = chunks = tokens = 0
    src = ""
    max_tok = 0
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt", compresslevel=5) as f:
        for doc in iter_zip_documents(Path(zip_path), index, colliding):
            src = doc.source
            docs += 1
            for c in chunk_document(doc, strategy):
                chunks += 1
                tokens += c.n_tokens
                max_tok = max(max_tok, c.n_tokens)
                f.write(c.model_dump_json(exclude_none=True) + "\n")
    tmp.rename(out)
    stats = {
        "zip": Path(zip_path).name,
        "source": src,
        "docs": docs,
        "chunks": chunks,
        "tokens": tokens,
        "max_tokens": max_tok,
    }
    stats_path.write_text(json.dumps(stats))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="source_aware", choices=["source_aware", "baseline"])
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    zips = sorted((get_settings().data_dir / "raw" / "zips").glob("*_slice_*.zip"))
    chunks_dir(args.strategy).mkdir(parents=True, exist_ok=True)
    colliding = find_colliding_ids(zips)
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(_work, str(z), args.strategy, colliding, args.force): z for z in zips}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(
                f"[{i}/{len(zips)}] {r['zip']}: {r['docs']} docs -> {r['chunks']} chunks "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )

    by_src: dict[str, Counter] = {}
    for r in results:
        by_src.setdefault(r["source"], Counter()).update(
            {"docs": r["docs"], "chunks": r["chunks"], "tokens": r["tokens"]}
        )
    total = sum(by_src.values(), Counter())
    summary = {
        "strategy": args.strategy,
        "by_source": {k: dict(v) for k, v in by_src.items()},
        "total": dict(total),
        "max_chunk_tokens": max(r["max_tokens"] for r in results),
    }
    (chunks_dir(args.strategy) / "summary.json").write_text(json.dumps(summary, indent=1))

    print(
        f"\n{'source':13} {'docs':>8} {'chunks':>9} {'chunks/doc':>10} {'tokens':>13} {'tok/chunk':>9}"
    )
    for s, c in sorted(by_src.items()):
        print(
            f"{s:13} {c['docs']:8d} {c['chunks']:9d} {c['chunks'] / c['docs']:10.2f} "
            f"{c['tokens']:13,d} {c['tokens'] / c['chunks']:9.0f}"
        )
    print(
        f"{'TOTAL':13} {total['docs']:8d} {total['chunks']:9d} "
        f"{total['chunks'] / total['docs']:10.2f} {total['tokens']:13,d}"
    )
    print(f"max chunk tokens: {summary['max_chunk_tokens']}  elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
