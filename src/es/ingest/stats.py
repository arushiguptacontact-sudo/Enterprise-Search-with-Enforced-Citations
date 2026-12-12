"""Corpus statistics: `python -m es.ingest.stats [--sources slack,gmail] [--samples 1]`.

Prints per-source doc counts, token-length percentiles, parse health (empty bodies, missing
dates, Slack/email message counts) and a sample document per source.
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict

import tiktoken

from es.ingest.loaders import iter_documents

ENC = tiktoken.get_encoding("cl100k_base")  # close enough to text-embedding-3 tokenization


def pct(values: list[int], p: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="", help="comma-separated subset")
    ap.add_argument("--samples", type=int, default=0, help="print N sample docs per source")
    args = ap.parse_args()
    sources = set(args.sources.split(",")) if args.sources else None

    tokens: dict[str, list[int]] = defaultdict(list)
    msgs: dict[str, list[int]] = defaultdict(list)
    empty: dict[str, int] = defaultdict(int)
    no_ts: dict[str, int] = defaultdict(int)
    containers: dict[str, set[str]] = defaultdict(set)
    samples: dict[str, list] = defaultdict(list)

    for doc in iter_documents(sources=sources):
        s = doc.source
        tokens[s].append(len(ENC.encode(doc.text, disallowed_special=())))
        if doc.messages:
            msgs[s].append(len(doc.messages))
        if not doc.text.strip():
            empty[s] += 1
        if doc.ts is None:
            no_ts[s] += 1
        if doc.container:
            containers[s].add(doc.container)
        if len(samples[s]) < args.samples:
            samples[s].append(doc)

    hdr = f"{'source':13} {'docs':>7} {'tok p50':>8} {'p95':>6} {'max':>6} {'total tok':>11} {'msgs p50':>8} {'empty':>5} {'no_ts':>6} {'groups':>6}"
    print(hdr)
    print("-" * len(hdr))
    grand = 0
    for s in sorted(tokens):
        t = tokens[s]
        grand += sum(t)
        m = statistics.median(msgs[s]) if msgs[s] else 0
        print(
            f"{s:13} {len(t):7d} {pct(t, 0.5):8d} {pct(t, 0.95):6d} {max(t):6d} {sum(t):11,d} "
            f"{m:8.0f} {empty[s]:5d} {no_ts[s]:6d} {len(containers[s]):6d}"
        )
    print(f"\ntotal tokens in loaded docs: {grand:,}")

    for s, docs in samples.items():
        for d in docs:
            print(f"\n===== {s} | {d.doc_id} | {d.title}")
            print(f"path={d.path} container={d.container} ts={d.ts} key={d.key} acl={d.acl_groups}")
            if d.messages:
                print(
                    f"{len(d.messages)} messages; first: {d.messages[0].author}: {d.messages[0].text[:150]!r}"
                )
            print(d.text[:400])


if __name__ == "__main__":
    main()
