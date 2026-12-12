"""Phase 1 exit check: `python -m evals.verify_corpus`.

1. Every document in every slice parses without error.
2. Every gold doc id in questions.jsonl resolves to a parsed Document.
3. Parsed doc count matches uuid_index.json per source (aliased id collisions excluded).
4. No duplicate doc ids remain.
Exits non-zero on any failure.
"""

from __future__ import annotations

import sys
from collections import Counter

from es.ingest.loaders import iter_documents, load_index
from evals.dataset import gold_doc_ids, load_all


def main() -> int:
    index = load_index()
    gold = gold_doc_ids(load_all())
    parsed: Counter[str] = Counter()
    found_gold: set[str] = set()
    empty: list[str] = []
    seen: set[str] = set()
    dupes = 0

    aliases: list[str] = []
    for doc in iter_documents():
        if "alias_of" in doc.metadata:
            aliases.append(f"{doc.doc_id} ({doc.metadata['slug'][:50]})")
        else:
            parsed[doc.source] += 1
        if doc.doc_id in seen:
            dupes += 1
        seen.add(doc.doc_id)
        if doc.doc_id in gold:
            found_gold.add(doc.doc_id)
            if not doc.text.strip():
                empty.append(doc.doc_id)

    expected = Counter(p.split("/", 1)[0] for p in index.values())
    ok = True
    print(f"{'source':13} {'parsed':>8} {'index':>8}")
    for s in sorted(expected):
        flag = "" if parsed[s] == expected[s] else "  <-- mismatch"
        ok &= not flag
        print(f"{s:13} {parsed[s]:8d} {expected[s]:8d}{flag}")

    missing = gold - found_gold
    print(f"\ngold docs: {len(found_gold)}/{len(gold)} resolved; empty gold bodies: {len(empty)}")
    print(f"duplicate doc ids after aliasing: {dupes}")
    ok &= dupes == 0
    print(f"aliased id collisions in the release: {len(aliases)}")
    for a in aliases:
        print("  ", a)
    if missing:
        ok = False
        print("missing gold (first 10):", sorted(missing)[:10])
    if empty:
        ok = False
        print("empty gold docs:", empty[:10])
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
