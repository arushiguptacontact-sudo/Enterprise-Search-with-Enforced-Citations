"""Retrieval metrics at document level.

Gold labels in EnterpriseRAG-Bench are doc ids, so chunk hits are collapsed to their
documents (first occurrence keeps its rank) before scoring.

- context_recall@k: share of gold docs that appear in the top-k docs. The answer can't be
  grounded in a doc that was never retrieved.
- context_precision@k: rank-aware precision (RAGAS-style): mean of precision@i over the ranks
  i where a relevant doc appears, normalized by the number of relevant docs found. Rewards
  putting relevant docs first, not just somewhere in the top-k.
- mrr: 1 / rank of the first relevant doc (0 if none in the list).
- hit@k: at least one gold doc in the top-k.
"""

from __future__ import annotations

from collections.abc import Sequence


def dedupe_docs(doc_ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for d in doc_ids:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def context_recall(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return float("nan")
    return len(set(ranked[:k]) & gold) / len(gold)


def context_precision(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return float("nan")
    hits = 0
    total = 0.0
    for i, d in enumerate(ranked[:k], 1):
        if d in gold:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def mrr(ranked: Sequence[str], gold: set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in gold:
            return 1.0 / i
    return 0.0


def hit_at(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & gold))
