"""Neighbor expansion: give the answer model the chunks around its best chunks.

A fact is often split across adjacent chunks of the same document (e.g. a ticket's task list in
one chunk and its blocker in the next). On dev, 4 of 15 bad answers said "the source doesn't
mention X" when X was in an adjacent chunk that wasn't sent (ADR 008).

For each of the first `top` chunks, insert the previous and next chunk of the same document
right after it (if not already present), then cap the context at `max_chunks`. Neighbor text
comes from the docstore; neighbors reuse the parent's citation metadata.
"""

from __future__ import annotations

from es.ingest.docstore import get_texts
from es.retrieval.search import Hit


def _neighbor_ids(h: Hit) -> list[str]:
    pos = h.payload.get("position")
    n = h.payload.get("n_chunks")
    if pos is None or n is None:
        return []
    return [f"{h.doc_id}#{p}" for p in (pos - 1, pos + 1) if 0 <= p < n]


def expand_neighbors(hits: list[Hit], top: int, max_chunks: int) -> list[Hit]:
    present = {h.chunk_id for h in hits}
    wanted: dict[str, Hit] = {}
    for h in hits[:top]:
        for cid in _neighbor_ids(h):
            if cid not in present and cid not in wanted:
                wanted[cid] = h
    texts = get_texts(list(wanted)) if wanted else {}
    out: list[Hit] = []
    seen: set[str] = set()
    for i, h in enumerate(hits):
        if h.chunk_id in seen:
            continue
        out.append(h)
        seen.add(h.chunk_id)
        if i < top:
            for cid in _neighbor_ids(h):
                if cid in texts and cid not in seen:
                    pos = int(cid.rsplit("#", 1)[1])
                    out.append(
                        Hit(
                            chunk_id=cid,
                            doc_id=h.doc_id,
                            score=h.score,
                            payload={
                                **h.payload,
                                "chunk_id": cid,
                                "position": pos,
                                "expanded_from": h.chunk_id,
                            },
                            text=texts[cid],
                        )
                    )
                    seen.add(cid)
    # Neighbors of the top chunks matter more than the tail of the ranked list.
    return out[:max_chunks]
