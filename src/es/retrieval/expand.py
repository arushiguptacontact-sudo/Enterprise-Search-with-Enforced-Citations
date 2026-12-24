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


def expand_documents(hits: list[Hit], top_docs: int, max_per_doc: int) -> list[Hit]:
    """Send the best `top_docs` documents in full, in reading order; other hits stay as they are.

    Documents longer than `max_per_doc` chunks are limited to a window around their first
    retrieved chunk. A retrieved chunk is never dropped, even outside that window. Only
    documents already in `hits` are read, so access control is unchanged.
    """
    first: dict[str, Hit] = {}
    for h in hits:
        first.setdefault(h.doc_id, h)
    wanted: dict[str, list[str]] = {}
    for doc_id, h in list(first.items())[:top_docs]:
        pos, n = h.payload.get("position"), h.payload.get("n_chunks")
        if pos is None or n is None:
            continue
        start = max(0, min(pos - max_per_doc // 2, n - max_per_doc))
        window = set(range(start, min(n, start + max_per_doc)))
        window |= {x.payload["position"] for x in hits if x.doc_id == doc_id}
        wanted[doc_id] = [f"{doc_id}#{i}" for i in sorted(window)]
    have = {h.chunk_id: h for h in hits}
    texts = get_texts([c for ids in wanted.values() for c in ids if c not in have])
    out: list[Hit] = []
    for h in hits:
        if h.doc_id not in wanted:
            out.append(h)
        elif first[h.doc_id] is h:  # the whole document goes where it first appeared
            for cid in wanted[h.doc_id]:
                if cid in have:
                    out.append(have[cid])
                elif texts.get(cid):
                    extra = {"chunk_id": cid, "position": int(cid.rsplit("#", 1)[1])}
                    payload = {**h.payload, **extra, "expanded_from": h.chunk_id}
                    payload.pop("heading_path", None)  # belongs to the parent chunk only
                    out.append(Hit(cid, h.doc_id, h.score, payload, texts[cid]))
    return out
