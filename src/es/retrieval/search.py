"""Dense, sparse (BM25) and hybrid retrieval over the Qdrant collection.

hybrid = one Query API call: prefetch top-N dense + top-N sparse, fused server-side with
RRF (rank-based, scale-free) or DBSF (score-normalized). ACL filtering is applied inside each
prefetch, so restricted docs never enter the candidate pool (not filtered after the fact).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from es.config import get_settings
from es.ingest.acl import ADMIN
from es.ingest.docstore import get_texts
from es.ingest.embed import embed_passage, embed_query
from es.qdrant import get_client

Mode = Literal["dense", "sparse", "hybrid"]


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    payload: dict
    text: str = ""


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def doc_ids(self) -> list[str]:
        """Documents in rank order (first chunk occurrence wins)."""
        seen: set[str] = set()
        out = []
        for h in self.hits:
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                out.append(h.doc_id)
        return out


@lru_cache
def _sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(get_settings().sparse_model)


def sparse_query(text: str) -> models.SparseVector:
    v = next(iter(_sparse_model().query_embed(text)))
    return models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def acl_filter(groups: list[str] | None) -> models.Filter | None:
    """None or ['*'] = admin (no filter). Otherwise doc must share a group with the caller.
    'everyone' is always included so company-wide docs stay visible.

    An EMPTY list is not admin: it means "company-wide documents only". (`if not groups` used to
    treat [] like None, which would have shown every document to a user with no groups.)"""
    if groups is None or ADMIN in groups:
        return None
    return models.Filter(
        must=[
            models.FieldCondition(
                key="acl_groups", match=models.MatchAny(any=[*groups, "everyone"])
            )
        ]
    )


def _search_params() -> models.SearchParams:
    s = get_settings()
    return models.SearchParams(
        hnsw_ef=s.hnsw_ef,
        quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)
        if s.quantization == "int8"
        else None,
    )


def _both_ways(
    dense: list[float], sparse: models.SparseVector, limit: int, flt: models.Filter | None
) -> list[models.Prefetch]:
    """Dense + BM25 for one wording. The access filter is on each, so nothing slips past it."""
    return [
        models.Prefetch(
            query=dense, using="dense", limit=limit, filter=flt, params=_search_params()
        ),
        models.Prefetch(query=sparse, using="sparse", limit=limit, filter=flt),
    ]


def _embed_wording(item: tuple[str, str]) -> list[float] | None:
    """None if embedding fails: a rewording is optional, so the search goes on without it."""
    name, text = item
    try:
        return embed_passage(text) if name == "passage" else embed_query(text)
    except Exception:  # noqa: BLE001
        return None


def search(
    query: str,
    mode: Mode | None = None,
    limit: int | None = None,
    groups: list[str] | None = None,
    client: QdrantClient | None = None,
    collection: str | None = None,
    with_text: bool = False,
    dense_vector: list[float] | None = None,
    rewording: dict[str, str] | None = None,
) -> SearchResult:
    """`rewording` (es.retrieval.rewrite) adds searches for other wordings, hybrid mode only."""
    s = get_settings()
    mode = mode or s.retrieval_mode
    limit = limit or s.prefetch_k
    client = client or get_client()
    collection = collection or s.collection
    flt = acl_filter(groups)
    t: dict[str, float] = {}

    t0 = time.perf_counter()
    dense = None
    if mode in ("dense", "hybrid"):
        dense = dense_vector or embed_query(query)
        t["embed_dense"] = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter()
    sparse = sparse_query(query) if mode in ("sparse", "hybrid") else None
    if sparse is not None:
        t["embed_sparse"] = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    if mode == "hybrid":
        prefetch = _both_ways(dense, sparse, limit, flt)
        if rewording:
            # Listing the original twice gives it double weight in rank fusion (ADR 012).
            prefetch = prefetch * 2
            with ThreadPoolExecutor(len(rewording)) as ex:
                vectors = list(ex.map(_embed_wording, rewording.items()))
            t["embed_rewordings"] = (time.perf_counter() - t2) * 1000
            t2 = time.perf_counter()
            for text, vector in zip(rewording.values(), vectors, strict=True):
                if vector is not None:
                    prefetch += _both_ways(vector, sparse_query(text), limit, flt)
        fusion = models.Fusion.RRF if s.fusion == "rrf" else models.Fusion.DBSF
        res = client.query_points(
            collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=fusion),
            limit=limit,
            with_payload=True,
        )
    elif mode == "dense":
        res = client.query_points(
            collection,
            query=dense,
            using="dense",
            limit=limit,
            query_filter=flt,
            search_params=_search_params(),
            with_payload=True,
        )
    else:
        res = client.query_points(
            collection,
            query=sparse,
            using="sparse",
            limit=limit,
            query_filter=flt,
            with_payload=True,
        )
    t["qdrant"] = (time.perf_counter() - t2) * 1000

    hits = [
        Hit(
            chunk_id=p.payload["chunk_id"],
            doc_id=p.payload["doc_id"],
            score=p.score,
            payload=p.payload,
        )
        for p in res.points
    ]
    if with_text and hits:
        t3 = time.perf_counter()
        texts = get_texts([h.chunk_id for h in hits])
        for h in hits:
            h.text = texts.get(h.chunk_id, "")
        t["docstore"] = (time.perf_counter() - t3) * 1000
    return SearchResult(hits=hits, timings_ms=t)
