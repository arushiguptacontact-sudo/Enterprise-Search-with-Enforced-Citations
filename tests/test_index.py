"""Indexer round trip on in-memory Qdrant: collection schema, upsert, sparse + dense query."""

import gzip

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from es.config import get_settings
from es.ingest import index as idx
from es.ingest.chunking import chunk_document
from es.ingest.models import Document


@pytest.fixture
def shard(tmp_path, monkeypatch):
    docs = [
        Document(
            doc_id=f"dsid_{i}",
            source="jira",
            title=f"Ticket {i}",
            text=text,
            path=f"jira/support/T-{i}.json",
            container="support",
            url=f"erb://jira/support/T-{i}",
            acl_groups=["jira:support"],
            key=f"SUP-{i}",
        )
        for i, text in enumerate(
            [
                "Autoscaler warmup caused evening 5xx surge on the API gateway.",
                "Token accounting double counts cached prefix tokens with tool calls.",
                "Quarterly offsite agenda and hotel booking details.",
            ]
        )
    ]
    chunks = [c for d in docs for c in chunk_document(d, "source_aware")]
    path = tmp_path / "jira_slice_0001.jsonl.gz"
    with gzip.open(path, "wt") as f:
        for c in chunks:
            f.write(c.model_dump_json(exclude_none=True) + "\n")
    dims = get_settings().embed_dims
    vecs = np.random.default_rng(0).normal(size=(len(chunks), dims)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    npy = tmp_path / "v.npy"
    np.save(npy, vecs.astype(np.float16))
    monkeypatch.setattr(idx, "npy_path", lambda strategy, shard: npy)
    return path, chunks, vecs


def test_index_round_trip(shard):
    path, chunks, vecs = shard
    client = QdrantClient(":memory:")
    idx.create_collection(client, "t", recreate=True)
    from fastembed import SparseTextEmbedding

    sparse = SparseTextEmbedding(get_settings().sparse_model)
    n = idx.index_shard(client, "t", path, "source_aware", sparse)
    assert n == len(chunks) == client.count("t").count

    # payload carries citation metadata but no chunk text
    p = client.scroll("t", limit=1)[0][0].payload
    assert {"doc_id", "url", "acl_groups", "chunk_id", "title"} <= p.keys()
    assert "display_text" not in p

    # dense: a stored vector retrieves its own chunk first
    hit = client.query_points("t", query=vecs[1].tolist(), using="dense", limit=1).points[0]
    assert hit.payload["chunk_id"] == chunks[1].chunk_id

    # sparse BM25: keyword query finds the right ticket
    q = next(iter(sparse.query_embed("autoscaler warmup 5xx")))
    hit = client.query_points(
        "t",
        query=models.SparseVector(indices=q.indices.tolist(), values=q.values.tolist()),
        using="sparse",
        limit=1,
    ).points[0]
    assert hit.payload["key"] == "SUP-0"

    # ACL filter excludes everything for an outsider
    res = client.query_points(
        "t",
        query=vecs[0].tolist(),
        using="dense",
        limit=5,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(key="acl_groups", match=models.MatchAny(any=["slack:random"]))
            ]
        ),
    )
    assert res.points == []


def test_search_modes_and_acl(shard):
    from fastembed import SparseTextEmbedding

    from es.retrieval.search import acl_filter, search

    path, chunks, vecs = shard
    client = QdrantClient(":memory:")
    idx.create_collection(client, "t", recreate=True)
    idx.index_shard(
        client, "t", path, "source_aware", SparseTextEmbedding(get_settings().sparse_model)
    )

    kw = dict(client=client, collection="t", limit=3)
    dense = search("x", mode="dense", dense_vector=vecs[2].tolist(), **kw)
    assert dense.doc_ids()[0] == "dsid_2"
    sparse = search("token accounting cached prefix", mode="sparse", **kw)
    assert sparse.doc_ids()[0] == "dsid_1"
    hybrid = search(
        "token accounting cached prefix", mode="hybrid", dense_vector=vecs[1].tolist(), **kw
    )
    assert hybrid.doc_ids()[0] == "dsid_1" and "qdrant" in hybrid.timings_ms

    # ACL: outsider sees nothing; member sees docs; admin is unfiltered
    assert search("token", mode="sparse", groups=["slack:random"], **kw).hits == []
    assert search("token", mode="sparse", groups=["jira:support"], **kw).hits
    assert acl_filter(["*"]) is None and acl_filter(None) is None
    assert "everyone" in acl_filter(["slack:x"]).must[0].match.any


def test_empty_groups_is_not_admin():
    from es.retrieval.search import acl_filter

    f = acl_filter([])
    assert f is not None and f.must[0].match.any == ["everyone"]


def test_text_store_qdrant_reads_text_payload(shard, monkeypatch):
    """Cloud mode: chunk text comes from the Qdrant payload instead of the SQLite docstore."""
    from fastembed import SparseTextEmbedding

    from es.ingest import docstore

    path, chunks, _ = shard
    client = QdrantClient(":memory:")
    s = get_settings()
    idx.create_collection(client, s.collection, recreate=True)
    idx.index_shard(
        client,
        s.collection,
        path,
        "source_aware",
        SparseTextEmbedding(s.sparse_model),
        with_text=True,
    )
    monkeypatch.setattr(s, "text_store", "qdrant")
    monkeypatch.setattr("es.qdrant.get_client", lambda: client)
    got = docstore.get_texts([chunks[1].chunk_id, chunks[0].chunk_id])
    assert got == {
        chunks[1].chunk_id: chunks[1].display_text,
        chunks[0].chunk_id: chunks[0].display_text,
    }


def test_metadata_only_payload_by_default(shard):
    path, chunks, _ = shard
    assert "text" not in idx.payload(chunks[0]) and idx.payload(chunks[0], True)["text"]


def test_rewordings_add_results_but_never_bypass_access(shard, monkeypatch):
    from fastembed import SparseTextEmbedding

    from es.retrieval import search as S

    path, _, vecs = shard
    client = QdrantClient(":memory:")
    idx.create_collection(client, "t", recreate=True)
    idx.index_shard(client, "t", path, "source_aware", SparseTextEmbedding("Qdrant/bm25"))
    monkeypatch.setattr(S, "embed_query", lambda q: vecs[1].tolist())

    def down(text):
        raise TimeoutError("embedding service down")

    monkeypatch.setattr(S, "embed_passage", down)  # one failed wording must not break search
    words = {"keywords": "token accounting cached prefix", "passage": "imagined text"}
    kw = dict(client=client, collection="t", limit=3, dense_vector=vecs[0].tolist())
    found = S.search("autoscaler", rewording=words, **kw)
    assert {"dsid_0", "dsid_1"} <= set(found.doc_ids())
    assert S.search("autoscaler", rewording=words, groups=["slack:random"], **kw).hits == []
