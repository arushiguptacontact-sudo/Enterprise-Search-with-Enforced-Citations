"""Build the Qdrant collection: `python -m es.ingest.index --strategy source_aware [--recreate]`.

Collection layout (ADR 004):
- named dense vector `dense`: cosine, float16, originals on disk, int8 scalar quantization kept
  in RAM (quantile 0.99, rescoring at query time) -> ~1 KB RAM per point
- named sparse vector `sparse`: fastembed Qdrant/bm25 term weights, IDF modifier applied by
  Qdrant at query time (so IDF stays correct as the corpus changes)
- payload: citation metadata only (text is in the SQLite docstore), indexes on filter fields
- HNSW m / ef_construct from config; indexing disabled during bulk load, then rebuilt once

Points use deterministic UUIDs (uuid5 of chunk_id) so re-runs upsert instead of duplicating.
Progress is tracked per shard in .cache/index/<collection>.json, so it resumes after a crash.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from es.config import get_settings
from es.ingest.embed import npy_path, read_shard, shard_paths
from es.qdrant import get_client

PAYLOAD_INDEXES: dict[str, models.PayloadSchemaType] = {
    "source": models.PayloadSchemaType.KEYWORD,
    "doc_id": models.PayloadSchemaType.KEYWORD,
    "container": models.PayloadSchemaType.KEYWORD,
    "acl_groups": models.PayloadSchemaType.KEYWORD,
    "key": models.PayloadSchemaType.KEYWORD,
    "ts": models.PayloadSchemaType.DATETIME,
}


def create_collection(client: QdrantClient, name: str, recreate: bool) -> None:
    s = get_settings()
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={
            "dense": models.VectorParams(
                size=s.embed_dims,
                distance=models.Distance.COSINE,
                on_disk=s.vectors_on_disk,
                datatype=models.Datatype.FLOAT16,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                index=models.SparseIndexParams(on_disk=True),
                modifier=models.Modifier.IDF,
            )
        },
        hnsw_config=models.HnswConfigDiff(m=s.hnsw_m, ef_construct=s.hnsw_ef_construct),
        quantization_config=(
            models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8, quantile=0.99, always_ram=True
                )
            )
            if s.quantization == "int8"
            else None
        ),
        on_disk_payload=True,
        # Bulk load: build no HNSW graph until all points are in (indexing_threshold=0).
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(name, field_name=field, field_schema=schema)


def payload(c, with_text: bool = False) -> dict:
    """Citation metadata; chunk text only with `with_text` (cloud, where there's no local
    SQLite docstore; text is stored on disk in Qdrant and read with text_store="qdrant")."""
    p = c.model_dump(exclude={"n_tokens", "header", "display_text"}, exclude_none=True)
    p["chunk_id"] = c.chunk_id
    if with_text:
        p["text"] = c.display_text
    return p


def index_shard(
    client: QdrantClient,
    name: str,
    shard: Path,
    strategy: str,
    sparse: SparseTextEmbedding,
    batch: int = 256,
    with_text: bool = False,
    wait: bool = False,
) -> int:
    chunks = list(read_shard(shard))
    vecs = np.load(npy_path(strategy, shard))
    if len(chunks) != vecs.shape[0]:
        raise RuntimeError(f"{shard.name}: {len(chunks)} chunks but {vecs.shape[0]} vectors")
    for start in range(0, len(chunks), batch):
        part = chunks[start : start + batch]
        sp = list(sparse.embed([c.embed_text for c in part], batch_size=batch))
        points = [
            models.PointStruct(
                id=c.point_id,
                vector={
                    "dense": vecs[start + i].astype(np.float32).tolist(),
                    "sparse": models.SparseVector(
                        indices=sp[i].indices.tolist(), values=sp[i].values.tolist()
                    ),
                },
                payload=payload(c, with_text),
            )
            for i, c in enumerate(part)
        ]
        client.upsert(name, points=points, wait=wait)
    return len(chunks)


def finalize(client: QdrantClient, name: str) -> None:
    """Turn indexing back on so Qdrant builds the HNSW graph once over all points."""
    client.update_collection(
        name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=20_000)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="source_aware")
    ap.add_argument("--collection", default=None)
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--limit-shards", type=int, default=0, help="debug: only N shards")
    args = ap.parse_args()
    s = get_settings()
    if not s.qdrant_url:
        raise SystemExit(
            "Set ES_QDRANT_URL (full-corpus indexing needs a Qdrant server, see scripts/qdrant.sh)"
        )
    name = args.collection or s.collection
    client = get_client()
    create_collection(client, name, args.recreate)

    state_path = s.cache_dir / "index" / f"{name}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    if args.recreate and state_path.exists():
        state_path.unlink()
    done: dict[str, int] = json.loads(state_path.read_text()) if state_path.exists() else {}

    shards = [p for p in shard_paths(args.strategy) if npy_path(args.strategy, p).exists()]
    missing = len(shard_paths(args.strategy)) - len(shards)
    if missing:
        print(f"warning: {missing} shards have no embeddings yet; indexing the rest")
    if args.limit_shards:
        shards = shards[: args.limit_shards]

    sparse = SparseTextEmbedding(s.sparse_model)
    t0 = time.time()
    for i, shard in enumerate(shards, 1):
        if shard.name in done:
            continue
        n = index_shard(client, name, shard, args.strategy, sparse)
        done[shard.name] = n
        state_path.write_text(json.dumps(done))
        print(f"[{i}/{len(shards)}] {shard.name}: {n} points ({time.time() - t0:.0f}s)", flush=True)

    if not missing:
        finalize(client, name)
    info = client.get_collection(name)
    print(
        f"collection {name}: points={info.points_count} status={info.status} "
        f"expected={sum(done.values())}"
    )


if __name__ == "__main__":
    main()
