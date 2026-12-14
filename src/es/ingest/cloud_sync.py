"""Upload the index to a hosted Qdrant (e.g. Qdrant Cloud): `python -m es.ingest.cloud_sync`.

Rebuilds the collection on the target from local files, with no re-embedding cost:
chunk shards (data/chunks) + cached dense vectors (.cache/emb) + BM25 computed locally.
Each point also gets its chunk text in the payload ("text"), so the cloud API runs with
text_store="qdrant" and needs no SQLite docstore.

Target from env (kept separate from the local ES_QDRANT_URL on purpose):
    ES_CLOUD_QDRANT_URL=https://<cluster>.cloud.qdrant.io:6333
    ES_CLOUD_QDRANT_API_KEY=...
Resumable: finished shards are recorded in .cache/index/cloud_<collection>.json.
After the last shard it turns HNSW indexing on, then checks point count and gold coverage.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from dotenv import dotenv_values
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from tenacity import retry, stop_after_attempt, wait_random_exponential

from es.config import ROOT, get_settings
from es.ingest.embed import npy_path, shard_paths
from es.ingest.index import create_collection, finalize, index_shard


def target() -> tuple[str, str]:
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    url, key = env.get("ES_CLOUD_QDRANT_URL") or "", env.get("ES_CLOUD_QDRANT_API_KEY") or ""
    if not url or not key:
        raise SystemExit("set ES_CLOUD_QDRANT_URL and ES_CLOUD_QDRANT_API_KEY (e.g. in .env)")
    if not url.startswith("https://"):
        raise SystemExit("refusing to send the API key over plain http; use the https URL")
    return url, key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="source_aware")
    ap.add_argument(
        "--recreate", action="store_true", help="drop and rebuild the target collection"
    )
    ap.add_argument("--check-only", action="store_true", help="only verify the target")
    a = ap.parse_args()
    s = get_settings()
    url, key = target()
    client = QdrantClient(url=url, api_key=key, prefer_grpc=True, timeout=120)
    name = s.collection
    state_path = s.cache_dir / "index" / f"cloud_{name}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)

    if not a.check_only:
        create_collection(client, name, a.recreate)
        if a.recreate and state_path.exists():
            state_path.unlink()
        done: dict[str, int] = json.loads(state_path.read_text()) if state_path.exists() else {}
        shards = [p for p in shard_paths(a.strategy) if npy_path(a.strategy, p).exists()]
        sparse = SparseTextEmbedding(s.sparse_model)

        @retry(
            wait=wait_random_exponential(min=2, max=60), stop=stop_after_attempt(6), reraise=True
        )
        def upload(shard):
            # wait=True: back-pressure so a remote cluster isn't flooded; idempotent on retry.
            return index_shard(client, name, shard, a.strategy, sparse, with_text=True, wait=True)

        t0 = time.time()
        for i, shard in enumerate(shards, 1):
            if shard.name in done:
                continue
            done[shard.name] = upload(shard)
            state_path.write_text(json.dumps(done))
            print(
                f"[{i}/{len(shards)}] {shard.name}: {done[shard.name]} points "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )
        if len(done) == len(shards):
            finalize(client, name)
            print("all shards uploaded; HNSW indexing enabled on the target")

    verify(client, name)


def verify(client: QdrantClient, name: str) -> None:
    from qdrant_client import models

    from evals.dataset import gold_doc_ids, load_all

    info = client.get_collection(name)
    print(
        f"target: points={info.points_count} status={info.status} "
        f"indexed_vectors={info.indexed_vectors_count}"
    )
    gold = sorted(gold_doc_ids(load_all()))
    found: set[str] = set()
    for i in range(0, len(gold), 100):
        flt = models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=gold[i : i + 100]))]
        )
        offset = None
        while True:
            pts, offset = client.scroll(
                name,
                scroll_filter=flt,
                limit=1000,
                offset=offset,
                with_payload=["doc_id", "text"],
                with_vectors=False,
            )
            found |= {p.payload["doc_id"] for p in pts if p.payload.get("text")}
            if offset is None:
                break
    print(f"gold docs with text on target: {len(found)}/{len(gold)}")


if __name__ == "__main__":
    main()
