"""Chunk-text docstore: `python -m es.ingest.docstore --strategy source_aware`.

Qdrant holds vectors + small citation metadata; the chunk text lives here in SQLite with
zlib-compressed blobs (~2.4 GB raw text -> ~1 GB). Lookups are by primary key, so fetching
the ~50 candidates of a query is a single indexed `IN (...)` query (sub-millisecond).

Why not keep text in the Qdrant payload: on a 1.45M-chunk corpus it adds ~3 GB of
uncompressed on-disk payload, which this deployment can't afford (ADR 004). The split also
mirrors production setups where the vector index and the document store scale separately.
"""

from __future__ import annotations

import argparse
import sqlite3
import threading
import time
import zlib
from pathlib import Path

from es.config import get_settings
from es.ingest.embed import read_shard, shard_paths

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT NOT NULL,
    doc_id   TEXT NOT NULL,
    data_z   BLOB NOT NULL  -- zlib(header, NUL, display_text)
);
CREATE TABLE IF NOT EXISTS shards (name TEXT PRIMARY KEY, n INTEGER NOT NULL);
"""
# Built after bulk load (much faster than maintaining them per insert). A rowid table is used
# on purpose: WITHOUT ROWID stores ~1 KB blobs inside the key B-tree and bloated the file ~5x.
INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS chunks_id ON chunks(chunk_id);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


def docstore_path(strategy: str | None = None) -> Path:
    s = get_settings()
    d = s.data_dir / "docstore"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{strategy or s.chunker}.sqlite"


_LOCAL = threading.local()


def _conn(path: str) -> sqlite3.Connection:
    """One connection per thread: the API reads from a thread pool, and a sqlite connection
    must not be used by two threads at once."""
    cons = _LOCAL.__dict__.setdefault("cons", {})
    if path not in cons:
        con = sqlite3.connect(path)
        con.executescript(SCHEMA)
        cons[path] = con
    return cons[path]


def _unpack(z: bytes) -> tuple[str, str]:
    header, _, text = zlib.decompress(z).decode().partition("\x00")
    return header, text


def _texts_from_qdrant(chunk_ids: list[str]) -> dict[str, str]:
    import uuid

    from es.qdrant import get_client

    s = get_settings()
    ids = {str(uuid.uuid5(uuid.NAMESPACE_URL, c)): c for c in chunk_ids}
    pts = get_client().retrieve(s.collection, ids=list(ids), with_payload=["text"])
    return {ids[str(p.id)]: (p.payload or {}).get("text", "") for p in pts}


def get_texts(chunk_ids: list[str], strategy: str | None = None) -> dict[str, str]:
    """chunk_id -> display text (no header). Reads the SQLite docstore locally, or the
    Qdrant "text" payload when text_store="qdrant" (cloud)."""
    if not chunk_ids:
        return {}
    if get_settings().text_store == "qdrant":
        return _texts_from_qdrant(chunk_ids)
    con = _conn(str(docstore_path(strategy)))
    q = f"SELECT chunk_id, data_z FROM chunks WHERE chunk_id IN ({','.join('?' * len(chunk_ids))})"
    return {cid: _unpack(z)[1] for cid, z in con.execute(q, chunk_ids)}


def get_headers(chunk_ids: list[str], strategy: str | None = None) -> dict[str, str]:
    """chunk_id -> contextual header (source | container | title | date)."""
    if not chunk_ids:
        return {}
    con = _conn(str(docstore_path(strategy)))
    q = f"SELECT chunk_id, data_z FROM chunks WHERE chunk_id IN ({','.join('?' * len(chunk_ids))})"
    return {cid: _unpack(z)[0] for cid, z in con.execute(q, chunk_ids)}


def get_doc_chunks(doc_id: str, strategy: str | None = None) -> list[tuple[str, str]]:
    """All (chunk_id, text) of one document in order, for 'open source' views."""
    con = _conn(str(docstore_path(strategy)))
    rows = con.execute("SELECT chunk_id, data_z FROM chunks WHERE doc_id = ?", (doc_id,))
    out = [(cid, _unpack(z)[1]) for cid, z in rows]
    return sorted(out, key=lambda r: int(r[0].rsplit("#", 1)[1]))


def build(strategy: str, limit: int = 0) -> None:
    path = docstore_path(strategy)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=OFF")
    done = {r[0] for r in con.execute("SELECT name FROM shards")}
    t0 = time.time()
    shards = shard_paths(strategy)[: limit or None]
    for i, shard in enumerate(shards, 1):
        if shard.name in done:
            continue
        rows = [
            (c.chunk_id, c.doc_id, zlib.compress(f"{c.header}\x00{c.display_text}".encode(), 6))
            for c in read_shard(shard)
        ]
        with con:
            con.executemany("INSERT INTO chunks VALUES (?,?,?)", rows)
            con.execute("INSERT OR REPLACE INTO shards VALUES (?,?)", (shard.name, len(rows)))
        print(
            f"[{i}/{len(shards)}] {shard.name}: {len(rows)} ({time.time() - t0:.0f}s)", flush=True
        )
    print("building lookup indexes...", flush=True)
    con.executescript(INDEXES)
    n = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.close()
    print(f"docstore {path}: {n:,} chunks, {path.stat().st_size / 1e9:.2f} GB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="source_aware")
    ap.add_argument("--limit", type=int, default=0, help="debug: first N shards only")
    a = ap.parse_args()
    build(a.strategy, a.limit)


if __name__ == "__main__":
    main()
