# ADR 004: Index storage layout for 1.45M chunks on one machine

- **Status:** accepted
- **Date:** 2026-12-06
- **Phase:** 3

## Context
Full corpus = 1,447,487 chunks. The dev machine has 8 GB RAM and about 11–14 GB of free disk. At the plan's defaults, the index doesn't fit:

| component | naive | chosen |
|---|---:|---:|
| dense vectors | 3072-d float32 = 17.8 GB | **1024-d float16 on disk = 3.0 GB** |
| dense search copy in RAM | (same) | **int8 scalar quantization = 1.5 GB**, rescored |
| chunk text | Qdrant payload ≈ 3 GB uncompressed | **SQLite docstore, zlib ≈ 2 GB** |
| embedding cache | — | float16 .npy = 3.0 GB (never pay to re-embed) |

## Decisions
1. **`text-embedding-3-large` at 1024 dims** (Matryoshka truncation via the API's `dimensions` parameter). OpenAI's published MTEB numbers put 1024-d within about 1 point of 3072-d. We will measure that on a gold-plus-distractor subset with both sizes (ADR 003), not assume it.
2. **Float16 originals on disk + int8 quantized copies in RAM (`always_ram`, quantile 0.99) with rescoring.** HNSW traversal uses int8 in RAM, and the top candidates are rescored against the float16 originals. Recall vs exact search is measured in Phase 8.
3. **Text lives outside Qdrant.** The payload keeps citation metadata only (doc_id, url, title, source, container, key, ts, acl_groups, heading_path). A query fetches about 50 candidate texts by primary key (~2 ms). Vector index and document store can then scale and be backed up separately.
4. **Sparse BM25 vectors with Qdrant's IDF modifier**, so IDF is computed server-side and stays correct as documents are added or deleted.
5. **Bulk load with `indexing_threshold=0`**, then one HNSW build at the end. This avoids repeatedly rebuilding segment graphs during a 1.45M-point load.

## Mistake caught
The first docstore used a `WITHOUT ROWID` table keyed by chunk_id. SQLite stores such rows inside the key B-tree, which wastes pages badly for ~1 KB blobs: it projected to **7 GB** and inserted 5× slower. A plain rowid table with the unique index built after loading came to **~1.4 KB/chunk (~2 GB)**.

## Consequences
- Every vector query needs a docstore read. This is measured as its own span in latency evals.
- To move to Qdrant Cloud or a bigger box, set `ES_QDRANT_URL` and re-run `es.ingest.index` from the cached embeddings. No re-embedding needed.
