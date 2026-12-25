# Enterprise Search with Enforced Citations

Question answering over a simulated company's internal data: **511,962 documents** across Slack, Gmail, Linear, Google Drive, HubSpot, Fireflies, GitHub, Jira and Confluence ([EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)). Every answer must cite the documents it came from. The system is built for company scale rather than as a generic RAG chatbot: source-aware chunking, hybrid dense + BM25 retrieval in Qdrant, reranking, Claude generation with validated citations, and an eval behind every design choice.

> **Status:** the full corpus is indexed, the API serves cited answers with access control verified, and the frozen system has been checked on held-out test questions. Deployment is next.

## Final result on held-out test questions

50 test questions the system was never tuned on, run once with the final configuration. Details: [ADR 013](docs/adr/013-second-held-out-test.md).

| Metric | Result (95% CI) | Target |
|---|---|---|
| **Fully correct** | **81%**, 39 of 48 answerable (69–92%) | ≥ 80% |
| At least partially correct | 94% (85–100%) | |
| Contradicts the reference answer | 2%, 1 of 48 (0–6%) | as low as possible |
| Unanswerable questions handled correctly | 2 of 2 | |
| Cites at least one gold document, when it answers | 100% | |
| Restricted documents returned (access-leak eval, 15,000 results) | **0** | 0 |
| Time per answer p50 / p95 (laptop) | 15.9 / 29.1 s | p95 < 6 s |
| Cost per answer | $0.053 | < $0.03 |

**How far to trust the 81%:** the sample is small, and the same setup scored 72% on the dev questions, so the true figure is probably in the 70s. An earlier version scored 66% on a different set of 47 test questions ([ADR 010](docs/adr/010-tuning-gate-and-final-test.md)).

Strongest on basic lookups (17 of 18). Weakest on project-related questions that need many facts from several documents: 0 of 4 fully correct, though all were partly right.

## How we got there (dev split)

| Retrieval | Recall@10 | Recall@20 | Precision@10 | MRR | Qdrant p95 |
|---|---:|---:|---:|---:|---:|
| Dense (Qwen3-Embedding-8B @ 1024) | 0.534 | 0.590 | 0.433 | 0.446 | 58 ms |
| BM25 (sparse, server-side IDF) | 0.643 | 0.706 | 0.547 | 0.569 | 39 ms |
| **Hybrid (dense + BM25, RRF)** | **0.680** | **0.771** | **0.577** | **0.604** | 17 ms |

These are document-level metrics over 50 candidate chunks. Latency is Qdrant only; query embedding and LLM time are measured separately in Phase 7. Recall@10 for hybrid by question type: basic 0.74, semantic 0.44, constrained 0.75, conflicting-info 0.88, intra-document 1.00, project-related 0.70, completeness 0.57.

**Share of gold docs that reach Claude** ([ADR 005](docs/adr/005-reranking-vs-more-context.md)):

| Setup | 8 chunks | 16 chunks |
|---|---:|---:|
| No reranker | 0.639 | **0.750** |
| bge-reranker-v2-m3 (local) | 0.723 | 0.756 |

**Answer quality, first baseline** (100 dev questions, 8 chunks, no reranker, Claude Sonnet 5.5, graded by Claude Opus 5.5):

| Metric | Value |
|---|---:|
| Fully correct (96 answerable questions) | 41.7% |
| At least partially correct | 66.7% |
| Reference facts covered | 59.9% |
| Contradicts the reference answer | 10.4% |
| Unanswerable questions handled correctly | 4 of 4 |
| Cites at least one gold doc, when it answers | 83.1% |
| Generation cost per question | $0.025 |

**What changed answer quality** (same 100 dev questions; [ADR 005](docs/adr/005-reranking-vs-more-context.md), [ADR 007](docs/adr/007-llm-listwise-reranking.md)):

| Setup | Fully correct | Contradicts reference | Said "not found" | Cost per question |
|---|---:|---:|---:|---:|
| 8 chunks, no rerank | 41.7% | 10.4% | 19 | $0.025 |
| 16 chunks, no rerank (76 questions only) | +6.6 points vs 8 chunks | up | down | $0.045 |
| 8 chunks + Claude Haiku rerank of top 100 | 55.2% | 14.6% | 7 | $0.031 |
| + stricter answer rules (v2) and neighbouring chunks | 57.3% | 9.4% | 9 | $0.034 |
| + best 3 documents in full, search's top 2 protected | 66.7% | 9.4% | 3 | $0.044 |
| **+ searching reworded questions, 16 chunks (current default)** | **+3.5 points** on the 90 questions graded so far (68.6% → 72.1%) | 7, was 8 | 8, was 3 | $0.060 |

**API, access control and latency** ([ADR 009](docs/adr/009-api-access-control-and-latency.md)):

| Check | Result |
|---|---|
| Restricted documents returned, 3 test users × 100 questions × 50 results | **0** (each user is denied 63–86% of what admin sees) |
| `/search` latency p50 / p95 / p99 (laptop, 4 concurrent) | 117 / 255 / 348 ms |
| `/ask` latency p50 / p95 / p99 (50 unseen questions) | 8.8 / 23.4 / 31.4 s, **above the 6 s p95 target** |
| `/ask` cost per question | $0.033 |

**Embedding comparison** (same candidate pools; see [ADR 003](docs/adr/003-embedding-model-and-dimensions.md)):

| Model | Recall@10 | Semantic recall@10 |
|---|---:|---:|
| Qwen3-Embedding-8B @ 4096 | 0.587 | 0.36 |
| Qwen3-Embedding-8B @ 1024 (in the index) | 0.544 | 0.36 |
| text-embedding-3-large @ 1024 | 0.628 | 0.44 |

## Architecture

```mermaid
flowchart LR
  U["Question<br/>+ API key"] --> H["Reworded 3 ways,<br/>hybrid search,<br/>access filter"]
  Q[("Qdrant<br/>512K documents<br/>1.45M chunks")] --> H
  H --> R["Haiku reranks<br/>the top 100"] --> G["Sonnet answers from<br/>16 chunks + 3 full<br/>documents"]
  G --> A["Citations checked:<br/>cited answer<br/>or 'not found'"]
```

More detail in [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Key decisions (each backed by measurements)

| Decision | Why | Record |
|---|---|---|
| **Source-aware chunking + contextual header** | Slack by message windows, Gmail by de-quoted messages, wikis by packed heading sections, tickets whole. The first version split Confluence into 9.1 chunks/doc averaging 274 tokens; packing sibling sections brought it to 5.6 averaging 424 | [ADR 002](docs/adr/002-source-aware-chunking.md) |
| **Qwen3-Embedding-8B @ 1024** | $5.84 vs ~$80 for text-embedding-3-large on 584M tokens. OpenAI ranks about 8 points better on a pool test that favours it; deferred until reranking shows whether dense recall is the bottleneck | [ADR 003](docs/adr/003-embedding-model-and-dimensions.md) |
| **float16 on disk + int8 in RAM, text in SQLite** | 1.45M × 3072 float32 = 18 GB wouldn't fit an 8 GB / ~15 GB-free laptop. The chosen layout is ~10 GB total. A WITHOUT ROWID docstore projected 7 GB; the rowid table is 1.9 GB | [ADR 004](docs/adr/004-index-storage-layout.md) |
| **Hybrid with RRF** | +6.5 recall@20 over BM25 and +18 over dense. BM25 carries the codename-heavy queries this benchmark is built around | this README |
| **Claude Haiku listwise rerank** | Search finds the right document (96% in the top 200) but ranks it too low. Haiku reads 100 candidates and picks the best 8: fully correct answers 41.7% → 55.2% | [ADR 006](docs/adr/006-retrieval-tuning-and-the-ranking-gap.md), [ADR 007](docs/adr/007-llm-listwise-reranking.md) |
| **16 chunks instead of a reranker** (superseded) | +11 points of gold-doc recall over 8 chunks. The best local reranker adds nothing on top at 16 chunks and takes ~25 s per query on CPU | [ADR 005](docs/adr/005-reranking-vs-more-context.md) |
| **Stricter answer rules + neighbouring chunks** | Contradicted answers 14.6% → 9.4%, unanswerable questions 4/4 again, partially-correct-or-better 72.9% → 78.1% | [ADR 008](docs/adr/008-fewer-contradictions.md) |
| **Search reworded questions too** | More of the right documents reach Claude: 79% → 89% on dev, none lost | [ADR 012](docs/adr/012-reworded-searches.md) |
| **Send the best 3 documents in full** | The right document was often present but not the part with the answer: fully correct 57.3% → 66.7% on dev | [ADR 011](docs/adr/011-full-documents-and-protected-results.md) |
| **HNSW `ef` 128 → 512** | 99.4% agreement with exact search (was 95.2%) at ~10 ms | [ADR 010](docs/adr/010-tuning-gate-and-final-test.md) |
| **Synthesized ACLs** | Channel / mailbox / repo / space groups derived from source paths, filtered inside each Qdrant prefetch | [acl.py](src/es/ingest/acl.py) |

## Data issues found and handled
Of the documents, **~15% store newlines as a literal `\n`**. **4 doc ids are reused** for different documents in the release, one of them a gold doc. Some email dates have no timezone, and Slack filename numbers aren't real timestamps. See [DATA.md](docs/DATA.md).

## Running it

```bash
python3.13 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env          # OPENROUTER_API_KEY, optional ARIZE_*, ES_QDRANT_API_KEY
.venv/bin/pytest -q           # unit tests; first run downloads a small BM25 model
```

Data and index, run once (each step resumes if interrupted):
```bash
# 1. Dataset: release zips + doc-id index (~1.2 GB)
gh release download v1.0.0 -R onyx-dot-app/EnterpriseRAG-Bench -p "*_slice_*.zip" -p questions.jsonl -D data/raw
curl -sL -o data/raw/uuid_index.json https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/generated_data/uuid_index.json
mv data/raw/*_slice_*.zip data/raw/zips/
python -m evals.verify_corpus                 # parse all 512K docs, check gold coverage
python -m evals.dataset                       # dev / test / smoke splits

# 2. Chunk, store text, embed (~$6 via OpenRouter, ~1.5 h), index (~15 min)
python -m es.ingest.chunk_corpus
python -m es.ingest.docstore
python -m es.providers                        # live check: embeddings, chat, rerank
python -m es.ingest.embed --budget 8          # hard spend cap; cost log in results/embed_spend.jsonl
scripts/qdrant.sh &                           # native Qdrant, localhost only, API key from .env
python -m es.ingest.index
```

Try the demo page (this computer only; about 5 cents a question):
```bash
scripts/qdrant.sh &                                                     # if it isn't running
ES_DEMO=true uvicorn es.api.main:app --port 8000                        # open http://localhost:8000
```
Ask as an engineer, a sales rep, a new hire or an admin. Click a sentence in the answer to see the lines it came from. The page is off by default and refuses requests from other computers, because it lets the visitor pick who they are.

Serve the API:
```bash
python -m es.api.auth add --user ana --groups "slack:eng-ml,user:ana"   # prints a key once
uvicorn es.api.main:app --port 8000                                     # docs at /docs
curl -s localhost:8000/ask -H "Authorization: Bearer <key>" -H 'content-type: application/json' -d '{"question": "..."}'
```

Deploy (Cloud Run + Qdrant Cloud; the container holds no data, chunk text lives in Qdrant):
```bash
# .env: ES_CLOUD_QDRANT_URL / ES_CLOUD_QDRANT_API_KEY for a Qdrant Cloud cluster (>= 4 GB RAM)
python -m es.ingest.cloud_sync                # upload vectors + text from local caches (resumable, ~9 GB)
python -m es.api.auth add --user you --groups "*"   # key(s) for callers; only hashes are stored
scripts/deploy_cloudrun.sh <gcp-project-id> us-central1   # Secret Manager + Cloud Build + Cloud Run
```

Evals:
```bash
python -m evals.retrieval_eval --split dev --modes dense,sparse,hybrid
python -m evals.embed_compare                 # ADR 003 pool comparison (~$0.55)
python -m evals.acl_eval                      # access-leak check through the API (free)
python -m evals.ann_sweep                     # HNSW / quantization vs exact search (free)
python -m evals.gate                          # regression gate on the smoke set (~free)
python -m evals.latency_eval --endpoint ask --split test --n 50 --key <key>   # ~$1.70
```

Every eval run records its config and git SHA in `results/*_runs.jsonl`.

## Cost so far
| Item | Cost |
|---|---:|
| Embedding the corpus (584M tokens, Qwen3 @ $0.01/1M) | $5.84 |
| Embedding comparison (text-embedding-3-large on 9K pool chunks) | $0.54 |
| Answer evals on dev: 8 chunks, 16 chunks, Haiku rerank (answers + judge) | about $15 |
| Retrieval rerank tests (Haiku, 100 and 150 candidates) | $0.48 |
| Contradiction fixes: 15-question tests + full dev run | $6.56 |
| API smoke test and `/ask` latency test (50 questions) | $1.66 |
| Gate baseline + final held-out test run (47 questions) | $2.85 |
| Full documents and protected results: rerank tests + dev run | about $9.40 |
| Reworded searches: retrieval tests + 90 dev answers | about $7.40 |
| Second held-out test (50 questions) | $3.54 |
| Smoke tests, provider checks, query embeddings | < $0.10 |

The spend guards (price ceiling per provider, measured `usage.cost`, budget stop, a single retry layer) were added after a key spending cap was hit. The investigation is in the project history.

## Docs
- [PRD](docs/PRD.md): goals and target metrics
- [Architecture](docs/ARCHITECTURE.md)
- [Data notes](docs/DATA.md)
- [Decision records](docs/adr/)
