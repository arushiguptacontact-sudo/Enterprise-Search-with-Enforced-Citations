# ADR 009: API, access control, and measured latency

- **Status:** accepted (API and access control). Latency is below the PRD target; see "Gaps".
- **Date:** 2026-12-15
- **Phase:** 7

## API (`src/es/api/`)
FastAPI, run with `uvicorn es.api.main:app`.

| Endpoint | Auth | What it does |
|---|---|---|
| `GET /healthz` | none | Liveness plus Qdrant reachability and point count; 503 if Qdrant is down |
| `POST /search` | key | ACL-filtered hybrid search: ranked chunks with title, source, URL, date, snippet |
| `POST /ask` | key | Full pipeline (retrieve → Haiku rerank → neighbour chunks → Sonnet answer → citation checks); 502 if the answer model fails |
| `POST /feedback` | key | Thumbs up/down plus comment on a previous `/ask`, only from the user who asked |

### Decisions
- **API keys map to a user and access groups** (`es.api.auth`). The key file stores only SHA-256 hashes (mode 600, git-ignored). Raw keys are printed once at creation.
- **Groups come only from the key, never from the request.** A request that adds `"groups": ["*"]` is ignored (tested).
- **An empty group list means "company-wide documents only", not admin.** The original `acl_filter` used `if not groups`, so `[]` meant unfiltered access. Fixed and tested before the API shipped.
- **ACLs are enforced inside Qdrant's prefetch**, so restricted documents never enter the candidate pool, the reranker or the prompt. Neighbour expansion only adds chunks of documents already allowed.
- **Per-user token-bucket rate limits** return 429 with `Retry-After`. They are in-process, so each server instance enforces its own limit; a global limit across instances needs a shared store such as Redis.
- **Request logs** are one JSON line per request with request ID, user, status, timings, cost, coverage and citation count. They never contain question or answer text, which may hold confidential data. FastAPI's built-in telemetry `logs` feature is off: it would export exception messages, and it is incompatible with the installed OpenTelemetry version.
- **Input limits:** question/query ≤ 2,000 characters, search limit ≤ 50 (422 otherwise).
- **Query embeddings** have a 15 s timeout with retries (it was 300 s, which hung a test run after the laptop slept) and are cached in memory and on disk.

## Access-control eval (`evals/acl_eval.py`)
All 100 dev questions through the real API (real keys, real Qdrant), top 50 results each. Every result's `acl_groups` is read back from Qdrant independently and checked against the user's groups.

| User | Groups | Admin's results that are off-limits to this user | Restricted results returned |
|---|---|---:|---:|
| SRE engineer | 9 (SRE / incident / platform channels, GitHub, Linear, Drive, own mailbox) | 3,158 of 5,000 (63%) | **0** |
| Sales rep | 5 (sales, sales calls, go-to-market drive, own mailbox) | 3,777 of 5,000 (76%) | **0** |
| New hire | none | 4,313 of 5,000 (86%) | **0** |

The filter removes most of what admin would see, nothing restricted leaks through, and every user still gets a full result list for every question.

## Latency (`evals/latency_eval.py`, local laptop, 4 concurrent requests)
**`/search`** (200 requests on dev questions; query embeddings cached): 200/200 OK, 28.8 req/s.

| | p50 | p95 | p99 |
|---|---:|---:|---:|
| End to end (client) | 117 ms | 255 ms | 348 ms |
| Qdrant hybrid | 70 ms | 186 ms | |
| Docstore | 43 ms | 80 ms | |

An uncached question adds one embedding call (about 0.7–0.9 s).

**`/ask`** (50 held-out test questions never run before, so nothing is cached; timings only, no grading): 50/50 OK, 0 errors, $1.63 ($0.033 per question).

| | p50 | p95 | p99 |
|---|---:|---:|---:|
| End to end (client) | **8.8 s** | **23.4 s** | **31.4 s** |
| Answer generation (Sonnet 5.5) | 4.1 s | 17.9 s | |
| Rerank (Haiku 5.5) | 3.1 s | 4.5 s | |
| Query embedding (OpenRouter) | 0.7 s | 3.1 s | |
| Qdrant | 0.2 s | 0.3 s | |
| Docstore | 0.08 s | 0.15 s | |

## Gaps
- **Latency misses the PRD target** (p95 < 6 s, p99 < 10 s) by about 4×. Retrieval is about 0.3 s; the three model calls, run in sequence, are the rest. Answer generation dominates the tail: long multi-part answers, plus a second call when citation checks fail (about 21% of dev answers).
  - Options, cheapest first: stream the answer; cap answer length; embed the question in parallel with BM25; test a faster answer model, which needs a quality re-eval.
- These are laptop numbers (8 GB RAM, swapping). Server-side numbers on Cloud Run come in Phase 9.
- `/feedback` request ownership is tracked in memory, so it resets on restart and isn't shared across instances.
