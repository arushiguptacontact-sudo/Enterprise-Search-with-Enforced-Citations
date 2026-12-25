# Architecture

Two parts: an offline job that builds the search index once, and an API that answers questions from it. Every number here comes from a decision record in [adr/](adr/).

## Building the index

```mermaid
flowchart LR
  Z["Release files<br/>511,962 documents, 9 sources"] --> L["Loaders<br/>one document format"]
  L --> C["Source-aware chunker<br/>1,447,487 chunks"]
  C --> E["Dense vectors<br/>Qwen3-Embedding-8B, 1024-d"]
  C --> B["Sparse vectors<br/>BM25"]
  C --> D[("SQLite text store<br/>1.9 GB, compressed")]
  E --> Q[("Qdrant<br/>vectors, metadata,<br/>access groups")]
  B --> Q
```

1. **Load.** Slack, Gmail, Linear, Google Drive, HubSpot, Fireflies, GitHub, Jira and Confluence are parsed into one format. Email quotes are removed, and each document gets access groups based on where it lives (its channel, mailbox, repository or drive).
2. **Chunk.** Each source is split along its natural units: Slack by message windows, email by message, wikis by heading, tickets whole where they fit. A header with the source, title and date is added to each chunk before indexing ([ADR 002](adr/002-source-aware-chunking.md)).
3. **Embed.** Dense vectors come from Qwen3-Embedding-8B through OpenRouter, shortened from 4096 to 1024 dimensions. BM25 vectors are computed locally ([ADR 003](adr/003-embedding-model-and-dimensions.md)).
4. **Store.** Qdrant keeps float16 vectors on disk and int8 copies in memory for fast search. Chunk text lives in SQLite, not Qdrant ([ADR 004](adr/004-index-storage-layout.md)).

## Answering a question

```mermaid
flowchart TD
  U["Question + API key"] --> A["FastAPI<br/>key sets the user and access groups"]
  A --> W["Claude Haiku rewords the question<br/>keywords, rephrased, imagined extract"]
  W --> H["Qdrant hybrid search, 4 wordings<br/>dense + BM25, access filter on each"]
  H --> R["Claude Haiku reranks the top 100"]
  R --> S["Pick 16 chunks<br/>search's top 2 always kept"]
  S --> X["Send the best 3 documents in full"]
  X --> G["Claude Sonnet answers<br/>claims with source ids"]
  G --> V{"Citation checks pass?"}
  V -- "no, first try" --> G
  V -- "still no:<br/>drop those claims" --> O["Answer with citations,<br/>or 'not found'"]
  V -- yes --> O
```

| Step | What happens | If it fails | Why |
|---|---|---|---|
| **Identify** | The API key decides the user and their access groups. The request can't set them | 401, or 429 over the rate limit | [ADR 009](adr/009-api-access-control-and-latency.md) |
| **Reword** | Haiku writes three other versions of the question. They are used only to search, never shown to the answer model | Search uses the original question alone | [ADR 012](adr/012-reworded-searches.md) |
| **Search** | Each wording is searched by meaning (dense) and by keyword (BM25). Results are merged by rank, with the original counted twice | The request fails | [ADR 006](adr/006-retrieval-tuning-and-the-ranking-gap.md), [ADR 010](adr/010-tuning-gate-and-final-test.md) |
| **Rerank** | Haiku reads the first 600 characters of the top 100 results and orders the useful ones | Search order is used | [ADR 007](adr/007-llm-listwise-reranking.md) |
| **Select** | 16 chunks are chosen. Search's own top 2 always get a place | | [ADR 011](adr/011-full-documents-and-protected-results.md) |
| **Expand** | The best 3 documents are sent in full, up to 10 chunks each | | [ADR 011](adr/011-full-documents-and-protected-results.md) |
| **Answer** | Sonnet returns JSON: claims with source ids, how much of the question is covered, and what is missing | 502, never a made-up "not found" | [ADR 008](adr/008-fewer-contradictions.md) |
| **Check** | See below | One retry, then the bad claims are dropped | |

### Citation checks
Plain code, with no extra model call (`src/es/generation/citations.py`). Each claim must:
- cite at least one source, and only sources that were actually sent;
- contain no number, date or identifier that is missing from the sources it cites;
- share at least half of its key terms with those sources.

If no claim survives, the answer becomes "I couldn't find this in the documents available to you." These checks show that a cited source contains the claim's details. They can't tell whether it was the right document to use.

## Access control
- Groups come only from the API key. A key with no groups sees company-wide documents only.
- The filter runs inside Qdrant on every search, including the reworded ones, so restricted text never reaches the reranker or the answer model.
- Sending a full document only adds text from a document the user could already see.
- The dataset has no permissions of its own, so the groups are generated from each document's location.

In a test of 15,000 `/search` results across three users, none were restricted ([ADR 009](adr/009-api-access-control-and-latency.md)).

## Models

| Job | Model | Through |
|---|---|---|
| Embeddings | Qwen3-Embedding-8B | OpenRouter |
| Rewording and reranking | Claude Haiku 5.5 | OpenRouter |
| Answers | Claude Sonnet 5.5 | OpenRouter |
| Grading (evals only) | Claude Opus 5.5 | OpenRouter |
| Keyword vectors | BM25 | runs locally |

## Running it

| | Local (used for every result so far) | Cloud (scripts written, not deployed) |
|---|---|---|
| API | uvicorn | Cloud Run, scales to zero |
| Qdrant | native binary, localhost only | Qdrant Cloud |
| Chunk text | SQLite | in Qdrant, so the container holds no data |
| Secrets | `.env` | Secret Manager |

**Observability:** when Arize keys are set, each `/ask` is traced step by step. Traces include question and answer text, so use them with that in mind. The API's own logs record the user, status, timings and cost, but never question or answer text.

## Known limits
- **Speed:** a typical answer takes about 16 seconds on a laptop. Most of that is the model calls, which run one after another.
- **Questions needing many facts from several documents** are usually answered only in part ([ADR 013](adr/013-second-held-out-test.md)).
- **Look-alike documents** can still be mistaken for the right one.
- **Rate limits and feedback ownership** are kept in memory, so each server instance has its own.

## Where things are

| Path | Contents |
|---|---|
| `src/es/ingest/` | loaders, access groups, chunking, embedding, indexing, cloud upload |
| `src/es/retrieval/` | rewording, search, reranking, document expansion |
| `src/es/generation/` | prompts, answer generation, citation checks |
| `src/es/api/` | endpoints, API keys, rate limits, and the local demo page |
| `src/es/pipeline.py` | the question-answering steps in order |
| `src/es/config.py` | every setting, with the reason for its value |
| `evals/` | retrieval, answer, access and latency tests, and the regression gate |
| `scripts/` | start Qdrant, deploy to Cloud Run |
| `docs/adr/` | one record per decision, with its measurements |
