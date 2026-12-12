# Architecture

```mermaid
flowchart LR
  subgraph Offline ingestion
    D[EnterpriseRAG-Bench dump<br/>Slack · Email · Jira · Confluence · Drive] --> L[Loaders → Document]
    L --> C[Source-aware chunker<br/>+ contextual header]
    C --> E1[OpenAI text-embedding-3-large<br/>dense]
    C --> E2[fastembed BM25<br/>sparse]
    E1 --> Q[(Qdrant<br/>named vectors dense + sparse<br/>payload: doc meta + ACL)]
    E2 --> Q
  end

  subgraph Online /ask
    U[User + groups] --> API[FastAPI]
    API --> QE[Embed query dense + sparse]
    QE --> H[Qdrant Query API<br/>prefetch dense 50 + sparse 50<br/>ACL filter → RRF]
    H --> R[Cohere Rerank 4.0 Pro<br/>top 8]
    R --> G[Claude Sonnet<br/>structured claims + source ids]
    G --> V[Citation validator<br/>ids · coverage · support<br/>retry once / abstain]
    V --> API
  end

  API -.traces.-> AZ[Arize]
```

## Request lifecycle
1. **Auth**: the API key maps to a user and their groups.
2. **Retrieve**: dense and sparse queries run as prefetches inside one Qdrant Query API call, filtered by ACL and fused with RRF.
3. **Rerank**: Cohere reranks the fused candidates. On timeout or error, the fused order is used.
4. **Generate**: Claude gets numbered `[S#]` source blocks and must return JSON claims, each with source ids.
5. **Validate**: citation checks run. If they fail, the model retries once with the errors fed back, then drops unsupported claims or abstains.
6. **Respond**: the answer text with `[n]` markers, a `citations[]` list, and per-stage timings and cost.

## Key modules
| Path | Responsibility |
|---|---|
| `src/es/ingest/` | load → normalize → chunk → embed → index |
| `src/es/retrieval/` | dense / sparse / hybrid search, rerank |
| `src/es/generation/` | prompt, structured answer, citation enforcement |
| `src/es/api/` | FastAPI app |
| `evals/` | retrieval, generation, latency evals and sweeps |
| `docs/adr/` | one record per design decision with eval evidence |
