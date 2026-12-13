# ADR 005: Reranking vs. sending more context

- **Status:** proposed: no reranker, 16 chunks of context. The generation eval supports it only partly, so the default stays at 8 chunks for now.
- **Date:** 2026-12-13
- **Phase:** 5

## Context
At 8 chunks with no reranker, about a third of gold documents never reach Claude's context. Two ways to fix that: reorder the top 50 candidates with a reranker, or send Claude more of them.

## What we measured
Dev split, 94 questions with gold docs, hybrid retrieval, 50 candidate chunks.

**Share of gold docs that reach Claude** (recall over the chunks actually sent):

| Setup | 8 chunks | 16 chunks |
|---|---:|---:|
| No reranker | 0.639 | **0.750** |
| bge-reranker-v2-m3 (int8, local) | 0.723 | 0.756 |

Paired differences, 95% bootstrap intervals:

| Comparison | Difference | 95% CI | Questions better / worse |
|---|---:|---|---:|
| bge vs none, 8 chunks | +0.084 | +0.021 to +0.155 | 10 / 5 |
| 16 vs 8 chunks, no reranker | **+0.111** | +0.053 to +0.176 | 12 / 0 |
| bge vs none, 16 chunks | +0.005 | −0.030 to +0.043 | 2 / 3 |

**Ranking quality, at document level:**

| Reranker | Pool | Recall@10 | MRR | Time per 50 passages (p50, this Mac's CPU) |
|---|---:|---:|---:|---:|
| none | 50 | 0.680 | 0.599 | – |
| MiniLM-L12 | 50 | 0.655 | 0.575 | 5 s |
| bge-reranker-v2-m3 | 50 | **0.743** | **0.711** | 25 s |

Cohere Rerank 4.0 Pro has **not been tested**: no API key was available.

## Reading the evidence
- bge is a better ranker than the fused order. It mostly helps when only 8 chunks are sent.
- At 16 chunks the benefit disappears: the gold docs bge would have promoted are already included.
- MiniLM makes results worse. It is trained on web search and lifts look-alike documents.
- The 50-candidate pool holds 0.811 of gold docs. From 0.750, even a perfect reranker could add at most about 6 points at 16 chunks.

## Proposed decision
Send **16 chunks, no reranker**. It matches bge without adding about 25 s per query. The cost is more input tokens per question.

Keep the reranker interface (`es.retrieval.rerank`), off by default.

## Answer quality check
The 76 dev questions graded at both sizes (the run stopped at its budget). Differences are paired, with 95% bootstrap intervals.

| Metric | 8 chunks | 16 chunks | Difference |
|---|---:|---:|---|
| Fully correct | 31 | 36 | +6.6 points (0.0 to +14.5) |
| Reference facts covered | 55.9% | 63.8% | +8.0 points (+2.0 to +14.6) |
| Contradicts the reference | 10 | 13 | +3.9 points (−3.9 to +11.8) |
| Answered "not found" | 16 | 8 | |
| Generation cost per question | $0.024 | $0.045 | |

More context gives more complete answers at almost twice the generation cost. It may also add wrong answers, though that difference is within noise.

In 7 of the 13 contradicted answers, no gold document was in context at all: Claude answered from a look-alike document. The citation checks can't catch this, because the cited source really does say what the claim says. It is simply the wrong document.

**Still missing:** completeness, conflicting-info, constrained, high-level, miscellaneous and unanswerable questions have not been graded at 16 chunks. The unanswerable ones matter most, since more look-alike text could make Claude answer when it shouldn't.

## Caveats
- n = 94, and several question types have only 4–8 questions.
- MiniLM was scored on a run that fetched 100 candidates per query, which changes the fused list slightly (no-reranker recall@10 was 0.690 there, against 0.680 here).
- The bge p95 time is not reported: the laptop slept during the run.

## Revisit when
- A Cohere key is available. It could still win by matching 16-chunk recall with 8 chunks, which would cut token cost.
- Recall of the 50-candidate pool becomes the limit. That needs better retrieval (ADR 003), not reranking.
