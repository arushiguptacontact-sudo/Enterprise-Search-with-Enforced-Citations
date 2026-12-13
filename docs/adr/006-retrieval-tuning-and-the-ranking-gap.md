# ADR 006: Retrieval tuning, and why ranking is the gap

- **Status:** accepted (keep current fusion). Next experiment: rerank a larger pool.
- **Date:** 2026-12-13
- **Phase:** 5–6

## Context
In the dev answer eval, a large share of wrong answers came from look-alike documents: the right document never reached Claude's context, so it answered from a similar one (e.g. 90 days instead of 30 for contractor access). This ADR checks whether cheaper retrieval changes fix that before paying for anything new.

## What we tested (free: cached query vectors, `evals/retrieval_variants.py`)
On 94 dev questions with gold docs, raw dense and BM25 top-200 lists were fetched once, then 41 fusion setups × 2 context-selection rules × 2 context sizes were scored on the share of gold docs in the chunks actually sent to Claude:

- RRF with k = 10 / 30 / 60, BM25 weight ×1 / 1.5 / 2 / 3, pool depth 50 / 100 / 200 per list
- DBSF (score-normalized fusion) with three BM25 weights
- "document first": the best chunk of each document before any document's second chunk

## Results
| Context | Current setup | Best variant | Difference (95% CI) | Better / worse |
|---|---:|---:|---|---:|
| 8 chunks | 0.639 | 0.705 (RRF k=30, BM25 ×2, depth 200, document first) | +0.066 (+0.011 to +0.126) | 8 / 2 |
| 16 chunks | 0.761 | 0.769 | +0.008 (−0.035 to +0.051) | 6 / 2 |

The best of 164 configurations on the same 94 questions overstates its gain (winner's curse). Several neighbouring settings land at about 0.69–0.70 at 8 chunks, so a small real gain from deeper pools is plausible. At 16 chunks there is none.

**Where the gold documents actually are:**

| | Top 50 | Top 200 |
|---|---:|---:|
| Dense | 0.668 | 0.775 |
| BM25 | 0.786 | 0.920 |
| Either list | 0.876 | **0.962** |

Only 2 of 94 questions have no gold document anywhere in either top-200 list.

## Decision
Keep the current fusion (Qdrant RRF, 50 + 50). The tuning gains are small, mostly vanish at 16 chunks, and are at risk of being overfitted to dev.

## What this tells us
Candidate generation is not the bottleneck: 96% of gold docs are in the top 200. Ordering is: the gold doc is found, but ranked below the cutoff. Fusion formulas only reshuffle two rankings that never read the question and the document together, so they can't separate a document from its near-duplicates. That needs a model that reads both, i.e. a reranker.

This also changes ADR 003's open question. Re-embedding with a stronger model would mainly raise dense top-200 recall (0.775), but the union is already at 0.962, so re-embedding is not the next step.

## Next
Rerank the top ~100–200 fused candidates, then send the best 8. Candidates:
1. **Claude Haiku 5.5 as a listwise reranker over short snippets.** About 2–4 s and well under $0.01 per question; testable on dev for about $0.50 with the existing OpenRouter key.
2. **Cohere Rerank 4.0 Pro.** Sub-second, the brief's named reranker; needs a key.
3. Local bge-reranker-v2-m3 is ruled out at this pool size: about 25 s per 50 passages on CPU (ADR 005).
