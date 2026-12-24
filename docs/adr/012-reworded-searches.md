# ADR 012: Searching with reworded questions

- **Status:** accepted. Defaults: `rewrite_queries=true`, `rerank_top_n=16`.
- **Date:** 2026-12-25

## Context
After ADR 011, 12 of the 32 dev answers that were not fully correct had no gold document in context. Most were questions phrased nothing like the document that answers them.

## Change
1. **Rewording** (`src/es/retrieval/rewrite.py`): Claude Haiku writes likely keywords, a rephrased question, and a short imagined extract of the answering document. Each is searched with dense and BM25, and everything is merged with rank fusion, with the original question counted twice. The rewordings are used only for searching and never shown to the answer model. If rewording fails, search uses the original question alone.
2. **16 chunks instead of 8** go to the answer model, so newly found documents don't push others out.

The access filter is on every search. A test checks that rewordings can't return restricted documents.

## Does it find more? (`evals/rewrite_eval.py`)
94 dev questions, share of gold documents:

| | Original only | With rewordings | Difference (95% CI) | Better / worse |
|---|---:|---:|---|---:|
| In the 100 candidates | 0.882 | **0.928** | +0.046 (+0.012 to +0.090) | 6 / 0 |
| In 8 chunks after reranking | 0.792 | 0.820 | +0.028 (-0.025 to +0.083) | 8 / 4 |
| In 16 chunks after reranking | 0.804 | **0.888** | +0.096 (+0.044 to +0.155) vs 8 chunks, original only | 12 / 0 |

## Are the answers better?
90 of the 100 dev questions were graded before the credit ran out. The same 86 answerable questions in both runs:

| Metric | ADR 011 | With rewordings | Difference (95% CI) |
|---|---:|---:|---|
| Fully correct | 59 (68.6%) | **62 (72.1%)** | +3.5 points (-1.2 to +9.3); 4 gained, 1 lost |
| Reference facts covered | 78.4% | 81.6% | +3.2 points (-1.3 to +8.1) |
| Contradicts the reference | 8 | 7 | |
| Answered "not found" | 3 | 8 | |
| Unanswerable handled correctly | 4 of 4 | 4 of 4 | |
| Cost per question (answer + rerank) | $0.045 | $0.060 | |
| Latency p50 / p95 (laptop, 4 at a time) | 9.4 / 29.6 s | 12.0 / 37.9 s | |

All four gains are semantic questions (13 to 17 of 25 fully correct).

## Decision
Adopt, putting accuracy ahead of cost and speed. The gain in documents found is clear. The gain in answers is small and could be chance, but it points the same way, without more contradictions or invented answers to unanswerable questions.

Not graded: 10 questions (4 completeness, 3 constrained, 2 miscellaneous, 1 high-level). The previous setup gets 5 of them right, so this change would have to lose at least 4 of those 5 to end up behind.

## Caveats
- Tuned on the same dev questions it was measured on. The held-out result (ADR 010) predates ADR 011 and this change.
- It moves further from the PRD targets for cost ($0.03) and latency (p95 under 6 s). `ES_REWRITE_QUERIES=false` with `ES_RERANK_TOP_N=8` restores the cheaper setup.
- Project-related questions remain 0 of 8 fully correct. Each needs 6 to 17 separate facts.
