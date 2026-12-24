# ADR 011: Full documents, and protecting search's top results

- **Status:** accepted. Defaults: `expand_docs_top=3`, `rerank_keep_top=2`.
- **Date:** 2026-12-25

## Context
41 of 96 answerable dev questions were not fully correct (ADR 008). For 17 of them no gold document was in Claude's context, and in 9 of those 17 the document was in the candidate pool but Haiku left it out. In others Claude had the right document but not the part that held the fact.

## Changes
1. **Protect search's top 2 results.** They always get a slot, whatever Haiku returns.
2. **Send the best 3 documents in full** (up to 10 chunks each, in reading order) instead of only the neighbouring chunks.
3. **Stop cutting passages short.** A 2,400-character limit was removing the end of 3% of gold-document chunks. It is now 5,000.

## Choosing what Haiku reads (`evals/rerank_selection.py`)
94 dev questions, identical candidate pools, share of gold docs in the 8 chosen chunks:

| Setting | Share | vs current (95% CI) | Better / worse | Rerank cost |
|---|---:|---|---:|---:|
| First 600 characters (current) | 0.763 | | | $0.003 |
| **600 characters, keep top 2** | **0.787** | +0.023 (0.000 to +0.055) | 3 / 0 | $0.003 |
| Whole passages | 0.788 | +0.025 (-0.028 to +0.082) | 9 / 5 | $0.008 |
| Whole passages, keep top 2 | 0.776 | +0.013 (-0.045 to +0.073) | 9 / 7 | $0.008 |

Whole passages were rejected: no clear gain, and reranking costs more than twice as much.

## Final answers
All 100 dev questions, paired with the ADR 008 run, 95% bootstrap intervals:

| Metric (96 answerable) | Before | After | Difference |
|---|---:|---:|---|
| Fully correct | 57.3% | **66.7%** | **+9.4 points** (+3.1 to +15.6); 10 gained, 1 lost |
| At least partially correct | 78.1% | 81.2% | +3.1 points (-3.1 to +9.4) |
| Reference facts covered | 71.3% | 79.5% | +7.8 points (+2.6 to +13.4) |
| Contradicts the reference | 9.4% | 9.4% | no change; 4 fixed, 4 new |
| Answered "not found" | 9 | 3 | |
| Unanswerable handled correctly | 4 of 4 | 4 of 4 | |
| Cost per question (answer + rerank) | $0.034 | $0.044 | |

The run cost $6.21. One grading failed and is counted as not correct.

## Caveats
- The changes were tested together, so their separate effects on answers are unknown. The earlier run also used `hnsw_ef=128` instead of 512 (ADR 010).
- They were designed from failures on these same dev questions, so the gain is likely to be smaller on new ones. The held-out result in ADR 010 predates them.
- Project-related questions are still 0 of 8 fully correct, with no improvement in facts covered.
- Cost per answer moves further from the PRD target of $0.03.

## Also fixed
The rerank cache and the text store shared one SQLite connection between threads, so simultaneous API requests could fail. Each is now thread-safe (`tests/test_threads.py`).
