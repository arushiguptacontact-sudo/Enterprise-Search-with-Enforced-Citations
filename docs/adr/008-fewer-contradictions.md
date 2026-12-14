# ADR 008: Fewer contradicted answers: stricter rules and neighbouring chunks

- **Status:** accepted. Default: prompt v2 and neighbour expansion for the top 4 chunks (max 14 chunks).
- **Date:** 2026-12-14
- **Phase:** 6

## Context
Haiku reranking (ADR 007) raised fully correct answers from 41.7% to 55.2% on dev, but contradicted answers rose from 10.4% to 14.6%. The PRD treats a wrong answer as worse than "not found". The 15 bad answers (14 contradicted, plus 1 unanswerable question answered without a caveat) fell into four patterns:

| Pattern | Count | Example | Cause |
|---|---:|---|---|
| Answer about the wrong thing | 7 | Another customer's latency targets; another sandbox's 30-day limit | Gold doc not in context; Claude presented a look-alike's facts, often after writing "the closest match is…" |
| "The source doesn't mention X" | 4 | "Does not mention any blocking issue" (it's in the next chunk of the same ticket) | Detail in an adjacent chunk that wasn't sent; the gap stated as a fact |
| Softened or blended details | 3 | "can be signed with cosign" instead of "recommends"; fields from another spec | Wording strength not kept; similar documents blended |
| Missing caveat | 1 | Unanswerable BIOS question answered with related facts only | No rule requiring the caveat |

## Changes
1. **Prompt v2** (`SYSTEM_V2` in `src/es/generation/prompt.py`):
   - Identify the exact entity the question is about and use only sources about that entity; a look-alike is not an answer.
   - Keep the source's wording strength (recommends / requires / optional / may / proposed).
   - Don't blend documents; when relevant sources disagree, say so.
   - Never state as a claim that the documents lack something.
   - The schema adds `coverage` (full / partial / none) and `missing`. Partial answers get a rendered caveat ("The documents I found don't cover …"); `none` becomes "not found". Citation validation is unchanged.
2. **Neighbour expansion** (`src/es/retrieval/expand.py`): for the first 4 chunks, add the previous and next chunk of the same document from the docstore, capped at 14 chunks in total.

## Results
All 100 dev questions, Haiku rerank, 8 ranked chunks, Sonnet 5.5 answering, Opus 5.5 grading. The first two columns are earlier runs on the same questions; differences are paired against the ADR 007 default, with 95% bootstrap intervals. The run cost $5.06 (it resumed after one network error).

| Metric | No rerank | Haiku rerank (ADR 007) | **v2 + neighbours** | Difference vs ADR 007 |
|---|---:|---:|---:|---|
| Fully correct (96 answerable) | 41.7% | 55.2% | **57.3%** | +2.1 points (−2.1 to +6.2); 4 gained, 1 lost |
| At least partially correct | 66.7% | 72.9% | **78.1%** | +5.2 points (0.0 to +10.4) |
| Reference facts covered | 59.9% | 71.5% | 71.3% | +0.6 points (−2.5 to +3.2) |
| **Contradicts the reference** | 10.4% | 14.6% | **9.4%** | **−5.2 points (−11.5 to +1.0)**; 7 fixed, 2 new |
| Unanswerable handled correctly | 4 of 4 | 3 of 4 | **4 of 4** | |
| Cites at least one gold doc | 83.1% | 86.4% | **89.5%** | |
| Answers needing a retry | | 31% | 21% | |
| Answer + rerank cost per question | $0.025 | $0.031 | $0.034 | |

By type, contradictions fell to zero for intra-document reasoning (2 → 0), conflicting info, constrained and project-related questions. Basic lost one fully correct answer (26 → 25): it gave both values but not the difference asked for.

19 answers carry the new caveat; 13 of them were partial or correct, so the caveat mostly marks incomplete answers rather than spoiling good ones.

**Latency:** the total p95 rose from 24.9 s to 36.9 s, but generation p95 barely changed (21.7 → 23.9 s). The increase is local Qdrant search (p95 4.2 → 22.3 s) on a memory-swapping laptop after a restart; normal search is under 60 ms (ADR 004). End-to-end latency is measured properly in Phase 7.

## Decision
Adopt both as defaults. The new rules improve correct and partially-correct answers and contradictions in the same direction, restore unanswerable handling to 4/4, and cost about $0.003 more per question. The contradiction drop just misses significance at n = 96, so the held-out test set (Phase 8) will confirm or refute it.

Prompt v1 stays available (`ES_PROMPT_VERSION=v1`) for comparison.

## What's left
6 of the 9 remaining contradicted answers had no gold document in context: the look-alike problem. Prompting can't fix that; it needs the right document to reach the model (retrieval).

Project-related questions are still 0 of 8 fully correct: they need facts gathered across several documents.
