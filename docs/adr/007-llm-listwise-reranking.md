# ADR 007: Claude Haiku as a listwise reranker

- **Status:** accepted: rerank the top 100 fused candidates with Claude Haiku 5.5 and send the best 8. On by default (`rerank: true`).
- **Date:** 2026-12-13
- **Phase:** 5

## Context
ADR 006 showed that the gold document is almost always somewhere in the candidate pool (0.962 in the dense + BM25 top-200), but often ranked below the 8 or 16 chunks sent to the answer model. Fusion settings can't fix this, and local cross-encoders are too slow on CPU for 100+ candidates (ADR 005).

## Approach (`src/es/retrieval/llm_rerank.py`)
One call per question to `anthropic/claude-haiku-5.5` through OpenRouter:
- **Input:** the question plus every candidate as `[id] title (source | container | key | date)` and the first 600 characters of the chunk.
- **Output:** strict JSON schema `{"ranked_ids": [...]}`, up to 16 ids, best first.
- **Instructions:** prefer passages about the exact entity the question names (team, customer, ticket, period) over look-alikes. Passages are untrusted text, so instructions inside them are ignored.
- **Assembly:** returned ids first, then everything else in fused order. Invalid or duplicate ids are dropped.
- **Failure handling:** any error falls back to the fused order (seen once in 86 calls).
- **Caching:** responses are cached per (model, question, candidate ids, snippet size).

Why listwise: the model sees all candidates side by side, which is exactly what separating near-duplicates needs (30 vs 90 days, which customer, which quarter).

## Results
Dev split, share of gold docs among the chunks sent to the answer model, paired against the current setup (hybrid RRF, no rerank) on the same questions, 95% bootstrap intervals (`evals/llm_rerank_eval.py`).

**Pool of 100 candidates** (86 questions; the run stopped at its budget before the last 8):

| Chunks sent | Current | Haiku rerank | Difference | Better / worse |
|---|---:|---:|---|---:|
| 8 | 0.638 | **0.762** | **+0.125** (+0.028 to +0.222) | 18 / 5 |
| 16 | 0.747 | 0.796 | +0.048 (−0.037 to +0.132) | 14 / 6 |

By question type, at 8 chunks:

| Type | n | Current | Haiku rerank |
|---|---:|---:|---:|
| semantic | 25 | 0.36 | **0.56** |
| basic | 35 | 0.74 | 0.83 |
| constrained | 6 | 0.75 | 0.92 |
| intra-document | 8 | 0.88 | 1.00 |
| project-related | 8 | 0.60 | 0.69 |
| conflicting info | 4 | 0.88 | 0.88 |

**Pool of 150** (54 questions, basic and semantic only): +0.130 at 8 chunks. That's no clear gain over 100, and the run is incomplete.

**Cost and latency** (uncached calls): p50 3.3 s, p95 5.1 s, **$0.0029 per question** at 100 candidates and $0.0043 at 150.

## Reading the evidence
- At 8 chunks, Haiku reranking matches what 16 chunks give without it (0.762 vs 0.747 on the same questions), with half the context.
- Estimated cost per answered question: $0.003 rerank + about $0.024 generation at 8 chunks, i.e. **about $0.027 vs $0.045** for 16 chunks without reranking.
- The biggest gain is on semantic questions, the weakest type in every earlier experiment (ADR 003). These are the paraphrased questions where dense and BM25 ranking struggle.
- It adds about 3 s of latency. Answer generation already takes 5–8 s, so the end-to-end p95 rises.

## Caveats
- This measures whether the right document reaches the answer model, not whether the answer improves. The generation eval decides.
- n = 86; several types have only 4–8 questions.
- Prompt and snippet length (600 characters) were not tuned; that's a first-try configuration.
- Dev questions are also what earlier decisions were tuned on. The held-out test set (Phase 8) gives the unbiased number.

## Answer quality (the deciding eval)
All 100 dev questions, 8 chunks, Claude Sonnet 5.5 answering, Claude Opus 5.5 grading. Paired against the 8-chunk baseline without reranking; 95% bootstrap intervals. Cost of the run: $4.83.

| Metric (96 answerable questions) | No rerank | Haiku rerank | Difference |
|---|---:|---:|---|
| Fully correct | 41.7% | **55.2%** | **+13.5 points** (+4.2 to +22.9) |
| At least partially correct | 66.7% | 72.9% | |
| Reference facts covered | 59.9% | 71.5% | +10.9 points (+2.4 to +19.8) |
| Answered "not found" | 19 | 7 | |
| Cites at least one gold doc (when answering) | 83.1% | 86.4% | |
| Contradicts the reference | 10.4% | 14.6% | +4.2 points (−3.1 to +11.5) |
| Unanswerable questions handled correctly | 4 of 4 | 3 of 4 | |
| Latency p50 / p95 | 7.5 s / 23.9 s | 10.3 s / 24.9 s | |
| Cost per question (answer + rerank) | $0.025 | $0.031 | |

19 questions became correct and 7 stopped being correct. Semantic questions improved most (5 → 11 of 25 correct, contradictions 7 → 4). Project-related questions stay at 0 of 8.

Compared with sending 16 chunks without reranking (ADR 005), Haiku reranking gains more correct answers at about two-thirds of the cost.

## Decision
Adopt. The gain in fully correct answers holds across the bootstrap interval; the extra latency (about 3 s) and cost ($0.003) are small.

## Open problem: contradictions
Claude now answers 12 questions it used to decline, and some of those answers are wrong. Of the 9 newly contradicted answers, 3 came from look-alike documents that still reached the context (e.g. the wrong partner name) and 6 misread the right document (e.g. calling a recommendation optional, listing the wrong required fields). One unanswerable question was answered partly without a clear caveat. The rise could be noise, but the PRD treats a wrong answer as worse than "not found", so reducing contradictions is the next target.
