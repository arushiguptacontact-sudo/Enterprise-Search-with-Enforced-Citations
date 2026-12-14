# ADR 010: Vector-search tuning, regression gate, and the held-out test

- **Status:** accepted. `hnsw_ef` 128 → 512; regression gate with noise-aware tolerances; configuration frozen and checked on held-out test questions.
- **Date:** 2026-12-15
- **Phase:** 8

## 1. HNSW and quantization (`evals/ann_sweep.py`, free)
Ground truth = exact dense top-50 per dev question (brute force over the float16 vectors). Each setting is scored on agreement with that list, plus gold-doc recall@10 from dense search alone.

| Setting | Agreement with exact top-50 | Gold docs in top 10 | p50 | p95 |
|---|---:|---:|---:|---:|
| Exact (ceiling) | 100% | 0.566 | 6,562 ms | 8,567 ms |
| ef=128, int8, rescore ×2 (previous) | 95.2% | 0.534 | 17 ms | 25 ms |
| **ef=512, int8, rescore ×2 (chosen)** | **99.4%** | **0.555** | **10 ms** | **13 ms** |
| ef=512, int8, rescore ×4 | 99.5% | 0.555 | 16 ms | 21 ms |
| ef=128, no quantization | 95.0% | 0.534 | 657 ms | 1,032 ms |
| ef=128, int8, no rescore | 92.9% | 0.534 | 3 ms | 3 ms |
| ef=32, int8, rescore ×1 | 86.4% | 0.495 | 111 ms | 467 ms |

- **`hnsw_ef=512` recovers most of the gap to exact search** (2.1 of the 3.2 points of gold recall) at no measurable latency cost. It is a search-time parameter, so no re-index was needed.
- **The int8 copies held in RAM are what make search fast.** Without them, every query reads float16 vectors from disk and is 40–60× slower on this machine, which validates ADR 004.
- **Rescoring matters at low `ef`** (×2 instead of ×1 adds 6 points of agreement at ef=32) but not at ef=512.
- **Not swept:** `m` and `ef_construct` need a full index rebuild.
- **Caveat:** settings ran in sequence on a warming disk cache, so later rows may look slightly faster than they are. Accuracy isn't affected.

## 2. Regression gate (`evals/gate.py`)
The gate runs the served retrieval path on the 50-question smoke set (a subset of dev) and compares against `evals/baselines/smoke.json`. Metrics: hybrid recall@10, hybrid MRR, gold docs in the 8 reranked chunks, rerank fallbacks. `--with-answers` adds paid answer grading.

**Measured noise:** re-running the identical configuration a minute after writing the baseline moved gold-in-context@8 by **−3.7 points** and hybrid MRR by +1.1 points. Search returned a slightly different candidate order, the rerank cache missed, and Haiku's ranking varies between calls even at temperature 0. A flat 2-point threshold would fail at random. So:
- deterministic search metrics: 2-point tolerance;
- LLM-dependent metrics: 6 points (context), 8 points (answers). These are provisional, based on one re-run.

CI has the gate job wired (`.github/workflows/ci.yml`) but off until Qdrant is hosted (Phase 9). Locally: `python -m evals.gate`.

## 3. Other ablations
| Question | Answer | Where |
|---|---|---|
| Fusion settings (RRF k, BM25 weight, depth, DBSF) | Not worth changing: +6.6 points at 8 chunks at best, none at 16, likely overfit | ADR 006 |
| Contextual header on chunks | Trade-off: +4 MRR, −4 recall@10 on Qwen 1024; kept | ADR 003 |
| Embedding dimensions (4096 vs 1024) | −4.3 recall@10 for Qwen at 1024; needed for disk | ADR 003 |
| Baseline chunker (fixed 512 tokens) vs source-aware | **Not run:** needs re-embedding the full corpus (~$6, ~5 GB disk) | open |

## 4. Final held-out test
Frozen configuration: Qwen3-Embedding-8B @ 1024 + BM25 hybrid (RRF, ef=512) → Claude Haiku 5.5 listwise rerank of the top 100 → 8 chunks + neighbours → Claude Sonnet 5.5 with prompt v2 and citation validation. Graded by Claude Opus 5.5.

**Sample:** the budget allowed 50 of the 400 test questions. They were drawn stratified by type with seed 2026 (`evals/baselines/test50_ids.txt`). The run stopped at its spending cap after **47**; 2 unanswerable questions and 1 high-level question were not reached. Spent: $2.57.

| Metric (47 test questions) | Test (95% bootstrap CI) | Dev, same config except ef=128 |
|---|---|---:|
| Fully correct | **66.0%** (53.2 to 78.7) | 57.3% |
| At least partially correct | 78.7% (66.0 to 89.4) | 78.1% |
| Contradicts the reference | **10.6%** (2.1 to 21.3) | 9.4% |
| Reference facts covered | 78.9% | 71.3% |
| Cites at least one gold doc | 89.1% | 89.5% |
| Generation errors | 0 | 0 |
| Latency p50 / p95 (laptop) | 10.8 s / 32.9 s | 12.3 s / 36.9 s |
| Answer + rerank cost per question | $0.039 | $0.034 |

| Type | n | Fully correct | Partial | Contradicted |
|---|---:|---:|---:|---:|
| basic | 18 | 16 | 1 | 0 |
| semantic | 12 | 7 | 1 | 2 |
| intra-document | 4 | 3 | 0 | 0 |
| project-related | 4 | 0 | 2 | 2 |
| constrained | 3 | 2 | 1 | 0 |
| completeness | 2 | 0 | 1 | 0 |
| conflicting info | 2 | 1 | 0 | 1 |
| miscellaneous | 2 | 2 | 0 | 0 |

## Reading the result
- Test is in line with dev, not worse. The decisions tuned on dev did not overfit, as far as 47 questions can show; the 9-point gap in fully correct is well inside the interval.
- **The PRD targets are not met:** fully correct 66% vs ≥ 80%, contradictions 10.6%, p95 latency 33 s vs < 6 s.
- **Project-related questions remain the weakest type** (0 of 4 fully correct, 2 contradicted; 0 of 8 on dev). They need facts from several documents.
- **Unanswerable-question handling is untested on the held-out set** (dev: 4 of 4).
- With n = 47 the interval is ±13 points. Grading all 400 test questions (about $20 more) would narrow it to about ±5.
