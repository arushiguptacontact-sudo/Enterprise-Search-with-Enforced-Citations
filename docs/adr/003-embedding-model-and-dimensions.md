# ADR 003: Embedding model and dimensions

- **Status:** accepted for now (Qwen3-Embedding-8B @ 1024). Revisit after reranking (Phase 5).
- **Date:** 2026-12-07
- **Phase:** 3–4

## Context
The brief names `text-embedding-3-large`. Embedding the full corpus (1,447,487 chunks, ~584M billed tokens) costs about **$80** through OpenRouter, which has no batch API, versus **$5.84** for `qwen/qwen3-embedding-8b` at $0.01/1M. Disk forces ≤ 1024 dims for the full index (ADR 004).

## What we measured
**1. Full index, dev split (94 questions with gold docs, 50 candidates):**

| mode | recall@10 | recall@20 | MRR |
|---|---:|---:|---:|
| dense (Qwen3-1024) | 0.544 | 0.590 | 0.456 |
| BM25 | 0.643 | 0.706 | 0.569 |
| hybrid RRF | **0.680** | **0.771** | **0.593** |

Dense is weaker than BM25 even on `semantic` questions (recall@10 0.36), where dense should be strongest.

**2. Ruling out query-side bugs** (dense recall@10, same index):

| variant | recall@10 |
|---|---:|
| our task instruction (current) | 0.534 |
| Qwen's generic web-search instruction | 0.515 |
| no instruction | 0.542 |
| exact search, no quantization | **0.565** |

Instruction wording doesn't matter (±3 points is noise at n=94). **HNSW + int8 costs about 3 points against exact search**, which is a tuning target for Phase 8 (`hnsw_ef`, oversampling, `m`).

**3. Model / dimension / header comparison on fixed pools.** Per question, the pool is Qwen dense top-50 + BM25 top-50 + all gold chunks: 8,972 chunks, about 97 per question. Every variant ranks the same pool. Cost $0.54 (`evals/embed_compare.py`).

| variant | recall@10 | MRR | semantic recall@10 |
|---|---:|---:|---:|
| Qwen3 4096, header | 0.587 | 0.476 | 0.360 |
| **Qwen3 1024, header (index)** | 0.544 | **0.487** | 0.360 |
| Qwen3 1024, no header | 0.588 | 0.443 | 0.280 |
| text-embedding-3-large 3072, header | **0.633** | 0.454 | **0.440** |
| text-embedding-3-large 1024, header | 0.628 | 0.461 | **0.440** |

## Reading the evidence
- **Truncation hurts Qwen3 (−4.3 recall@10, 4096→1024) but barely touches OpenAI (−0.5).** OpenAI's Matryoshka training holds up at 1024; Qwen's holds up less well on this data.
- **OpenAI-1024 beats Qwen3-1024 by about 8 points recall@10** and 8 points on semantic questions. MRR is similar, so OpenAI finds more of the gold docs, but the first hit isn't ranked higher.
- **Caveat: the pool favours OpenAI.** It contains Qwen's own top-50, which are Qwen's hardest negatives, but not OpenAI's. Getting OpenAI's hardest negatives would need a full OpenAI index. The real gap is probably smaller than 8 points.
- **The contextual header is a trade-off:** +4 MRR and +8 semantic recall, but −4 recall@10. Kept for now; the full ablation is in Phase 8.
- At n=94, one question ≈ 1 point of recall, so 4-point gaps are suggestive rather than conclusive.

## Decision
Keep **Qwen3-Embedding-8B @ 1024** in the full index for now, because:
1. Hybrid already recovers much of the gap: BM25 carries the codename- and jargon-heavy queries this benchmark is built around (dataset design principle 4).
2. A reranker reorders the top-50 candidates. If hybrid recall@50 is high, a better dense model mainly changes *which* candidates enter the pool, and the reranker evals will show whether that's the bottleneck.
3. An $80 re-embed is only justified by measured end-to-end gain, not by a biased subset gap.

## Revisit when
Phase 5 shows a recall ceiling from candidate generation (hybrid recall@50 is low on questions the reranker can't rescue). Then re-embed with `text-embedding-3-large` @ 1024: $40 via the OpenAI Batch API (`ES_PROVIDER=native`) or $80 via OpenRouter. The cached Qwen vectors stay for A/B comparison.
