# ADR 013: Second held-out test

- **Status:** final measurement of the ADR 012 configuration
- **Date:** 2026-12-25

## Why
The first held-out test (ADR 010) predates full documents (ADR 011) and reworded searches (ADR 012). Both were designed from dev failures, so dev scores can't show how well they carry over.

## Sample
50 test questions, drawn by type with seed 2027 (`evals/baselines/test50_b_ids.txt`). None had been graded or used for tuning, and none overlap with the first test. The configuration was fixed beforehand and the test was run once. All 50 were graded, for $3.54.

## Results
| Metric | First test (ADR 010 setup) | **Second test (current setup)** |
|---|---|---|
| Fully correct | 66.0%, 31 of 47 (53 to 79) | **81.2%, 39 of 48** (69 to 92) |
| At least partially correct | 78.7% | 93.8% |
| Contradicts the reference | 10.6%, 5 of 47 | **2.1%, 1 of 48** (0 to 6) |
| Reference facts covered | 78.9% | 91.7% |
| Unanswerable handled correctly | not reached | 2 of 2 |
| Cites at least one gold document, when it answers | 89.1% | 100% |
| Cost per question (answer + rerank) | $0.039 | $0.053 |
| Latency p50 / p95 (laptop) | 10.8 / 32.9 s | 15.9 / 29.1 s (3 at a time) |

Brackets are 95% bootstrap intervals, in percent.

| Type | Fully correct |
|---|---:|
| basic | 17 of 18 |
| semantic | 8 of 12 |
| intra-document | 4 of 4 |
| constrained | 3 of 3 |
| completeness, conflicting info, miscellaneous | 2 of 2 each |
| high-level | 1 of 1 |
| project-related | **0 of 4** |

## Reading the result
- The point estimate passes the PRD target of 80%, but the interval runs from 69% to 92%, so the test does not prove the system is above it.
- **81% is probably a little lucky.** The same configuration scored 72% on the 86 dev questions graded with it, and dev is the set it was tuned on. The true figure is likely to be in the 70s.
- The two tests used different questions, so the 15-point difference is not a paired comparison (95% interval -2 to +32). The paired evidence that the changes helped is on dev, in ADR 011 and ADR 012.
- Project-related questions are the clear weak spot: 0 of 16 fully correct across dev and both tests. All 4 here were partly correct, covering 50% to 77% of the facts.
- Cost and latency are above the PRD targets ($0.03, p95 under 6 s).
- Answers are graded by a model (Claude Opus 5.5), not checked by hand.
