# PRD: Enterprise Search with Enforced Citations

## Problem
Employees lose time hunting for answers spread across Slack, email, Jira, Confluence and Drive. Generic RAG chatbots answer confidently without showing where the answer came from, so people can't trust them for decisions.

## Users
- **Individual contributors** asking "what did we decide about X?" or "who owns Y?"
- **Managers / new hires** catching up on project history across tools.

## Goals
1. Answer natural-language questions using only company documents.
2. Back every claim with a citation the user can click through to the source.
3. Say "not found" instead of guessing.
4. Never surface a document the asker isn't allowed to see.

## Success metrics (held-out test split of EnterpriseRAG-Bench)
| Metric | Target | Why |
|---|---|---|
| Context recall @8 (after rerank) | ≥ 0.85 | The answer can't be right if the gold doc isn't retrieved |
| Context precision @8 | ≥ 0.60 | Less noise → fewer wrong citations, cheaper prompts |
| Factuality (LLM judge, binary correct) | ≥ 0.80 | Core quality |
| Citation validity | 100% ids resolve; ≥ 95% claims supported | The product's core promise |
| P95 / P99 end-to-end latency | < 6 s / < 10 s | Interactive use |
| Cost per query | < $0.03 | Viable at company scale |
| ACL leakage | 0 | Hard requirement |

Targets are first guesses. Phase 4 baselines will recalibrate them and the change will be recorded here.

## Non-goals (v1)
- Live connectors to real Slack/Google APIs (we ingest the benchmark dump; the loader interface is built so connectors can plug in later).
- Multi-turn chat memory.
- Fine-tuning embedding or reranking models.

## Risks
- Gold doc ids may not map cleanly to chunks → evaluate at document level.
- LLM-judge bias → spot-check 30 judgments by hand and report agreement.
- Vendor latency (rerank, LLM) dominates P99 → per-stage timing and fallbacks.
