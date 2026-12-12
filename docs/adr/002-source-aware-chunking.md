# ADR 002: Source-aware chunking with contextual headers

- **Status:** accepted (structure); chunk size pending retrieval evals (Phase 8)
- **Date:** 2026-12-06
- **Phase:** 2

## Context
511,962 docs across 9 sources with very different shapes: chat threads, email threads with quoted replies, long wiki pages, short tickets and CRM records. A single fixed window cuts Slack conversations mid-exchange, re-embeds quoted email text, and mixes unrelated wiki sections.

## Decision
| source | unit | why |
|---|---|---|
| slack | windows of 15 messages, 2 overlap (line split if > 1.6× budget) | keeps question-answer exchanges together |
| gmail | thread messages, quotes stripped, packed to 500 tokens, no overlap | each mail is self-contained; quotes are pure duplication |
| confluence, google_drive, fireflies | heading sections packed to 500 tokens, heading kept inline, path in header | answers live under headings; siblings give context |
| jira, linear, github, hubspot | whole record up to 800 tokens, else paragraph split, 15% overlap | records read as one unit |

Every chunk gets a **contextual header**, `source | container | key | title | date` plus `Section: A > B`. The header is embedded and BM25-indexed but not shown in citations. Internal codenames and ticket keys often appear only in titles, so without the header, chunk 4 of a document doesn't know what document it belongs to.

## Evidence so far
First version: every heading became its own section, and only sections under 80 tokens were merged. Confluence came out at **9.1 chunks/doc averaging 274 tokens**: lots of tiny fragments, 60% more vectors, and less context per hit. Packing sibling sections up to the budget gave:

| source | chunks/doc | avg tokens |
|---|---:|---:|
| confluence | 9.10 → **5.63** | 274 → **424** |
| fireflies | 7.06 | 461 |
| google_drive | 4.25 | 418 |
| gmail | 3.99 | 377 |
| linear | 2.72 | 449 |
| slack | 2.09 | 451 |

Full corpus: **1,447,487 chunks, 614M embedding tokens**, largest chunk 1,340 tokens.

## Pending (Phase 4 / 8)
- Baseline (fixed 512 / 64, no header) vs source-aware: context recall/precision on dev.
- With vs without contextual header (ablation).
- Chunk budget 300 / 500 / 800 for long-form sources.
