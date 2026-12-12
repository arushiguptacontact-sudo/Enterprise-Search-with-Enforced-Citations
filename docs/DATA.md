# Data notes: EnterpriseRAG-Bench v1.0.0

Source: release zips from `onyx-dot-app/EnterpriseRAG-Bench` (`<source>_slice_NNNN.zip`, 110 files, 1.2 GB) plus `generated_data/uuid_index.json` from the repo. Loaders stream the zips directly; nothing is extracted.

## Corpus
| source | docs | tokens/doc p50 | p95 | structure |
|---|---:|---:|---:|---|
| slack | 285,605 | ~800 | ~1,340 | line 1 = channel; `user: message` lines (median 18 msgs) |
| gmail | 121,390 | ~1,780 | ~2,350 | thread of header blocks + bodies with `>` quoted replies (median 4 msgs) |
| linear | 35,308 | ~1,050 | ~1,620 | title, problem / goal / scope / acceptance criteria |
| google_drive | 25,108 | ~1,630 | ~2,250 | long-form docs; shared drives + personal folders |
| hubspot | 15,016 | ~690 | ~1,100 | CRM company record + activity timeline |
| fireflies | 10,173 | ~2,700 | ~3,890 | meeting summary, topics, action items, header, transcript |
| github | 8,052 | ~960 | ~1,490 | PR description + checklist |
| jira | 6,118 | ~1,220 | ~1,600 | issue summary, repro steps, resolution |
| confluence | 5,188 | ~2,170 | ~3,210 | wiki pages with `----`-underlined headings |
| **total** | **511,958** | | | **≈ 590M tokens** (cl100k estimate) |

`uuid_index.json` maps each doc id to its original folder path. That gives the Slack channel (37), Gmail mailbox owner (56), Confluence space (19), GitHub repo (24), Linear/Jira team, Drive shared drive, and Fireflies folder. These feed `container` metadata and the synthesized ACLs (`src/es/ingest/acl.py`).

## Questions
500 questions in 10 types, with 722 distinct gold docs (all resolve). `high_level` (10) and `info_not_found` (20) have no gold docs. Splits: dev 100 / test 400 / smoke 50 (a subset of dev), stratified by type with seed 13 (`data/splits.json`).

## Data-quality issues found and handled
1. **Escaped newlines (~15% of docs, every source):** bodies store `\n` as literal backslash-n. `unescape_newlines` fixes them only when escaped sequences outnumber real newlines, so code snippets keep their `\n`.
2. **Doc id collisions (4 ids):** the release reuses an id for two different documents (e.g. a Confluence incident review and a Jira ticket). One of them, `INT-7832`, is a gold doc. The copy whose filename matches `uuid_index.json` keeps the id; the other becomes `<id>__dup_<source>` and stays searchable but can't count as a gold hit.
3. **Naive email dates:** some `Date:` headers have no timezone. They are normalized to UTC.
4. **Sparse timestamps:** only Gmail and Fireflies have reliable dates (from headers and filenames). Slack filename numbers are not real epochs, so they are ignored.
5. **No real URLs:** citations use `erb://<source>/<container>/<slug>`, which is stable and human-readable.

Check: `python -m evals.verify_corpus`. This parses all 511,958 docs (~45 s), checks per-source counts against the index, gold resolution, and id uniqueness.
