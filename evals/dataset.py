"""EnterpriseRAG-Bench questions + deterministic dev / test / smoke splits.

- dev  (100): used for every tuning decision
- test (400): touched once, at the end, with the chosen config
- smoke (50): a subset of dev for the CI regression gate

Splits are stratified by question_type so rare types (high_level, info_not_found) appear in
both dev and test. `python -m evals.dataset` writes data/splits.json and prints a summary.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from es.config import get_settings

Split = Literal["dev", "test", "smoke", "all"]
SEED = 13
DEV_FRACTION = 0.2
SMOKE_SIZE = 50

# Question types with no gold documents: retrieval metrics are skipped for these.
NO_GOLD_TYPES = {"high_level", "info_not_found"}


class Question(BaseModel):
    question_id: str
    question_type: str
    source_types: list[str]
    question: str
    expected_doc_ids: list[str]
    gold_answer: str
    answer_facts: list[str]

    @property
    def has_gold_docs(self) -> bool:
        return bool(self.expected_doc_ids)

    @property
    def should_abstain(self) -> bool:
        return self.question_type == "info_not_found"


def questions_path() -> Path:
    return get_settings().data_dir / "raw" / "questions.jsonl"


def splits_path() -> Path:
    return get_settings().data_dir / "splits.json"


def load_all() -> list[Question]:
    with questions_path().open() as f:
        return [Question.model_validate_json(line) for line in f if line.strip()]


def make_splits(questions: list[Question]) -> dict[str, list[str]]:
    rng = random.Random(SEED)
    by_type: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        by_type[q.question_type].append(q.question_id)

    dev: list[str] = []
    test: list[str] = []
    for qtype in sorted(by_type):
        ids = sorted(by_type[qtype])
        rng.shuffle(ids)
        n_dev = max(1, round(len(ids) * DEV_FRACTION))
        dev += ids[:n_dev]
        test += ids[n_dev:]

    smoke_pool = sorted(dev)
    rng.shuffle(smoke_pool)
    # Keep every type in smoke if possible: take one per type first, then fill.
    types = {q.question_id: q.question_type for q in questions}
    smoke: list[str] = []
    seen: set[str] = set()
    for qid in smoke_pool:
        if types[qid] not in seen:
            smoke.append(qid)
            seen.add(types[qid])
    smoke += [q for q in smoke_pool if q not in smoke][: SMOKE_SIZE - len(smoke)]
    return {"dev": sorted(dev), "test": sorted(test), "smoke": sorted(smoke)}


def load_split(split: Split = "dev") -> list[Question]:
    qs = load_all()
    if split == "all":
        return qs
    path = splits_path()
    if not path.exists():
        path.write_text(json.dumps(make_splits(qs), indent=1))
    ids = set(json.loads(path.read_text())[split])
    return [q for q in qs if q.question_id in ids]


def gold_doc_ids(questions: list[Question]) -> set[str]:
    return {d for q in questions for d in q.expected_doc_ids}


def main() -> None:
    qs = load_all()
    splits = make_splits(qs)
    splits_path().write_text(json.dumps(splits, indent=1))
    types = {q.question_id: q.question_type for q in qs}
    for name, ids in splits.items():
        c = Counter(types[i] for i in ids)
        print(f"{name:5} n={len(ids):3}  " + ", ".join(f"{k}={v}" for k, v in sorted(c.items())))
    print(f"gold docs: all={len(gold_doc_ids(qs))}")
    print(f"wrote {splits_path()}")


if __name__ == "__main__":
    main()
