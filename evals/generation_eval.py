"""Generation eval: `python -m evals.generation_eval --split dev [--limit N] [--budget 6]`.

Per question: run the full pipeline (ask), then score:
- factuality: Claude judge (judge_model) compares the answer with the benchmark's
  `answer_facts`. Each fact is supported / contradicted / missing, plus an overall verdict.
  fact_recall = supported / total facts; correct = verdict == "correct".
- hallucination: the judge lists answer statements contradicted by or absent from the gold
  answer (unsupported additions).
- citation validity: share of cited docs that are gold docs (precision vs. gold labels), plus
  "grounded": at least one gold doc cited when the answer isn't an abstention.
- abstention: for info_not_found questions, did the answer abstain or clearly caveat?
- cost / latency: billed generation + judge cost, per-stage timings.

Spend is capped with --budget (USD, generation + judge, billed figures from OpenRouter).
Results: results/generation_<run>.jsonl (per question) + a summary row in generation_runs.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openai

from es.config import get_settings
from es.pipeline import ask
from es.providers import chat_client, model_id
from evals.dataset import Question, load_split
from evals.rerank_selection import key_usage
from evals.retrieval_eval import cached_query_vector, config_snapshot, git_sha

JUDGE_SYSTEM = """You grade answers from an enterprise search assistant against a reference.
Be strict and literal. Judge only meaning, not wording or style. Citation markers like [1] are \
not part of the content."""

JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "grade",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "fact": {"type": "string"},
                            "status": {
                                "type": "string",
                                "enum": ["supported", "contradicted", "missing"],
                            },
                        },
                        "required": ["fact", "status"],
                    },
                },
                "unsupported_statements": {"type": "array", "items": {"type": "string"}},
                "verdict": {
                    "type": "string",
                    "enum": ["correct", "partially_correct", "incorrect"],
                },
                "reason": {"type": "string"},
            },
            "required": ["facts", "unsupported_statements", "verdict", "reason"],
        },
    },
}

ABSTAIN_JUDGE = """For this question the correct behaviour is to say the information is not \
available in the documents (optionally sharing related information with a clear caveat). \
Return verdict "correct" if the answer clearly states or caveats that the specific information \
asked for is not available, "incorrect" if it presents an answer as if the information were \
found. Leave "facts" empty."""


def judge(q: Question, answer_text: str) -> tuple[dict, float]:
    s = get_settings()
    if q.should_abstain or not q.answer_facts:
        user = (
            f"{ABSTAIN_JUDGE}\n\nQuestion: {q.question}\n\nReference guidance: "
            f"{q.gold_answer}\n\nAnswer to grade:\n{answer_text}"
        )
    else:
        facts = "\n".join(f"- {f}" for f in q.answer_facts)
        user = (
            f"Question: {q.question}\n\nReference answer: {q.gold_answer}\n\n"
            f"Reference facts (grade each one against the answer):\n{facts}\n\n"
            f"Answer to grade:\n{answer_text}\n\n"
            "For each reference fact: supported (answer states it), contradicted (answer "
            "states something incompatible), or missing. List any answer statements that are "
            "factual claims contradicting the reference or not present in it. Verdict: correct "
            "= all key facts supported and nothing contradicted; partially_correct = some "
            "supported, none contradicted; incorrect = contradiction or nothing useful."
        )
    r = chat_client().chat.completions.create(
        model=model_id(s.judge_model),
        messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
        response_format=JUDGE_SCHEMA,
        max_tokens=3000,  # long multi-fact grades overflowed 1200 and truncated the JSON
        temperature=0,
        extra_body={"usage": {"include": True}} if s.provider == "openrouter" else {},
    )
    cost = float((getattr(r.usage, "model_extra", None) or {}).get("cost") or 0.0)
    try:
        return json.loads(r.choices[0].message.content or "{}"), cost
    except json.JSONDecodeError as e:  # never crash a paid run on one bad grade
        return {
            "facts": [],
            "unsupported_statements": [],
            "verdict": "judge_error",
            "reason": f"judge output not valid JSON: {e}",
        }, cost


def score_row(q: Question, res: dict, grade: dict) -> dict:
    gold = set(q.expected_doc_ids)
    cited = [c["doc_id"] for c in res["citations"]]
    facts = grade.get("facts", [])
    n_sup = sum(f["status"] == "supported" for f in facts)
    n_con = sum(f["status"] == "contradicted" for f in facts)
    return {
        "question_id": q.question_id,
        "type": q.question_type,
        "verdict": grade.get("verdict"),
        "correct": grade.get("verdict") == "correct",
        "fact_recall": n_sup / len(facts) if facts else None,
        "contradictions": n_con,
        "unsupported": len(grade.get("unsupported_statements", [])),
        "abstained": res["abstained"],
        "gen_error": res["error"],
        "n_citations": len(cited),
        "cited_gold_precision": (sum(d in gold for d in cited) / len(cited))
        if cited and gold
        else None,
        "grounded": (any(d in gold for d in cited)) if gold and not res["abstained"] else None,
        "context_has_gold": bool(gold & set(res["context_doc_ids"])) if gold else None,
        "attempts": res["attempts"],
        "dropped_claims": len(res["dropped_claims"]),
        "gen_cost_usd": res["cost_usd"],
        "rerank_cost_usd": res.get("rerank_cost_usd", 0.0),
        "rerank_fallback": bool(res["rerank"].get("fallback")),
        "timings_ms": res["timings_ms"],
        "answer": res["answer"],
        "judge_reason": grade.get("reason", ""),
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def summarize(rows: list[dict]) -> dict:
    nf = [r for r in rows if r["type"] == "info_not_found"]
    answerable = [r for r in rows if r["type"] != "info_not_found"]
    tot = [r["timings_ms"].get("total", 0) for r in rows]
    tot.sort()
    by_type = {}
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in rows if r["type"] == t]
        by_type[t] = {
            "n": len(rs),
            "correct": _mean([r["correct"] for r in rs]),
            "fact_recall": _mean([r["fact_recall"] for r in rs]),
        }
    return {
        "n": len(rows),
        "correct_rate": _mean([r["correct"] for r in answerable]),
        "partially_or_better": _mean(
            [r["verdict"] in ("correct", "partially_correct") for r in answerable]
        ),
        "fact_recall": _mean([r["fact_recall"] for r in answerable]),
        "contradiction_rate": _mean([r["contradictions"] > 0 for r in answerable]),
        "unsupported_rate": _mean([r["unsupported"] > 0 for r in answerable]),
        "abstain_rate_answerable": _mean([r["abstained"] for r in answerable]),
        "info_not_found_correct": _mean([r["correct"] for r in nf]),
        "grounded_rate": _mean([r["grounded"] for r in rows]),
        "cited_gold_precision": _mean([r["cited_gold_precision"] for r in rows]),
        "context_has_gold": _mean([r["context_has_gold"] for r in rows]),
        "gen_errors": sum(bool(r.get("gen_error")) for r in rows),
        "retry_rate": _mean([r["attempts"] > 1 for r in rows]),
        "claims_dropped_rate": _mean([r["dropped_claims"] > 0 for r in rows]),
        "latency_p50_ms": round(statistics.median(tot), 1) if tot else None,
        "latency_p95_ms": round(tot[int(len(tot) * 0.95)], 1) if tot else None,
        "gen_cost_per_q": _mean([r["gen_cost_usd"] for r in rows]),
        "by_type": by_type,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget", type=float, default=6.0, help="USD cap for gen + judge")
    ap.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--workers", type=int, default=4, help="questions in flight")
    ap.add_argument("--resume", default="", help="per-question jsonl from an interrupted run")
    ap.add_argument("--ids", default="", help="comma-separated question ids (targeted re-runs)")
    a = ap.parse_args()
    s = get_settings()
    qs = load_split(a.split)
    if a.ids:
        by_id = {q.question_id: q for q in qs}  # keep the given order: it decides what a
        qs = [by_id[i] for i in a.ids.split(",") if i in by_id]  # budget stop leaves out
    if a.limit:
        qs = qs[: a.limit]
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_path = s.results_dir / f"generation_{run_id}.jsonl"
    spent, rows = 0.0, []
    if a.resume:  # continue an interrupted run: keep its rows, file and spend
        out_path = Path(a.resume)
        rows = [json.loads(line) for line in out_path.read_text().splitlines() if line.strip()]
        spent = sum(
            r["gen_cost_usd"] + r.get("rerank_cost_usd", 0.0) + r.get("judge_cost_usd", 0.0)
            for r in rows
        )
        run_id = out_path.stem.removeprefix("generation_")
        print(f"resuming {out_path.name}: {len(rows)} done, ${spent:.3f} spent")
    done = {r["question_id"] for r in rows}
    todo = [q for q in qs if q.question_id not in done]
    key_start, prior, lock = key_usage(), spent, threading.Lock()
    stop = threading.Event()

    def work(q: Question) -> None:
        nonlocal spent
        if stop.is_set():
            return
        try:
            res = ask(
                q.question, rerank=a.rerank, dense_vector=cached_query_vector(q.question)
            ).to_dict()
            grade, judge_cost = judge(q, res["answer"])
        except openai.APIStatusError as e:
            if e.status_code in (402, 403):  # out of credit or key limit: the rest would fail too
                stop.set()
            raise
        row = score_row(q, res, grade)
        row["judge_cost_usd"] = judge_cost
        with lock:
            spent += res["cost_usd"] + res.get("rerank_cost_usd", 0.0) + judge_cost
            rows.append(row)
            with out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            # The key's own usage also counts retried calls, which responses don't report.
            billed = prior + key_usage() - key_start
            if max(spent, billed) >= a.budget:
                stop.set()
            print(
                f"[{len(rows)}/{len(qs)}] {q.question_id} {q.question_type:24} "
                f"verdict={row['verdict']:17} grounded={row['grounded']} "
                f"spent=${spent:.3f} billed=${billed:.3f}",
                flush=True,
            )

    with ThreadPoolExecutor(a.workers) as ex:
        failures = [(q, f.exception()) for q, f in [(q, ex.submit(work, q)) for q in todo]]
    for q, err in failures:
        if err:
            print(f"FAILED {q.question_id}: {type(err).__name__}: {str(err)[:150]}")
    if stop.is_set():
        print(f"stopped at ${spent:.3f} after {len(rows)} questions (budget or credit); --resume")

    summ = {
        "run_id": run_id,
        "git_sha": git_sha(),
        "split": a.split,
        "config": {
            **config_snapshot(),
            "gen_model": s.gen_model,
            "judge_model": s.judge_model,
            "rerank": s.rerank if a.rerank is None else a.rerank,
            "top_k": s.rerank_top_n,
            "prompt_version": s.prompt_version,
            "expand_neighbors_top": s.expand_neighbors_top,
            "max_context_chunks": s.max_context_chunks,
            "rerank_keep_top": s.rerank_keep_top,
            "expand_docs_top": s.expand_docs_top,
            "rewrite_queries": s.rewrite_queries,
            "ids": a.ids or None,
        },
        "spent_usd": round(spent, 4),
        **summarize(rows),
    }
    with (s.results_dir / "generation_runs.jsonl").open("a") as f:
        f.write(json.dumps(summ) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
