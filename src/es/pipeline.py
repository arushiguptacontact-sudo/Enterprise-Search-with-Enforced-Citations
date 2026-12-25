"""End-to-end question answering: `python -m es.pipeline "question" [--groups slack:eng-ml]`.

retrieve (hybrid, ACL-filtered) -> rerank (optional, falls back to fused order) ->
top-k chunks -> generate structured claims -> validate citations -> render.
Each stage is timed and traced (es.tracing); generation cost comes from OpenRouter usage.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from es.config import get_settings
from es.generation.answer import Answer, generate
from es.generation.prompt import build_sources
from es.retrieval.expand import expand_documents, expand_neighbors
from es.retrieval.rerank import rerank_hits
from es.retrieval.rewrite import rewrite
from es.retrieval.search import Hit, search
from es.tracing import init_tracing, span


@dataclass
class AskResult:
    question: str
    answer: Answer
    context: list[Hit]
    timings_ms: dict = field(default_factory=dict)
    rerank: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        a = self.answer
        return {
            "question": self.question,
            "answer": a.text,
            "abstained": a.abstained,
            "coverage": a.coverage,
            "missing": a.missing,
            "error": a.error,
            "citations": [asdict(c) for c in a.citations],
            "dropped_claims": a.dropped,
            "attempts": a.attempts,
            "cost_usd": round(a.cost_usd, 6),
            "rerank_cost_usd": round(self.rerank.get("cost_usd", 0.0), 6),
            "tokens": a.tokens,
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
            "rerank": self.rerank,
            "context_doc_ids": list(dict.fromkeys(h.doc_id for h in self.context)),
        }


def ask(
    question: str,
    groups: list[str] | None = None,
    rerank: bool | None = None,
    top_k: int | None = None,
    candidates: int | None = None,
    dense_vector: list[float] | None = None,
    progress: Callable[[str], None] | None = None,
) -> AskResult:
    """`progress` is called with the name of each step as it starts (the demo page shows it)."""
    step = progress or (lambda name: None)
    s = get_settings()
    init_tracing()
    rerank = s.rerank if rerank is None else rerank
    top_k = top_k or s.rerank_top_n
    candidates = candidates or (s.rerank_pool if rerank else s.prefetch_k)
    t: dict[str, float] = {}
    t0 = time.perf_counter()

    with span("ask", kind="CHAIN", **{"input.value": question}) as root:
        with span("retrieve", kind="RETRIEVER", **{"input.value": question}):
            words = None
            if s.rewrite_queries and rerank:
                step("reword")
                t1 = time.perf_counter()
                words = rewrite(question)
                t["rewrite"] = (time.perf_counter() - t1) * 1000
            step("search")
            res = search(
                question,
                mode=s.retrieval_mode,
                limit=candidates,
                groups=groups,
                with_text=True,
                dense_vector=dense_vector,
                rewording=words,
            )
        t.update({f"retrieve.{k}": v for k, v in res.timings_ms.items()})

        rr_info: dict = {"enabled": rerank}
        if rerank:
            step("rerank")
            t1 = time.perf_counter()
            with span("rerank", kind="RERANKER", model=s.reranker):
                context, info = rerank_hits(question, res.hits, top_n=top_k)
            rr_info.update(info)
            t["rerank"] = (time.perf_counter() - t1) * 1000
        else:
            context = res.hits[:top_k]

        if s.expand_docs_top:
            t2 = time.perf_counter()
            context = expand_documents(context, s.expand_docs_top, s.max_chunks_per_doc)
            t["expand"] = (time.perf_counter() - t2) * 1000
        elif s.expand_neighbors_top:
            t2 = time.perf_counter()
            context = expand_neighbors(context, s.expand_neighbors_top, s.max_context_chunks)
            t["expand"] = (time.perf_counter() - t2) * 1000

        step("answer")
        with span("generate", kind="LLM", model=s.gen_model):
            answer = generate(question, build_sources(context))
        t["generate"] = answer.timings_ms.get("llm", 0.0)
        t["total"] = (time.perf_counter() - t0) * 1000
        root.set_attribute("output.value", answer.text)
        root.set_attribute("es.abstained", answer.abstained)
        root.set_attribute("es.cost_usd", answer.cost_usd)
    return AskResult(
        question=question, answer=answer, context=context, timings_ms=t, rerank=rr_info
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--groups", default="", help="comma-separated ACL groups (default: admin)")
    ap.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    a = ap.parse_args()
    r = ask(
        a.question, groups=a.groups.split(",") if a.groups else None, rerank=a.rerank, top_k=a.top_k
    )
    print(json.dumps(r.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()
