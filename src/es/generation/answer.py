"""Structured, citation-enforced answer generation.

generate() -> strict JSON-schema output (claims + source ids) -> validate -> (one retry with errors as
feedback) -> drop claims that still fail -> abstain if nothing valid remains -> render.

The rendered answer is built only from validated claims, so every [n] marker the user sees
maps to a retrieved source that contains the claim's numbers and key terms.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from es.config import get_settings
from es.generation.citations import Validation, validate
from es.generation.prompt import Source, build_messages, prompt_parts
from es.providers import chat_client, model_id

ABSTAIN_TEXT = "I couldn't find this in the documents available to you."
ERROR_TEXT = "Something went wrong while writing the answer. Please try again."


class MalformedReply(ValueError):
    """Reply was truncated or not valid for the schema. Carries usage: it is still billed."""

    def __init__(self, message: str, usage: dict) -> None:
        super().__init__(message)
        self.usage = usage


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    source: str
    url: str
    ts: str | None
    snippet: str
    chunk_ids: list[str]


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    abstained: bool
    coverage: str = "full"  # full | partial | none (v2 prompt); v1 maps abstained -> none
    missing: str = ""
    claims: list[dict] = field(default_factory=list)  # validated claims with doc-level refs
    dropped: list[dict] = field(default_factory=list)  # claims removed by enforcement
    attempts: int = 0
    error: str | None = None  # technical failure, NOT an abstention
    cost_usd: float = 0.0
    tokens: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
    raw: list[dict] = field(default_factory=list)  # model outputs per attempt (for evals)


def _call(messages: list[dict]) -> tuple[dict, dict]:
    """Returns (parsed JSON, usage info). Raises MalformedReply on a truncated or invalid reply."""
    s = get_settings()
    extra = {"usage": {"include": True}} if s.provider == "openrouter" else {}
    r = chat_client().chat.completions.create(
        model=model_id(s.gen_model),
        messages=messages,
        response_format=prompt_parts(s.prompt_version)[1],
        max_tokens=s.gen_max_tokens,
        temperature=0,
        extra_body=extra,
    )
    u = r.usage
    usage = {
        "prompt_tokens": getattr(u, "prompt_tokens", 0),
        "completion_tokens": getattr(u, "completion_tokens", 0),
        "cost_usd": float((getattr(u, "model_extra", None) or {}).get("cost") or 0.0),
    }
    if r.choices[0].finish_reason == "length":
        raise MalformedReply("answer was cut off at the length limit; be more concise", usage)
    msg = r.choices[0].message
    content = msg.content or ""
    if not content and msg.tool_calls:  # tolerate providers that answer via a tool call
        content = msg.tool_calls[0].function.arguments or ""
    if not content.strip():
        raise MalformedReply("empty response", usage)
    try:
        args = json.loads(content)
    except json.JSONDecodeError as e:
        raise MalformedReply(f"not valid JSON: {e}", usage) from e
    if not isinstance(args, dict) or not isinstance(args.get("claims", []), list):
        raise MalformedReply("claims is not a list", usage)
    return args, usage


def _add_usage(ans: Answer, usage: dict) -> None:
    ans.cost_usd += usage["cost_usd"]
    for k in ("prompt_tokens", "completion_tokens"):
        ans.tokens[k] = ans.tokens.get(k, 0) + usage[k]


def generate(question: str, sources: list[Source]) -> Answer:
    s = get_settings()
    ans = Answer(text="", citations=[], abstained=False)
    feedback: str | None = None
    validation: Validation | None = None
    args: dict = {}
    max_attempts = 2 if s.citation_retry else 1
    t0 = time.perf_counter()
    for attempt in range(1, max_attempts + 1):
        ans.attempts = attempt
        try:
            args, usage = _call(build_messages(question, sources, feedback, s.prompt_version))
        except MalformedReply as e:
            _add_usage(ans, e.usage)
            feedback = f"- invalid response format: {e}"
            ans.raw.append({"attempt": attempt, "error": str(e)})
            continue
        _add_usage(ans, usage)
        ans.raw.append({"attempt": attempt, "output": args})
        ans.coverage = args.get("coverage") or ("none" if args.get("abstained") else "full")
        ans.missing = (args.get("missing") or "").strip()
        if ans.coverage == "none" and not args.get("claims"):
            validation = Validation(checks=[])
            break
        if args.get("abstained") and not args.get("claims"):
            validation = Validation(checks=[])
            break
        validation = validate(args.get("claims", []), sources)
        if validation.ok:
            break
        feedback = validation.feedback()
    ans.timings_ms["llm"] = (time.perf_counter() - t0) * 1000

    if validation is None:  # every attempt was malformed
        ans.text, ans.error = ERROR_TEXT, ans.raw[-1]["error"]
        return ans
    ans.dropped = [
        {"text": c.text, "source_ids": c.source_ids, "errors": c.errors}
        for c in validation.checks
        if not c.ok
    ]
    return render(ans, validation, sources)


def render(ans: Answer, validation: Validation, sources: list[Source]) -> Answer:
    """Number citations by document in order of first use and build the answer text."""
    by_id = {s.sid: s for s in sources}
    doc_n: dict[str, int] = {}
    cites: dict[str, Citation] = {}
    parts = []
    for c in validation.valid:
        nums = []
        for sid in c.source_ids:
            h = by_id[sid].hit
            if h.doc_id not in doc_n:
                doc_n[h.doc_id] = len(doc_n) + 1
                p = h.payload
                cites[h.doc_id] = Citation(
                    n=doc_n[h.doc_id],
                    doc_id=h.doc_id,
                    title=p.get("title", ""),
                    source=p.get("source", ""),
                    url=p.get("url", ""),
                    ts=p.get("ts"),
                    snippet=h.text[:300],
                    chunk_ids=[],
                )
            if h.chunk_id not in cites[h.doc_id].chunk_ids:
                cites[h.doc_id].chunk_ids.append(h.chunk_id)
            nums.append(doc_n[h.doc_id])
        marks = "".join(f"[{n}]" for n in sorted(set(nums)))
        parts.append(f"{c.text.rstrip()} {marks}")
        ans.claims.append(
            {
                "text": c.text,
                "docs": sorted(set(nums)),
                "chunks": [by_id[sid].hit.chunk_id for sid in c.source_ids],
                "support": c.support,
            }
        )
    if not parts:
        ans.text, ans.abstained, ans.citations = ABSTAIN_TEXT, True, []
        return ans
    ans.text = " ".join(parts)
    if ans.coverage in ("partial", "none") and ans.missing:
        gap = ans.missing.rstrip(". ")
        ans.text += f" The documents I found don't cover {gap[:1].lower() + gap[1:]}."
    ans.citations = sorted(cites.values(), key=lambda x: x.n)
    return ans
