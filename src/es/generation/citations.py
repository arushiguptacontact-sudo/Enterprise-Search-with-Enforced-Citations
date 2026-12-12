"""Citation enforcement: validate every claim against the sources it cites.

Checks per claim (cheap, deterministic, no extra LLM call):
  1. has_citation: at least one source id.
  2. valid_ids: every id refers to a source we actually sent ([S1]..[Sn]).
  3. numbers_supported: every number / version / identifier-like token in the claim (10 MiB,
     p95, SUP-3009, 2026-03-15, 99.6%) appears in at least one cited source. Hallucinated
     figures are the most damaging failure in enterprise answers, and the cheapest to catch.
  4. lexical_support: share of the claim's content words found in the cited sources is at
     least SUPPORT_MIN. This catches claims citing a source that is about something else.

Policy (enforce): if any claim fails, the generator retries once with the errors as feedback.
Claims still failing after the retry are dropped. If nothing valid remains, the answer
becomes an abstention. A citation the user sees is therefore always a real retrieved source
that contains the claim's key terms. An optional LLM entailment check is a Phase 8 ablation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from es.generation.prompt import Source

SUPPORT_MIN = 0.5

STOP = set(
    "a an the and or but if of to in on at by for with from as is are was were be been being "
    "this that these those it its it's their there they them we our you your he she his her "
    "will would can could should may might must do does did done not no yes than then so such "
    "also which who whom whose what when where why how all any each both more most other some "
    "into over under about after before between during per via up down out off only just very "
    "has have had having using use used new one two".split()
)
TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.%/\-]*")
# numbers, versions, percents, sizes, dates, ticket/PR keys, snake/dotted identifiers
STRICT_RE = re.compile(
    r"(?:\b[A-Z]{2,6}-\d+\b)"  # SUP-3009
    r"|(?:\b\d{4}-\d{2}-\d{2}\b)"  # 2026-03-15
    r"|(?:\b\d+(?:[.,]\d+)*\s?(?:%|ms|s|MiB|GiB|MB|GB|KB|TB|x|k|M|B)?(?=\W|$))"  # 10 MiB, 99.6%
    r"|(?:\b[a-z]+(?:[._][a-z0-9]+)+\b)"  # stream.timebox_finalized, max_file_size
)


def _norm(t: str) -> str:
    return t.lower().strip(".,;:()[]\"'`")


def _stem(w: str) -> str:
    """Very light suffix stripping so limit/limits/limited and default/defaults match."""
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    """Content words, stemmed. Identifiers are also split into parts, so a claim saying
    'total request size' matches a source that only says `max_total_request_size`."""
    out: set[str] = set()
    for t in TOKEN_RE.findall(text):
        w = _norm(t)
        parts = [w, *re.split(r"[_./\-]+", w)] if re.search(r"[_./\-]", w) else [w]
        out.update(_stem(x) for x in parts if len(x) > 2 and x not in STOP)
    return out


def strict_tokens(text: str) -> set[str]:
    out = set()
    for m in STRICT_RE.findall(text):
        t = re.sub(r"\s+", "", m).lower().rstrip(".,")
        if t.isdigit() and len(t) == 1:  # "1 or 2 sentences", list numbering: too noisy
            continue
        out.add(t)
    return out


@dataclass
class ClaimCheck:
    text: str
    source_ids: list[int]
    errors: list[str] = field(default_factory=list)
    support: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.errors


def check_claim(text: str, ids: list[int], sources: dict[int, Source]) -> ClaimCheck:
    cc = ClaimCheck(text=text, source_ids=list(dict.fromkeys(ids)))
    if not cc.source_ids:
        cc.errors.append("no citation")
        return cc
    bad = [i for i in cc.source_ids if i not in sources]
    if bad:
        cc.errors.append(f"cites non-existent source(s) {bad}")
    cited = [sources[i] for i in cc.source_ids if i in sources]
    if not cited:
        return cc
    blob = "\n".join(f"{s.hit.payload.get('title', '')}\n{s.text}" for s in cited)
    blob_compact = re.sub(r"\s+", "", blob).lower()
    missing = sorted(t for t in strict_tokens(text) if t not in blob_compact)
    if missing:
        cc.errors.append(f"numbers/identifiers not in cited sources: {missing[:6]}")
    words = content_words(text)
    if words:
        have = content_words(blob)
        cc.support = len(words & have) / len(words)
        if cc.support < SUPPORT_MIN:
            cc.errors.append(f"weak support ({cc.support:.0%} of key terms found in cited sources)")
    else:
        cc.support = 1.0
    return cc


@dataclass
class Validation:
    checks: list[ClaimCheck]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def valid(self) -> list[ClaimCheck]:
        return [c for c in self.checks if c.ok]

    def feedback(self) -> str:
        return "\n".join(
            f'- claim {i} "{c.text[:120]}" (cites {c.source_ids}): {"; ".join(c.errors)}'
            for i, c in enumerate(self.checks, 1)
            if not c.ok
        )


def validate(claims: list[dict], sources: list[Source]) -> Validation:
    by_id = {s.sid: s for s in sources}
    checks = []
    for c in claims:
        ids = [int(x) for x in c.get("source_ids", []) if str(x).lstrip("-").isdigit()]
        checks.append(check_claim(str(c.get("text", "")).strip(), ids, by_id))
    return Validation(checks=[c for c in checks if c.text])
