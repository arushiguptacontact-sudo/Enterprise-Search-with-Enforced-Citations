"""Chunkers.

Two strategies, compared in evals (ADR 002):

- `baseline`: fixed token windows (512 / 64 overlap) over title + body. No structure, no header.
- `source_aware`: chunk boundaries follow each source's natural units.
    slack        -> message windows (15 msgs, 2 overlap), token-capped
    gmail        -> thread messages (quotes already stripped) packed greedily
    confluence / google_drive / fireflies -> heading sections, packed to ~500 tokens, heading path kept
    jira / linear / github / hubspot      -> whole record if it fits, else paragraph split
  Every chunk gets a contextual header (source, container, title, date) that is embedded with
  the text but kept separate from `display_text` shown in citations.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import lru_cache

import tiktoken
from pydantic import BaseModel, Field

from es.config import Settings, get_settings
from es.ingest.models import Document, Message


@lru_cache
def _enc() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(_enc().encode(text, disallowed_special=()))


class Chunk(BaseModel):
    chunk_id: str  # f"{doc_id}#{position}"
    doc_id: str
    position: int
    n_chunks: int = 0
    source: str
    title: str
    container: str | None = None
    url: str
    ts: str | None = None  # ISO date, for payload filtering
    key: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    acl_groups: list[str]
    header: str  # contextual header, embedded but not displayed ("" for baseline)
    display_text: str
    n_tokens: int  # tokens of embed_text

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n\n{self.display_text}" if self.header else self.display_text

    @property
    def point_id(self) -> str:
        """Deterministic UUID so re-ingestion upserts instead of duplicating."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, self.chunk_id))


# ---------------------------------------------------------------- generic splitting

SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split_pieces(text: str, max_tokens: int, seps: list[str] = SEPARATORS) -> list[str]:
    """Recursively split text into pieces that each fit max_tokens."""
    if n_tokens(text) <= max_tokens:
        return [text]
    if not seps:  # hard token split
        toks = _enc().encode(text, disallowed_special=())
        return [_enc().decode(toks[i : i + max_tokens]) for i in range(0, len(toks), max_tokens)]
    sep, rest = seps[0], seps[1:]
    parts = [p for p in text.split(sep) if p.strip()]
    if len(parts) == 1:
        return _split_pieces(text, max_tokens, rest)
    out: list[str] = []
    for i, p in enumerate(parts):
        p = p + (sep if sep == ". " and i < len(parts) - 1 else "")
        out.extend(_split_pieces(p, max_tokens, rest))
    return out


def pack(pieces: list[str], target: int, overlap: int, joiner: str = "\n\n") -> list[str]:
    """Greedily pack pieces into chunks of <= target tokens, carrying up to ~overlap tokens of
    trailing pieces into the next chunk. Each piece is charged one extra token for the joiner."""
    sized = [(p, n_tokens(p) + 1) for p in pieces if p.strip()]
    chunks: list[str] = []
    cur: list[tuple[str, int]] = []
    cur_tok = 0
    for p, t in sized:
        if cur and cur_tok + t > target:
            chunks.append(joiner.join(x for x, _ in cur))
            carry: list[tuple[str, int]] = []
            carried = 0
            for x, xt in reversed(cur):
                if carried + xt > overlap:
                    break
                carry.insert(0, (x, xt))
                carried += xt
            # Overlap must never push the next chunk over budget.
            while carry and carried + t > target:
                carried -= carry.pop(0)[1]
            cur, cur_tok = carry, carried
        cur.append((p, t))
        cur_tok += t
    if cur:
        chunks.append(joiner.join(x for x, _ in cur))
    return chunks


def split_text(text: str, target: int, overlap: int) -> list[str]:
    return pack(_split_pieces(text, max(32, target // 2)), target, overlap)


# ---------------------------------------------------------------- headings

UNDERLINE_RE = re.compile(r"^\s*(-{3,}|={3,})\s*$")
MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*[.)])\s+[A-Z][^.!?]{2,80}$")


@dataclass
class Section:
    path: list[str]
    text: str


def split_sections(title: str, body: str) -> list[Section]:
    """Split on underlined (`Title\\n-----`), markdown (`## X`) and short numbered headings.
    Level: '=' underline / '#' -> 1, '-' underline / '##' -> 2, numbered -> depth of numbering."""
    lines = body.splitlines()
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        txt = "\n".join(buf).strip()
        if txt:
            sections.append(Section([title, *[h for _, h in stack]], txt))
        buf.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        level, heading = None, None
        if ln.strip() and len(ln) <= 120 and UNDERLINE_RE.match(nxt):
            level, heading = (1 if "=" in nxt else 2), ln.strip()
            i += 1
        elif m := MD_HEADING_RE.match(ln):
            level, heading = len(m[1]), m[2].strip()
        elif NUMBERED_HEADING_RE.match(ln.strip()) and not ln.strip().endswith(":"):
            level, heading = 1 + m_dots(ln), ln.strip()
        if heading is not None and level is not None:
            flush()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            buf.append(ln)
        i += 1
    flush()
    return sections or [Section([title], body)]


def m_dots(line: str) -> int:
    return line.strip().split(" ", 1)[0].rstrip(".)").count(".")


# ---------------------------------------------------------------- per-source strategies


def _render_msg(m: Message, with_headers: bool = False) -> str:
    if with_headers:
        date = m.headers.get("date", "")
        return f"From: {m.author}" + (f" | {date}" if date else "") + f"\n{m.text}"
    return f"{m.author}: {m.text}"


def _slack(doc: Document, s: Settings) -> list[tuple[list[str], str]]:
    msgs = doc.messages
    if not msgs:
        return [([], t) for t in split_text(doc.text, s.chunk_tokens, _ovl(s))]
    w, o = s.slack_window_msgs, s.slack_overlap_msgs
    out: list[tuple[list[str], str]] = []
    start = 0
    while True:
        window = "\n".join(_render_msg(m) for m in msgs[start : start + w])
        # A window of long messages can blow past the budget: split by lines then.
        if n_tokens(window) > s.chunk_tokens * 1.6:
            out += [([], t) for t in pack(window.split("\n"), s.chunk_tokens, _ovl(s), "\n")]
        else:
            out.append(([], window))
        if start + w >= len(msgs):
            break
        start += w - o
    return out


def _gmail(doc: Document, s: Settings) -> list[tuple[list[str], str]]:
    if not doc.messages:
        return [([], t) for t in split_text(doc.text, s.chunk_tokens, _ovl(s))]
    pieces: list[str] = []
    for m in doc.messages:
        rendered = _render_msg(m, with_headers=True)
        if n_tokens(rendered) > s.chunk_tokens:
            pieces += split_text(rendered, s.chunk_tokens, _ovl(s))
        else:
            pieces.append(rendered)
    # No overlap between emails: messages are self-contained units.
    return [([], t) for t in pack(pieces, s.chunk_tokens, 0)]


def _sectioned(doc: Document, s: Settings) -> list[tuple[list[str], str]]:
    """Heading-aware packing: each section becomes one or more units with its heading kept
    inline, then consecutive units are packed up to the token budget. Small sibling sections
    end up together (more context per chunk); big sections are split with overlap."""
    units: list[tuple[list[str], str]] = []
    for sec in split_sections(doc.title, doc.text):
        path = sec.path[1:]
        heading = path[-1] if path else ""
        body_budget = s.chunk_tokens - n_tokens(heading) - 2
        if n_tokens(sec.text) <= body_budget:
            parts = [sec.text]
        else:
            parts = split_text(sec.text, body_budget, _ovl(s))
        units += [(path, f"{heading}\n{t}" if heading else t) for t in parts]

    out: list[tuple[list[str], str]] = []
    cur_path: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for path, text in units:
        t = n_tokens(text) + 1
        if cur and cur_tok + t > s.chunk_tokens:
            out.append((cur_path, "\n\n".join(cur)))
            cur, cur_tok = [], 0
        if not cur:
            cur_path = path
        else:
            cur_path = _common_prefix(cur_path, path)
        cur.append(text)
        cur_tok += t
    if cur:
        out.append((cur_path, "\n\n".join(cur)))
    return out


def _common_prefix(a: list[str], b: list[str]) -> list[str]:
    out = []
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        out.append(x)
    return out


def _record(doc: Document, s: Settings) -> list[tuple[list[str], str]]:
    # Tickets / PRs / CRM records read as one unit; keep them whole up to 1.6x the budget.
    if n_tokens(doc.text) <= int(s.chunk_tokens * 1.6):
        return [([], doc.text)]
    return [([], t) for t in split_text(doc.text, s.chunk_tokens, _ovl(s))]


def _ovl(s: Settings) -> int:
    return int(s.chunk_tokens * s.chunk_overlap_ratio)


STRATEGIES: dict[str, Callable[[Document, Settings], list[tuple[list[str], str]]]] = {
    "slack": _slack,
    "gmail": _gmail,
    "confluence": _sectioned,
    "google_drive": _sectioned,
    "fireflies": _sectioned,
    "jira": _record,
    "linear": _record,
    "github": _record,
    "hubspot": _record,
}


# ---------------------------------------------------------------- public API


def context_header(doc: Document, heading_path: list[str]) -> str:
    bits = [doc.source.replace("_", " ")]
    if doc.container:
        bits.append(doc.container)
    if doc.key:
        bits.append(doc.key)
    bits.append(doc.title)
    if doc.ts:
        bits.append(doc.ts.date().isoformat())
    head = " | ".join(bits)
    if heading_path:
        head += "\nSection: " + " > ".join(heading_path)
    return head


def chunk_document(
    doc: Document, strategy: str | None = None, s: Settings | None = None
) -> list[Chunk]:
    s = s or get_settings()
    strategy = strategy or s.chunker
    if strategy == "baseline":
        texts = split_text(
            f"{doc.title}\n\n{doc.text}", s.baseline_chunk_tokens, s.baseline_overlap_tokens
        )
        parts = [([], t) for t in texts]
    else:
        parts = STRATEGIES[doc.source](doc, s)

    chunks: list[Chunk] = []
    for i, (path, text) in enumerate(p for p in parts if p[1].strip()):
        header = "" if strategy == "baseline" else context_header(doc, path)
        text = text.strip()
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}#{i}",
                doc_id=doc.doc_id,
                position=i,
                source=doc.source,
                title=doc.title,
                container=doc.container,
                url=doc.url,
                ts=doc.ts.date().isoformat() if doc.ts else None,
                key=doc.key,
                heading_path=path,
                acl_groups=doc.acl_groups,
                header=header,
                display_text=text,
                n_tokens=n_tokens(f"{header}\n\n{text}" if header else text),
            )
        )
    for c in chunks:
        c.n_chunks = len(chunks)
    return chunks


def iter_chunks(docs: Iterator[Document], strategy: str | None = None) -> Iterator[Chunk]:
    s = get_settings()
    for d in docs:
        yield from chunk_document(d, strategy, s)
