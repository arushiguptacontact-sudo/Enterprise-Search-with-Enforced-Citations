"""Load EnterpriseRAG-Bench release zips into normalized Documents.

Each zip member is `<source>/<doc_id>__<slug>.txt`. The first line is the title (Slack: the
channel name); the rest is the body. `uuid_index.json` maps doc_id -> the original folder
path, which gives us the channel / space / repo / mailbox for metadata and ACLs.

Zips are streamed member by member; nothing is extracted to disk.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path

from es.config import get_settings
from es.ingest.acl import acl_groups
from es.ingest.models import SOURCES, Document, Message

MEMBER_RE = re.compile(r"^(?P<source>[a-z_]+)/(?P<doc_id>dsid_[0-9a-f]+)__(?P<slug>.+)\.txt$")
SLACK_LINE_RE = re.compile(r"^(?P<user>[A-Za-z0-9_.\-]+(?: [A-Za-z0-9_.\-]+)?): (?P<text>.+)$")
EMAIL_HEADER_RE = re.compile(r"^(From|To|Cc|Bcc|Date|Subject): ?(.*)$")
KEY_RE = re.compile(r"^((?:[A-Z]{2,6}-\d+)|(?:pr-\d+))")
DATE8_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})-")
DATE_ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})-")
QUOTE_INTRO_RE = re.compile(r"^On .+ wrote:\s*$")


def raw_dir() -> Path:
    return get_settings().data_dir / "raw"


@lru_cache
def load_index(path: Path | None = None) -> dict[str, str]:
    """doc_id -> original path (e.g. 'slack/eng-ml/123-foo.json')."""
    path = path or raw_dir() / "uuid_index.json"
    return json.loads(path.read_text())


# ---------------------------------------------------------------- parsing helpers


def unescape_newlines(raw: str) -> str:
    """~15% of docs store newlines as literal backslash-n. Unescape them when escaped
    sequences dominate, so code snippets that legitimately contain '\\n' are left alone."""
    escaped = raw.count("\\n")
    if escaped >= 3 and escaped >= raw.count("\n"):
        raw = raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")
        raw = raw.replace('\\"', '"')
    return raw


def _split_title(raw: str) -> tuple[str, str]:
    raw = unescape_newlines(raw.replace("\r\n", "\n")).strip("﻿ \n")
    title, _, body = raw.partition("\n")
    return title.strip(), body.strip()


def _date_from_slug(slug: str) -> datetime | None:
    for rx in (DATE8_RE, DATE_ISO_RE):
        if m := rx.match(slug):
            try:
                return datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=UTC)
            except ValueError:
                return None
    return None


def parse_slack(body: str) -> list[Message]:
    """Lines look like `user: text`; continuation lines are appended to the previous message."""
    msgs: list[Message] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        if m := SLACK_LINE_RE.match(line):
            msgs.append(Message(author=m["user"], text=m["text"].strip()))
        elif msgs:
            msgs[-1].text += "\n" + line.strip()
        else:
            msgs.append(Message(author="unknown", text=line.strip()))
    return msgs


def strip_quoted(text: str) -> str:
    """Drop `On ... wrote:` intros and `>`-quoted lines (repeated content from earlier mails)."""
    out = [
        ln
        for ln in text.splitlines()
        if not ln.lstrip().startswith(">") and not QUOTE_INTRO_RE.match(ln)
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def parse_email_thread(body: str) -> list[Message]:
    """Split a thread on header blocks (consecutive From/To/Cc/Date/Subject lines)."""
    lines = body.splitlines()
    starts = [
        i
        for i, ln in enumerate(lines)
        if ln.startswith("From: ") and i + 1 < len(lines) and EMAIL_HEADER_RE.match(lines[i + 1])
    ]
    if not starts:
        return [Message(author="unknown", text=strip_quoted(body))]
    msgs: list[Message] = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        headers: dict[str, str] = {}
        i = start
        while i < end and (m := EMAIL_HEADER_RE.match(lines[i])):
            headers[m[1].lower()] = m[2].strip()
            i += 1
        ts = None
        if "date" in headers:
            try:
                ts = parsedate_to_datetime(headers["date"])
                # Some mails omit the zone; treat those as UTC so all timestamps compare.
                ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
            except (TypeError, ValueError, IndexError):
                ts = None
        msgs.append(
            Message(
                author=headers.get("from", "unknown"),
                text=strip_quoted("\n".join(lines[i:end])),
                ts=ts,
                headers=headers,
            )
        )
    return msgs


# ---------------------------------------------------------------- main entry points


def parse_document(
    member: str, raw: str, index: dict[str, str], colliding: frozenset[str] = frozenset()
) -> Document:
    m = MEMBER_RE.match(member)
    if not m:
        raise ValueError(f"unexpected zip member name: {member}")
    source, doc_id, slug = m["source"], m["doc_id"], m["slug"]
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r} in {member}")

    path = index.get(doc_id, f"{source}/{slug}.json")
    alias_of = None
    if doc_id in colliding and path.rsplit("/", 1)[-1].removesuffix(".json") != slug:
        # The release reuses this id for a different document. The copy matching
        # uuid_index.json keeps the id (so gold labels stay correct); this one is aliased.
        alias_of, doc_id, path = doc_id, f"{doc_id}__dup_{source}", f"{source}/{slug}.json"
    parts = path.split("/")
    container = "/".join(parts[1:-1]) or None
    title, body = _split_title(raw)

    doc = Document(
        doc_id=doc_id,
        source=source,
        title=title,
        text=body,
        path=path,
        container=container,
        url=f"erb://{path.removesuffix('.json')}",
        ts=_date_from_slug(slug),
        acl_groups=acl_groups(source, parts),
        metadata={"slug": slug, **({"alias_of": alias_of} if alias_of else {})},
    )

    if km := KEY_RE.match(slug):
        doc.key = km[1].upper() if not km[1].startswith("pr-") else km[1]

    if source == "slack":
        doc.messages = parse_slack(body)
        doc.authors = sorted({msg.author for msg in doc.messages})
        doc.metadata["channel"] = title
        doc.title = f"#{title}: {slug.split('-', 1)[-1].replace('-', ' ')}"
    elif source == "gmail":
        doc.messages = parse_email_thread(body)
        doc.authors = sorted({msg.author for msg in doc.messages if msg.author != "unknown"})
        dated = [msg.ts for msg in doc.messages if msg.ts]
        if dated:
            doc.ts = min(dated)
        doc.metadata["n_messages"] = len(doc.messages)
    return doc


def find_colliding_ids(zip_paths: list[Path]) -> frozenset[str]:
    """Doc ids that appear in more than one zip member (names only; no file reads)."""
    counts: Counter[str] = Counter()
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as zf:
            counts.update(m["doc_id"] for n in zf.namelist() if (m := MEMBER_RE.match(n)))
    return frozenset(k for k, v in counts.items() if v > 1)


def iter_zip_documents(
    zip_path: Path, index: dict[str, str], colliding: frozenset[str] = frozenset()
) -> Iterator[Document]:
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.endswith(".txt"):
                continue
            raw = zf.read(info).decode("utf-8", errors="replace")
            yield parse_document(info.filename, raw, index, colliding)


def iter_documents(
    zips_dir: Path | None = None,
    sources: set[str] | None = None,
    doc_ids: set[str] | None = None,
) -> Iterator[Document]:
    """Stream every document from all `<source>_slice_*.zip` files in zips_dir."""
    zips_dir = zips_dir or raw_dir() / "zips"
    index = load_index()
    all_zips = sorted(zips_dir.glob("*_slice_*.zip"))
    colliding = find_colliding_ids(all_zips)
    for zp in all_zips:
        src = zp.name.rsplit("_slice_", 1)[0]
        if sources and src not in sources:
            continue
        for doc in iter_zip_documents(zp, index, colliding):
            if doc_ids is None or doc.doc_id in doc_ids:
                yield doc
