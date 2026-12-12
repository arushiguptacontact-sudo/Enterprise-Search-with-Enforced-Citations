from datetime import UTC, datetime

from es.config import Settings
from es.ingest.chunking import chunk_document, n_tokens, pack, split_sections, split_text
from es.ingest.models import Document, Message

S = Settings(chunk_tokens=200, chunk_overlap_ratio=0.15, slack_window_msgs=5, slack_overlap_msgs=1)


def make_doc(source: str, text: str, **kw) -> Document:
    base = dict(
        doc_id="dsid_x",
        source=source,
        title="Title",
        text=text,
        path=f"{source}/team/x.json",
        container="team",
        url=f"erb://{source}/team/x",
        acl_groups=["g"],
    )
    base.update(kw)
    return Document(**base)


WORDS = "the quick brown fox jumps over lazy dog near river bank".split()


def para(i: int, words: int = 60) -> str:
    return f"Paragraph {i} " + " ".join(WORDS[j % len(WORDS)] for j in range(words)) + "."


def test_split_text_respects_budget_and_overlaps():
    text = "\n\n".join(para(i) for i in range(20))
    chunks = split_text(text, 200, 30)
    assert len(chunks) > 1
    assert all(n_tokens(c) <= 200 for c in chunks)
    # overlap: the last paragraph of chunk k reappears at the start of chunk k+1
    first_last_para = chunks[0].split("\n\n")[-1]
    assert chunks[1].startswith(first_last_para) or n_tokens(first_last_para) > 30


def test_pack_hard_splits_never_lose_text():
    pieces = ["a b c", "d e f", "g h i"]
    assert "".join(pack(pieces, 1000, 0, "")) == "a b cd e fg h i"


def test_split_sections_underline_and_markdown():
    body = "Intro line\n\nOverview\n--------\nAbout it.\n\n## Details\nMore here.\n### Sub\nDeep."
    secs = split_sections("Doc", body)
    paths = [s.path for s in secs]
    assert ["Doc"] in paths
    assert ["Doc", "Overview"] in paths
    assert ["Doc", "Details", "Sub"] in paths


def test_sectioned_chunks_keep_heading_path_and_header():
    body = "\n\n".join(
        f"Section {i}\n----------\n" + "\n\n".join(para(i * 10 + k) for k in range(3))
        for i in range(3)
    )
    doc = make_doc("confluence", body, ts=datetime(2026, 1, 2, tzinfo=UTC))
    chunks = chunk_document(doc, "source_aware", S)
    assert all(c.heading_path for c in chunks)
    assert chunks[0].embed_text.startswith("confluence | team | Title | 2026-01-02")
    assert "Section:" in chunks[0].embed_text and "Section:" not in chunks[0].display_text
    assert all(c.n_chunks == len(chunks) for c in chunks)
    assert len({c.point_id for c in chunks}) == len(chunks)


def test_slack_windows_overlap_by_messages():
    msgs = [Message(author=f"u{i}", text=f"message number {i}") for i in range(12)]
    doc = make_doc(
        "slack", "\n".join(f"u{i}: message number {i}" for i in range(12)), messages=msgs
    )
    chunks = chunk_document(doc, "source_aware", S)
    assert len(chunks) == 3  # windows start at 0, 4, 8
    assert "u4: message number 4" in chunks[0].display_text and chunks[1].display_text.startswith(
        "u4:"
    )


def test_gmail_packs_messages_without_quotes():
    msgs = [
        Message(author="a@x.com", text="first mail body", headers={"date": "Mon"}),
        Message(author="b@x.com", text="reply body", headers={"date": "Tue"}),
    ]
    chunks = chunk_document(make_doc("gmail", "irrelevant", messages=msgs), "source_aware", S)
    assert len(chunks) == 1
    assert (
        "From: a@x.com | Mon" in chunks[0].display_text and "reply body" in chunks[0].display_text
    )


def test_record_kept_whole_when_it_fits():
    doc = make_doc("jira", "\n\n".join(para(i, 20) for i in range(5)), key="SUP-1")
    chunks = chunk_document(doc, "source_aware", S)
    assert len(chunks) == 1 and "SUP-1" in chunks[0].embed_text


def test_baseline_has_no_header():
    doc = make_doc("confluence", "\n\n".join(para(i) for i in range(10)))
    chunks = chunk_document(doc, "baseline", S)
    assert chunks[0].embed_text == chunks[0].display_text
    assert chunks[0].display_text.startswith("Title")


def test_no_empty_chunks():
    for src in ["slack", "gmail", "confluence", "jira"]:
        assert all(
            c.display_text.strip() for c in chunk_document(make_doc(src, "x\n\n\n"), None, S)
        )


def test_sectioned_packs_small_sibling_sections():
    body = "\n\n".join(f"Part {i}\n------\nShort note {i}." for i in range(10))
    chunks = chunk_document(make_doc("confluence", body), "source_aware", S)
    assert len(chunks) == 1  # ten tiny sections fit in one 200-token chunk
    assert "Part 0" in chunks[0].display_text and "Part 9" in chunks[0].display_text
    assert chunks[0].heading_path == []  # siblings share no heading beyond the title


def test_chunk_roundtrip_with_none_fields_excluded():
    from es.ingest.chunking import Chunk

    c = chunk_document(make_doc("jira", "body text", container=None), "source_aware", S)[0]
    assert Chunk.model_validate_json(c.model_dump_json(exclude_none=True)) == c
