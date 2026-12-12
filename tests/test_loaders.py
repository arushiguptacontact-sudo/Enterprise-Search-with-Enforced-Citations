from es.ingest.acl import acl_groups
from es.ingest.loaders import (
    parse_document,
    parse_email_thread,
    parse_slack,
    strip_quoted,
    unescape_newlines,
)

INDEX = {
    "dsid_aaa": "slack/eng-ml/1700000000-lora-date-bug.json",
    "dsid_bbb": "gmail/ben_carter/20261118-bluestone-slo.json",
    "dsid_ccc": "jira/customer-support/SUP-3009-token-accounting.json",
    "dsid_ddd": "google_drive/users/priya-docs-quickwins.json",
}

SLACK_RAW = """eng-ml

frank: LoRA merge shows date errors.
yasmin: can you attach the diff?
continuation line for yasmin
ci-bot: Job 94567 queued.
"""

EMAIL_RAW = """Bluestone SLO

From: Jasmine Liu <jasmine@redwood.ai>
To: Claire Hughes <claire@bluestone.com>
Date: Wed, 18 Nov 2026 15:02:00 -0800
Subject: Post-call

Hi Claire, summary below.

From: Claire Hughes <claire@bluestone.com>
To: Jasmine Liu <jasmine@redwood.ai>
Date: Wed, 18 Nov 2026 19:30:00
Subject: Re: Post-call

Thanks, looks right.

On Wed, 18 Nov 2026 at 3:02 PM Jasmine Liu <jasmine@redwood.ai> wrote:
> Hi Claire, summary below.
"""


def test_parse_slack_messages_and_continuations():
    msgs = parse_slack(SLACK_RAW.split("\n", 1)[1])
    assert [m.author for m in msgs] == ["frank", "yasmin", "ci-bot"]
    assert "continuation line" in msgs[1].text


def test_parse_email_thread_splits_and_strips_quotes():
    msgs = parse_email_thread(EMAIL_RAW.split("\n", 1)[1].strip())
    assert len(msgs) == 2
    assert msgs[0].headers["subject"] == "Post-call"
    assert ">" not in msgs[1].text and "wrote:" not in msgs[1].text
    assert msgs[1].ts is not None and msgs[1].ts.tzinfo is not None  # naive date -> UTC


def test_strip_quoted():
    assert strip_quoted("keep\n> drop\nOn Mon, X wrote:\nkeep2") == "keep\nkeep2"


def test_unescape_only_when_escaped_dominates():
    assert unescape_newlines("Title\\n\\nPara one\\nPara two\\n") == "Title\n\nPara one\nPara two\n"
    code = "line1\nline2\nline3\nline4\nprintf('a\\n')"
    assert unescape_newlines(code) == code


def test_parse_document_slack():
    d = parse_document("slack/dsid_aaa__1700000000-lora-date-bug.txt", SLACK_RAW, INDEX)
    assert d.source == "slack" and d.container == "eng-ml"
    assert d.title.startswith("#eng-ml")
    assert d.acl_groups == ["slack:eng-ml"]
    assert len(d.messages) == 3


def test_parse_document_gmail_ts_and_acl():
    d = parse_document("gmail/dsid_bbb__20261118-bluestone-slo.txt", EMAIL_RAW, INDEX)
    assert d.acl_groups == ["user:ben_carter"]
    assert d.ts is not None and d.ts.year == 2026
    assert d.metadata["n_messages"] == 2


def test_parse_document_jira_key():
    d = parse_document(
        "jira/dsid_ccc__SUP-3009-token-accounting.txt", "Token accounting\n\nbody", INDEX
    )
    assert d.key == "SUP-3009" and d.url == "erb://jira/customer-support/SUP-3009-token-accounting"


def test_acl_rules():
    assert acl_groups("confluence", ["confluence", "x", "y.json"]) == ["everyone"]
    assert acl_groups("google_drive", ["google_drive", "users", "priya-docs.json"]) == [
        "user:priya"
    ]
    assert acl_groups("google_drive", ["google_drive", "shared_drives", "eng", "a", "f.json"]) == [
        "drive:eng"
    ]
    assert acl_groups("hubspot", ["hubspot", "company-x.json"]) == ["dept:sales"]


def test_colliding_id_non_canonical_copy_is_aliased():
    colliding = frozenset({"dsid_ccc"})
    canonical = parse_document(
        "jira/dsid_ccc__SUP-3009-token-accounting.txt", "T\n\nbody", INDEX, colliding
    )
    other = parse_document("jira/dsid_ccc__SUP-1-something-else.txt", "T\n\nbody", INDEX, colliding)
    assert canonical.doc_id == "dsid_ccc"
    assert other.doc_id == "dsid_ccc__dup_jira" and other.metadata["alias_of"] == "dsid_ccc"
