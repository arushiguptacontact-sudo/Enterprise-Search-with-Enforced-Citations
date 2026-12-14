from es.generation.citations import content_words, strict_tokens, validate
from es.generation.prompt import build_messages, build_sources, render_sources
from es.retrieval.search import Hit


def src(texts):
    hits = [
        Hit(
            chunk_id=f"d{i}#0",
            doc_id=f"d{i}",
            score=1.0,
            payload={"title": f"Doc {i}", "source": "github"},
            text=t,
        )
        for i, t in enumerate(texts)
    ]
    return build_sources(hits)


S = src(
    [
        "Multipart uploads: max_file_size defaults to 10 MiB and max_total_request_size to 50 MiB.",
        "Team offsite is on Thursday at the lake house.",
    ]
)


def test_supported_claim_passes():
    v = validate([{"text": "The default max_file_size is 10 MiB.", "source_ids": [1]}], S)
    assert v.ok and v.checks[0].support >= 0.5


def test_missing_citation_fails():
    v = validate([{"text": "The default max_file_size is 10 MiB.", "source_ids": []}], S)
    assert not v.ok and "no citation" in v.checks[0].errors[0]


def test_nonexistent_source_fails():
    v = validate([{"text": "max_file_size is 10 MiB.", "source_ids": [1, 7]}], S)
    assert any("non-existent" in e for e in v.checks[0].errors)


def test_hallucinated_number_fails_even_with_valid_citation():
    v = validate([{"text": "The default max_file_size is 20 MiB.", "source_ids": [1]}], S)
    assert any("20mib" in e for e in v.checks[0].errors)


def test_wrong_source_fails_on_support():
    v = validate(
        [{"text": "Multipart uploads default max_file_size limits.", "source_ids": [2]}], S
    )
    assert not v.ok and any("weak support" in e for e in v.checks[0].errors)


def test_valid_subset_and_feedback():
    v = validate(
        [
            {"text": "The total request size limit is 50 MiB.", "source_ids": [1]},
            {"text": "Uploads are limited to 99 files.", "source_ids": [1]},
        ],
        S,
    )
    assert len(v.valid) == 1 and "claim 2" in v.feedback()


def test_token_extractors():
    assert {"sup-3009", "2026-03-15", "99.6%", "stream.timebox_finalized"} <= strict_tokens(
        "Ticket SUP-3009 on 2026-03-15 hit 99.6% via stream.timebox_finalized"
    )
    assert "the" not in content_words("the gateway autoscaler") and "autoscaler" in content_words(
        "the gateway autoscaler"
    )


def test_prompt_wraps_sources_as_untrusted_and_numbers_them():
    text = render_sources(S)
    assert '<source id="1"' in text and '<source id="2"' in text
    msgs = build_messages("q?", S, feedback="- claim 1 bad")
    assert "untrusted" in msgs[0]["content"] and msgs[-1]["role"] == "user"
    assert "failed citation checks" in msgs[-1]["content"]


def test_identifier_parts_and_stems_count_as_support():
    v = validate([{"text": "Default limits: total request size is 50 MiB.", "source_ids": [1]}], S)
    assert v.ok, v.checks[0].errors


def test_render_numbers_docs_in_first_use_order_and_drops_invalid():
    from es.generation.answer import Answer, render

    v = validate(
        [
            {"text": "Team offsite is on Thursday.", "source_ids": [2]},
            {
                "text": "max_file_size defaults to 10 MiB.",
                "source_ids": [1, 2],
            },  # 2 weakens? no: union
            {"text": "Uploads cap at 99 GiB.", "source_ids": [1]},  # hallucinated -> dropped
        ],
        S,
    )
    out = render(Answer(text="", citations=[], abstained=False), v, S)
    assert out.text.startswith("Team offsite is on Thursday. [1]")
    assert "10 MiB. [1][2]" in out.text and "99" not in out.text
    assert [c.doc_id for c in out.citations] == ["d1", "d0"]


def test_render_all_invalid_becomes_abstention():
    from es.generation.answer import ABSTAIN_TEXT, Answer, render

    v = validate([{"text": "Uploads cap at 99 GiB.", "source_ids": [1]}], S)
    out = render(Answer(text="", citations=[], abstained=False), v, S)
    assert out.abstained and out.text == ABSTAIN_TEXT and out.citations == []


def test_generate_retries_once_with_feedback(monkeypatch):
    from es.generation import answer as A

    seen = []
    outputs = iter(
        [
            {
                "abstained": False,
                "claims": [{"text": "max_file_size is 20 MiB.", "source_ids": [1]}],
            },
            {
                "abstained": False,
                "claims": [{"text": "max_file_size is 10 MiB.", "source_ids": [1]}],
            },
        ]
    )

    def fake_call(messages):
        seen.append(messages)
        return next(outputs), {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.001}

    monkeypatch.setattr(A, "_call", fake_call)
    out = A.generate("limit?", S)
    assert out.attempts == 2 and "10 MiB" in out.text and not out.abstained
    assert "failed citation checks" in seen[1][-1]["content"] and "20mib" in seen[1][-1]["content"]
    assert abs(out.cost_usd - 0.002) < 1e-9


def _fake_client(monkeypatch, content, finish):
    from types import SimpleNamespace as NS

    from es.generation import answer as A

    usage = NS(prompt_tokens=10, completion_tokens=5, model_extra={"cost": 0.01})
    reply = NS(
        choices=[NS(finish_reason=finish, message=NS(content=content, tool_calls=None))],
        usage=usage,
    )
    client = NS(chat=NS(completions=NS(create=lambda **k: reply)))
    monkeypatch.setattr(A, "chat_client", lambda: client)
    return A


def test_truncated_reply_is_an_error_not_an_abstention_and_is_billed(monkeypatch):
    A = _fake_client(monkeypatch, '{"abstained": false, "claims": [{"text": "max_f', "length")
    out = A.generate("limit?", S)
    assert out.error and "cut off" in out.error
    assert not out.abstained and out.text == A.ERROR_TEXT and out.citations == []
    assert out.attempts == 2 and abs(out.cost_usd - 0.02) < 1e-9


def test_real_abstention_is_not_an_error(monkeypatch):
    A = _fake_client(monkeypatch, '{"abstained": true, "claims": []}', "stop")
    out = A.generate("limit?", S)
    assert out.abstained and out.error is None and out.attempts == 1


def test_v2_coverage_partial_adds_caveat_and_none_abstains(monkeypatch):
    from es.config import get_settings
    from es.generation import answer as A

    monkeypatch.setattr(get_settings(), "prompt_version", "v2")
    outs = iter(
        [
            (
                {
                    "coverage": "partial",
                    "missing": "The default values for each setting",
                    "claims": [{"text": "max_file_size defaults to 10 MiB.", "source_ids": [1]}],
                },
                {"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0},
            ),
            (
                {"coverage": "none", "missing": "the BIOS profile", "claims": []},
                {"prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0},
            ),
        ]
    )
    monkeypatch.setattr(A, "_call", lambda m: next(outs))
    out = A.generate("q", S)
    assert out.coverage == "partial" and not out.abstained
    assert out.text.endswith(
        "The documents I found don't cover the default values for each setting."
    )
    out2 = A.generate("q", S)
    assert out2.abstained and out2.coverage == "none" and out2.citations == []


def test_v2_prompt_and_schema_selected():
    from es.generation.prompt import build_messages, prompt_parts

    sys2, schema2 = prompt_parts("v2")
    assert "exact thing" in sys2 and schema2["json_schema"]["name"] == "cited_answer_v2"
    assert build_messages("q", S, version="v2")[0]["content"] == sys2
