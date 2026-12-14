"""API behaviour without network: fake search / ask, real auth, rate limiting and ACL plumbing."""

import json

import pytest
from fastapi.testclient import TestClient

from es.api.auth import KeyStore, add_key, hash_key
from es.api.main import create_app
from es.api.ratelimit import RateLimiter
from es.retrieval.search import Hit, SearchResult

SALES_KEY, ADMIN_KEY, NOGROUP_KEY = "k-sales", "k-admin", "k-nogroups"
ENTRIES = [
    {"key_sha256": hash_key(SALES_KEY), "user": "ben", "groups": ["dept:sales"], "rate_per_min": 3},
    {"key_sha256": hash_key(ADMIN_KEY), "user": "root", "groups": ["*"], "rate_per_min": 100},
    {"key_sha256": hash_key(NOGROUP_KEY), "user": "temp", "groups": [], "rate_per_min": 100},
]


class FakeClock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture
def env(monkeypatch, tmp_path):
    from es.config import get_settings

    monkeypatch.setattr(get_settings(), "data_dir", tmp_path)
    seen = {}

    def fake_search(query, mode=None, limit=None, groups="unset", with_text=False, **kw):
        seen["groups"] = groups
        h = Hit(
            chunk_id="d1#0",
            doc_id="d1",
            score=0.9,
            payload={"title": "T", "source": "jira", "url": "erb://x", "ts": None},
            text="some text",
        )
        return SearchResult(hits=[h], timings_ms={"qdrant": 1.0})

    class FakeAsk:
        def __init__(self, groups, error=None):
            self.groups, self.error = groups, error

        def to_dict(self):
            return {
                "answer": "A [1]",
                "abstained": False,
                "coverage": "full",
                "missing": "",
                "error": self.error,
                "citations": [
                    {
                        "n": 1,
                        "doc_id": "d1",
                        "title": "T",
                        "source": "jira",
                        "url": "erb://x",
                        "ts": None,
                        "snippet": "s",
                        "chunk_ids": ["d1#0"],
                    }
                ],
                "cost_usd": 0.02,
                "rerank_cost_usd": 0.003,
                "timings_ms": {"total": 10.0},
                "dropped_claims": [],
                "attempts": 1,
            }

    def fake_ask(question, groups="unset", **kw):
        seen["groups"] = groups
        return FakeAsk(groups, error=seen.get("force_error"))

    monkeypatch.setattr("es.retrieval.search.search", fake_search)
    monkeypatch.setattr("es.pipeline.ask", fake_ask)
    clock = FakeClock()
    app = create_app(keys=KeyStore(ENTRIES), limiter=RateLimiter(clock=clock))
    return TestClient(app), seen, clock, tmp_path


def auth(k):
    return {"Authorization": f"Bearer {k}"}


def test_requires_valid_key(env):
    c, *_ = env
    assert c.post("/search", json={"query": "q"}).status_code == 401
    assert c.post("/search", json={"query": "q"}, headers=auth("wrong")).status_code == 401
    assert (
        c.post("/search", json={"query": "q"}, headers={"X-API-Key": SALES_KEY}).status_code == 200
    )


def test_groups_come_from_key_not_request(env):
    c, seen, *_ = env
    r = c.post("/search", json={"query": "q", "groups": ["*"]}, headers=auth(SALES_KEY))
    assert r.status_code == 200 and seen["groups"] == ["dept:sales"]  # extra field ignored
    c.post("/ask", json={"question": "q"}, headers=auth(ADMIN_KEY))
    assert seen["groups"] is None  # admin = unfiltered
    c.post("/ask", json={"question": "q"}, headers=auth(NOGROUP_KEY))
    assert seen["groups"] == []  # no groups = company-wide docs only, NOT admin


def test_rate_limit_429_then_recovers(env):
    c, _, clock, _ = env
    codes = [
        c.post("/search", json={"query": "q"}, headers=auth(SALES_KEY)).status_code
        for _ in range(4)
    ]
    assert codes == [200, 200, 200, 429]
    r = c.post("/search", json={"query": "q"}, headers=auth(SALES_KEY))
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    clock.t += 20  # 3/min -> one token every 20 s
    assert c.post("/search", json={"query": "q"}, headers=auth(SALES_KEY)).status_code == 200


def test_ask_shape_request_id_and_feedback(env):
    c, _, _, tmp = env
    r = c.post("/ask", json={"question": "q"}, headers=auth(ADMIN_KEY))
    body = r.json()
    assert r.status_code == 200 and body["citations"][0]["doc_id"] == "d1"
    assert "chunk_ids" not in body["citations"][0]  # internal fields not exposed
    rid = r.headers["x-request-id"]
    assert body["request_id"] == rid
    # another user can't leave feedback on someone else's answer
    assert (
        c.post(
            "/feedback", json={"request_id": rid, "rating": "up"}, headers=auth(NOGROUP_KEY)
        ).status_code
        == 403
    )
    assert (
        c.post(
            "/feedback",
            json={"request_id": rid, "rating": "down", "comment": "wrong date"},
            headers=auth(ADMIN_KEY),
        ).status_code
        == 200
    )
    rec = json.loads((tmp / "feedback.jsonl").read_text())
    assert rec["user"] == "root" and rec["rating"] == "down" and rec["known_request"]


def test_model_failure_is_502_and_input_limits(env):
    c, seen, *_ = env
    seen["force_error"] = "cut off"
    assert c.post("/ask", json={"question": "q"}, headers=auth(ADMIN_KEY)).status_code == 502
    assert c.post("/ask", json={"question": ""}, headers=auth(ADMIN_KEY)).status_code == 422
    assert c.post("/ask", json={"question": "x" * 2001}, headers=auth(ADMIN_KEY)).status_code == 422
    assert (
        c.post("/search", json={"query": "q", "limit": 500}, headers=auth(ADMIN_KEY)).status_code
        == 422
    )


def test_add_key_stores_only_hash(tmp_path):
    p = tmp_path / "keys.json"
    key = add_key("ana", ["slack:eng-ml"], 10, path=p)
    raw = p.read_text()
    assert key not in raw and hash_key(key) in raw
    assert oct(p.stat().st_mode)[-3:] == "600"
    who = KeyStore(json.loads(raw)).authenticate(key)
    assert who.user == "ana" and who.groups == ("slack:eng-ml",) and not who.is_admin
