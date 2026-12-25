"""Demo page: off by default, this computer only, and no way around the access rules."""

import json
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from es.api import demo
from es.api.main import create_app
from es.config import get_settings
from es.generation.answer import Answer
from es.ingest import index as idx


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(get_settings(), "demo", True)
    return create_app()


def local(app):
    return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000))


def test_off_by_default(monkeypatch):
    monkeypatch.setattr(get_settings(), "demo", False)
    assert local(create_app()).get("/").status_code == 404
    monkeypatch.setattr(get_settings(), "demo", True)
    assert "company search" in local(create_app()).get("/").text


def test_refuses_other_computers_and_other_hostnames(app):
    away = TestClient(app, base_url="http://localhost", client=("192.168.1.9", 5000))
    assert away.get("/").status_code == 403
    rebound = TestClient(app, base_url="http://evil.example", client=("127.0.0.1", 5000))
    assert rebound.post("/demo/ask", json={"user": "admin", "question": "q"}).status_code == 403


def test_groups_come_from_the_fixed_list(app, monkeypatch):
    seen = []

    def fake_ask(question, groups="unset", progress=None):
        seen.append(groups)
        progress("search")
        answer = Answer(text="", citations=[], abstained=True, coverage="none")
        return NS(answer=answer, rerank={}, context=[], timings_ms={"total": 1200.0})

    monkeypatch.setattr("es.pipeline.ask", fake_ask)
    c = local(app)
    for user in ("sales_rep", "new_hire", "admin"):
        r = c.post("/demo/ask", json={"user": user, "question": "q", "groups": ["*"]})
        events = [json.loads(line) for line in r.text.splitlines()]
        assert events[0] == {"step": "search"} and events[1]["answer"]["abstained"]
    assert seen[0] == demo.USERS["sales_rep"]["groups"]
    assert seen[1] == [] and seen[2] is None  # no groups is not the same as admin
    assert c.post("/demo/ask", json={"user": "nobody", "question": "q"}).status_code == 404


def test_restricted_documents_look_the_same_as_missing_ones(app, monkeypatch, tmp_path):
    from qdrant_client import models

    client = QdrantClient(":memory:")
    name = get_settings().collection
    idx.create_collection(client, name, recreate=True)
    payload = {
        "doc_id": "dsid_1",
        "chunk_id": "dsid_1#0",
        "position": 0,
        "title": "Ticket",
        "source": "jira",
        "acl_groups": ["jira:internal-support"],
    }
    vector = {"dense": [0.1] * get_settings().embed_dims}
    client.upsert(name, [models.PointStruct(id=1, vector=vector, payload=payload)])
    monkeypatch.setattr("es.qdrant.get_client", lambda: client)
    monkeypatch.setattr("es.ingest.docstore.get_texts", lambda ids: {i: "text" for i in ids})
    c = local(app)
    assert c.get("/demo/document/dsid_1?user=sre_engineer").json()["passages"][0]["text"] == "text"
    assert c.get("/demo/document/dsid_1?user=admin").status_code == 200
    for user in ("sales_rep", "new_hire"):
        hidden = c.get(f"/demo/document/dsid_1?user={user}")
        missing = c.get(f"/demo/document/nope?user={user}")
        assert hidden.status_code == missing.status_code == 404 and hidden.json() == missing.json()
