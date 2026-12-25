"""Demo page: ask questions as different people and open the cited sources.

    ES_DEMO=true uvicorn es.api.main:app --port 8000     then open http://localhost:8000

Off by default, and it only answers requests from this computer: anyone who can reach it can
switch to any of the users below and spend model credit. The real endpoints (/search, /ask)
are unchanged and still need an API key.

The page sends a user name, never groups. Groups come from the fixed list here and go through
the same Qdrant access filter as the real API, for answers and for opening a document.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from es.api.ratelimit import RateLimiter
from es.config import get_settings

PAGE = Path(__file__).parent / "static" / "demo.html"
LOCAL = {"127.0.0.1", "::1", "localhost"}
ASKS_PER_MINUTE = 10  # for the whole page, not per user

USERS: dict[str, dict] = {
    "sre_engineer": {
        "label": "SRE engineer",
        "sees": "Engineering channels, GitHub, Linear, internal support tickets, own inbox",
        "groups": [
            "slack:eng-sre",
            "slack:incidents",
            "slack:eng-oncall",
            "slack:eng-platform",
            "github:redwood",
            "linear:engineering",
            "jira:internal-support",
            "drive:engineering",
            "user:karthik_iyer",
        ],
    },
    "sales_rep": {
        "label": "Sales rep",
        "sees": "CRM records, sales calls, the sales channel and drive, own inbox",
        "groups": [
            "dept:sales",
            "slack:sales",
            "fireflies:sales-calls",
            "drive:go-to-market",
            "user:ben_carter",
        ],
    },
    "new_hire": {"label": "New hire", "sees": "Company-wide pages only", "groups": []},
    "admin": {"label": "Admin", "sees": "Everything", "groups": ["*"]},
}

EXAMPLES = [
    {
        "question": "What caused the nightly evaluation cron jobs in the production us-east "
        "cluster to fail with an invalid refresh token error after an identity provider "
        "policy change?",
        "shows": "Only engineers can open the ticket behind this one",
        "user": "sre_engineer",
    },
    {
        "question": "What latency goals did the founder of Birch Branch Apps mention for short "
        "in-app chat responses during their early discovery call?",
        "shows": "Only sales can open this customer record",
        "user": "sales_rep",
    },
    {
        "question": "What does Redwood Private on-prem recommend for signing backup manifests?",
        "shows": "The company changed its guidance on this",
        "user": "new_hire",
    },
    {
        "question": "For enterprise private deployments, what numeric BGP community value(s) "
        'correspond to the "redwood-shield" policy?',
        "shows": "A detail that was never written down",
        "user": "admin",
    },
]


class DemoAsk(BaseModel):
    user: str
    question: str = Field(min_length=1, max_length=2000)


def groups_for(user: str) -> list[str] | None:
    if user not in USERS:
        raise HTTPException(404, "unknown demo user")
    groups = USERS[user]["groups"]
    return None if groups == ["*"] else list(groups)


def local_only(request: Request) -> None:
    client = request.client.host if request.client else ""
    if client not in LOCAL or request.url.hostname not in LOCAL:
        raise HTTPException(403, "the demo page only works on the computer running it")


def answer_payload(result) -> dict:
    a = result.answer
    cost = a.cost_usd + result.rerank.get("cost_usd", 0.0)
    return {
        "claims": [{k: c[k] for k in ("text", "docs", "chunks")} for c in a.claims],
        "missing": a.missing if a.coverage != "full" else "",
        "abstained": a.abstained,
        "error": bool(a.error),
        "citations": [
            {"n": c.n, "doc_id": c.doc_id, "title": c.title, "source": c.source, "ts": c.ts}
            for c in a.citations
        ],
        "read": {
            "passages": len(result.context),
            "documents": len({h.doc_id for h in result.context}),
        },
        "seconds": round(result.timings_ms["total"] / 1000, 1),
        "cost_usd": round(cost, 4),
    }


def build_router(limiter: RateLimiter | None = None) -> APIRouter:
    limiter = limiter or RateLimiter()
    router = APIRouter(dependencies=[Depends(local_only)], include_in_schema=False)

    @router.get("/")
    def page():
        return FileResponse(PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})

    @router.get("/demo/setup")
    def setup():
        users = [{"id": k, "label": u["label"], "sees": u["sees"]} for k, u in USERS.items()]
        return {"users": users, "examples": EXAMPLES}

    @router.post("/demo/ask")
    def demo_ask(body: DemoAsk):
        from es.pipeline import ask

        groups = groups_for(body.user)
        ok, wait = limiter.allow("demo", ASKS_PER_MINUTE)
        if not ok:
            raise HTTPException(429, f"Too many questions at once. Try again in {wait:.0f} s.")
        events: queue.Queue = queue.Queue()

        def work() -> None:
            try:
                result = ask(
                    body.question, groups=groups, progress=lambda step: events.put({"step": step})
                )
                events.put({"answer": answer_payload(result)})
            except Exception as e:  # noqa: BLE001 - tell the page; details stay in the log
                import logging

                logging.getLogger("es.api").exception("demo question failed")
                events.put({"failed": type(e).__name__})
            events.put(None)

        def stream() -> Iterator[str]:
            threading.Thread(target=work, daemon=True).start()
            while (event := events.get()) is not None:
                yield json.dumps(event) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    @router.get("/demo/document/{doc_id}")
    def document(doc_id: str, user: str):
        """One document's passages, if this user may read it. A restricted document and one
        that doesn't exist give the same answer, so neither reveals that it exists."""
        from qdrant_client import models

        from es.ingest.docstore import get_texts
        from es.qdrant import get_client
        from es.retrieval.search import acl_filter

        access = acl_filter(groups_for(user))
        must = [models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        must += access.must if access else []
        points, _ = get_client().scroll(
            get_settings().collection,
            scroll_filter=models.Filter(must=must),
            limit=200,
            with_payload=True,
        )
        if not points:
            raise HTTPException(404, "This user can't open that document.")
        rows = sorted((p.payload for p in points), key=lambda p: p["position"])
        texts = get_texts([r["chunk_id"] for r in rows])
        first = rows[0]
        return {
            "doc_id": doc_id,
            "title": first["title"],
            "source": first["source"],
            "container": first.get("container"),
            "ts": first.get("ts"),
            "passages": [
                {"chunk_id": r["chunk_id"], "text": texts.get(r["chunk_id"], "")} for r in rows
            ],
        }

    return router
