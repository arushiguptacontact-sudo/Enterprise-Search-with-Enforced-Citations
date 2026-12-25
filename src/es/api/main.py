"""FastAPI service: `uvicorn es.api.main:app --port 8000`.

Endpoints
- GET  /healthz    liveness + Qdrant reachability (no auth)
- POST /search     ACL-filtered hybrid search, ranked chunks with citation metadata
- POST /ask        full pipeline: retrieve -> rerank -> answer with validated citations
- POST /feedback   thumbs up/down + comment on a previous /ask (by request_id)

Auth: `Authorization: Bearer <key>` or `X-API-Key: <key>`. The key decides the user and their
access groups (es.api.auth); requests can't pass their own groups.
Logs are one JSON line per request with request_id, user, status and timings, never the question
or answer text (they may contain personal or confidential data).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from es.api.auth import KeyStore, Principal, load_keys
from es.api.ratelimit import RateLimiter
from es.config import get_settings

log = logging.getLogger("es.api")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=10, ge=1, le=50)
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=8, max_length=64)
    rating: Literal["up", "down"]
    comment: str = Field(default="", max_length=2000)


def _groups(p: Principal) -> list[str] | None:
    """None = admin (no filter). Never returns None for a non-admin key."""
    return None if p.is_admin else list(p.groups)


def principal(request: Request) -> Principal:
    auth = request.headers.get("authorization", "")
    key = (
        auth[7:].strip() if auth.lower().startswith("bearer ") else request.headers.get("x-api-key")
    )
    store = request.app.state.keys or KeyStore([])
    p = store.authenticate(key)
    if p is None:
        raise HTTPException(
            401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"}
        )
    request.state.user = p.user
    ok, retry = request.app.state.limiter.allow(p.user, p.rate_per_min)
    if not ok:
        raise HTTPException(
            429, "rate limit exceeded", headers={"Retry-After": str(max(1, round(retry)))}
        )
    return p


# Module level on purpose: with postponed annotations FastAPI resolves this name from
# module globals, so a local alias inside create_app() would be read as a query parameter.
Auth = Annotated[Principal, Depends(principal)]


def create_app(keys: KeyStore | None = None, limiter: RateLimiter | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.keys is None:
            app.state.keys = KeyStore(load_keys())
        from es.tracing import init_tracing

        init_tracing()
        yield

    # FastAPI's native OpenTelemetry "logs" feature calls a get_logger() signature that
    # opentelemetry 1.46 (pulled in by Arize tracing) no longer accepts, and it would export
    # exception messages that can contain request text. Request spans stay on.
    app = FastAPI(
        title="Enterprise Search",
        version="0.1.0",
        lifespan=lifespan,
        telemetry={"logs": False},
    )
    app.state.keys = keys
    app.state.limiter = limiter or RateLimiter()
    app.state.ask_log = {}  # request_id -> user, so feedback can be tied to who asked

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["x-request-id"] = rid
        log.info(
            json.dumps(
                {
                    "request_id": rid,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "user": getattr(request.state, "user", None),
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                    **getattr(request.state, "log_extra", {}),
                }
            )
        )
        return response

    @app.get("/healthz")
    def healthz():
        from es.qdrant import get_client

        s = get_settings()
        try:
            n = get_client().count(s.collection, exact=False).count
        except Exception as e:  # noqa: BLE001 - report, don't crash
            return JSONResponse({"status": "degraded", "qdrant": f"{type(e).__name__}"}, 503)
        return {"status": "ok", "collection": s.collection, "points": n}

    @app.post("/search")
    def search_endpoint(body: SearchRequest, request: Request, p: Auth):
        from es.retrieval.search import search

        res = search(
            body.query, mode=body.mode, limit=body.limit, groups=_groups(p), with_text=True
        )
        request.state.log_extra = {"hits": len(res.hits)}
        return {
            "request_id": request.state.request_id,
            "results": [
                {
                    "rank": i,
                    "doc_id": h.doc_id,
                    "chunk_id": h.chunk_id,
                    "score": h.score,
                    "title": h.payload.get("title"),
                    "source": h.payload.get("source"),
                    "url": h.payload.get("url"),
                    "ts": h.payload.get("ts"),
                    "snippet": h.text[:400],
                }
                for i, h in enumerate(res.hits, 1)
            ],
            "timings_ms": {k: round(v, 1) for k, v in res.timings_ms.items()},
        }

    @app.post("/ask")
    def ask_endpoint(body: AskRequest, request: Request, p: Auth):
        from es.pipeline import ask

        r = ask(body.question, groups=_groups(p)).to_dict()
        rid = request.state.request_id
        request.app.state.ask_log[rid] = p.user
        request.state.log_extra = {
            "abstained": r["abstained"],
            "coverage": r["coverage"],
            "error": bool(r["error"]),
            "citations": len(r["citations"]),
            "cost_usd": r["cost_usd"],
            "rerank_cost_usd": r["rerank_cost_usd"],
            "timings_ms": r["timings_ms"],
        }
        if r["error"]:
            raise HTTPException(502, "the answer model failed; please retry")
        return {
            "request_id": rid,
            "answer": r["answer"],
            "abstained": r["abstained"],
            "coverage": r["coverage"],
            "citations": [
                {k: c[k] for k in ("n", "doc_id", "title", "source", "url", "ts", "snippet")}
                for c in r["citations"]
            ],
            "timings_ms": r["timings_ms"],
        }

    @app.post("/feedback")
    def feedback(body: FeedbackRequest, request: Request, p: Auth):
        asked_by = request.app.state.ask_log.get(body.request_id)
        if asked_by is not None and asked_by != p.user:
            raise HTTPException(403, "feedback must come from the user who asked")
        path = get_settings().data_dir / "feedback.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        "user": p.user,
                        "request_id": body.request_id,
                        "rating": body.rating,
                        "comment": body.comment,
                        "known_request": asked_by is not None,
                    }
                )
                + "\n"
            )
        return {"status": "recorded"}

    if get_settings().demo:
        from es.api.demo import build_router

        app.include_router(build_router())

    return app


logging.basicConfig(level=logging.INFO, format="%(message)s")
app = create_app()
