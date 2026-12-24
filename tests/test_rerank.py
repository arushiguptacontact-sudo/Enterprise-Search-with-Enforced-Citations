import pytest

from es.retrieval import rerank as rr
from es.retrieval.search import Hit


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    from es.config import get_settings

    monkeypatch.setattr(get_settings(), "cache_dir", tmp_path)
    rr._cache.cache_clear()
    yield
    rr._cache.cache_clear()


def hits(n):
    return [
        Hit(
            chunk_id=f"d{i}#0",
            doc_id=f"d{i}",
            score=1.0 / (i + 1),
            payload={"title": f"T{i}"},
            text=f"text {i}",
        )
        for i in range(n)
    ]


def test_reorders_by_score_and_caches(monkeypatch):
    calls = []

    def fake(model, query, passages):
        calls.append(len(passages))
        return [float(p.endswith("2")) for p in passages]  # d2 most relevant

    monkeypatch.setattr(rr, "_score_uncached", fake)
    out, st = rr.rerank_hits("q", hits(4), top_n=2, model="local:x")
    assert out[0].doc_id == "d2" and len(out) == 2 and not st["fallback"]
    assert out[0].payload["rerank_score"] == 1.0
    # second call: everything cached, scorer not invoked again
    rr.rerank_hits("q", hits(4), top_n=2, model="local:x")
    assert calls == [4]


def test_falls_back_to_fused_order_on_error(monkeypatch):
    def boom(*a, **k):
        raise TimeoutError("reranker down")

    monkeypatch.setattr(rr, "_score_uncached", boom)
    out, st = rr.rerank_hits("q", hits(5), top_n=3, model="cohere:x")
    assert [h.doc_id for h in out] == ["d0", "d1", "d2"]
    assert st["fallback"] and "TimeoutError" in st["error"]


def test_llm_reranker_routes_and_falls_back(monkeypatch, tmp_path):
    from es.retrieval import llm_rerank as L

    L._cache.cache_clear()

    class Boom:
        def __getattr__(self, name):
            raise ConnectionError("api down")

    monkeypatch.setattr(L, "chat_client", lambda: Boom())
    out, info = rr.rerank_hits("q", hits(5), top_n=3, model="llm:some/model")
    assert [h.doc_id for h in out] == ["d0", "d1", "d2"] and info["fallback"]
    L._cache.cache_clear()


def test_llm_reranker_orders_by_returned_ids(monkeypatch):
    from types import SimpleNamespace as NS

    from es.retrieval import llm_rerank as L

    L._cache.cache_clear()
    reply = NS(
        choices=[NS(message=NS(content='{"ranked_ids": [4, 2, 99, 4]}'))],
        usage=NS(model_extra={"cost": 0.001}),
    )
    client = NS(chat=NS(completions=NS(create=lambda **k: reply)))
    monkeypatch.setattr(L, "chat_client", lambda: client)
    out, info = rr.rerank_hits("q", hits(5), top_n=4, model="llm:some/model")
    # picked ids first (invalid 99 and duplicate 4 ignored), then the rest in fused order
    assert [h.doc_id for h in out] == ["d3", "d1", "d0", "d2"] and info["n_ranked"] == 2
    L._cache.cache_clear()


def test_keep_top_protects_search_results_without_growing_the_context():
    fused = hits(6)
    ranked = [fused[i] for i in (4, 0, 5, 3, 1, 2)]
    ids = [h.doc_id for h in rr.keep_top(ranked, fused, keep=2, top_n=3)]
    assert ids == ["d4", "d0", "d1"]  # d1 replaces d5; d0 was already in
    assert rr.keep_top(ranked, fused, keep=0, top_n=3) == ranked[:3]
    assert len(rr.keep_top(ranked, fused, keep=9, top_n=3)) == 3
