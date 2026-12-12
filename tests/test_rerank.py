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
