"""The API runs requests in a thread pool: the sqlite-backed stores must survive that."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

from es.config import get_settings
from es.ingest import docstore
from es.retrieval import llm_rerank as L
from es.retrieval.search import Hit


def test_rerank_cache_and_docstore_are_thread_safe(monkeypatch, tmp_path):
    s = get_settings()
    monkeypatch.setattr(s, "cache_dir", tmp_path)
    monkeypatch.setattr(s, "data_dir", tmp_path)
    monkeypatch.setattr(s, "text_store", "sqlite")
    L._cache.cache_clear()
    reply = NS(
        choices=[NS(message=NS(content='{"ranked_ids": [2, 1]}'))],
        usage=NS(model_extra={"cost": 0.0}),
    )
    client = NS(chat=NS(completions=NS(create=lambda **k: reply)))
    monkeypatch.setattr(L, "chat_client", lambda: client)
    hits = [Hit(f"d{i}#0", f"d{i}", 1.0, {"title": "T"}, "text") for i in range(3)]

    def work(i):
        ranked, info = L.llm_rerank(f"question {i % 40}", hits)
        return [h.doc_id for h in ranked], info["fallback"], docstore.get_texts(["x#0"])

    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(work, range(800)))
    assert all(o == (["d1", "d0", "d2"], False, {}) for o in out)
    L._cache.cache_clear()
