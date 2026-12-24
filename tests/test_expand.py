from es.retrieval import expand as E
from es.retrieval.search import Hit


def h(doc, pos, n=5):
    return Hit(
        chunk_id=f"{doc}#{pos}",
        doc_id=doc,
        score=1.0,
        payload={"position": pos, "n_chunks": n, "title": doc},
        text=f"{doc} {pos}",
    )


def test_neighbors_inserted_after_top_chunks_and_capped(monkeypatch):
    monkeypatch.setattr(E, "get_texts", lambda ids: {i: f"text {i}" for i in ids})
    hits = [h("A", 2), h("B", 0), h("A", 3), h("C", 4)]
    out = E.expand_neighbors(hits, top=2, max_chunks=6)
    ids = [x.chunk_id for x in out]
    # A#2 -> A#1 inserted (A#3 already present), B#0 -> B#1 (no B#-1); then rest; cap 6
    assert ids == ["A#2", "A#1", "B#0", "B#1", "A#3", "C#4"]
    assert out[1].payload["expanded_from"] == "A#2" and out[1].text == "text A#1"


def test_no_expansion_when_top_zero(monkeypatch):
    monkeypatch.setattr(E, "get_texts", lambda ids: {})
    hits = [h("A", 1), h("B", 1)]
    assert E.expand_neighbors(hits, top=0, max_chunks=10) == hits


def test_full_documents_in_reading_order_without_losing_hits(monkeypatch):
    monkeypatch.setattr(E, "get_texts", lambda ids: {i: f"text {i}" for i in ids})
    hits = [h("A", 2, 4), h("B", 0, 3), h("A", 0, 4), h("C", 1, 3)]
    ids = [x.chunk_id for x in E.expand_documents(hits, top_docs=2, max_per_doc=10)]
    assert ids == ["A#0", "A#1", "A#2", "A#3", "B#0", "B#1", "B#2", "C#1"]


def test_long_documents_are_windowed_but_keep_every_retrieved_chunk(monkeypatch):
    monkeypatch.setattr(E, "get_texts", lambda ids: {i: "t" for i in ids})
    hits = [h("A", 10, 30), h("A", 29, 30)]
    ids = [x.chunk_id for x in E.expand_documents(hits, top_docs=1, max_per_doc=4)]
    assert ids == ["A#8", "A#9", "A#10", "A#11", "A#29"]
