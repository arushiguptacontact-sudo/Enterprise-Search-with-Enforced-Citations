from es.config import Settings


def test_defaults_are_sane():
    s = Settings()
    assert s.embed_dims in (1024, 3072)
    assert 0 < s.chunk_overlap_ratio < 0.5
    assert s.rerank_top_n <= s.prefetch_k
