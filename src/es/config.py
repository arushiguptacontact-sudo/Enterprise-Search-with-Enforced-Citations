"""Central configuration. Every tunable that evals sweep lives here."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="ES_", extra="ignore")

    # --- Provider: "openrouter" routes embeddings, chat and rerank through one
    # OpenAI-compatible endpoint; "native" calls OpenAI / Anthropic / Cohere directly. ---
    provider: Literal["openrouter", "native"] = "openrouter"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # --- API keys (read without prefix via aliases below) ---
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    cohere_api_key: str = ""
    arize_space_id: str = ""
    arize_api_key: str = ""

    # --- Paths ---
    data_dir: Path = ROOT / "data"
    cache_dir: Path = ROOT / ".cache"
    results_dir: Path = ROOT / "results"
    demo: bool = False  # serve the demo page at / for this computer only (es.api.demo)
    api_keys_file: Path = ROOT / "api_keys.json"  # hashes only; see es.api.auth

    # --- Qdrant: url wins; otherwise embedded local mode at qdrant_path ---
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: Path = ROOT / ".qdrant"
    collection: str = "erb_source_aware_1024"
    # Where chunk text is read from at query time: the local SQLite docstore (default, ADR 004),
    # or the "text" payload field in Qdrant (cloud: the container then holds no data files).
    text_store: Literal["sqlite", "qdrant"] = "sqlite"

    # --- Chunking ---
    chunker: Literal["baseline", "source_aware"] = "source_aware"
    chunk_tokens: int = 500
    chunk_overlap_ratio: float = 0.15
    baseline_chunk_tokens: int = 512
    baseline_overlap_tokens: int = 64
    slack_window_msgs: int = 15
    slack_overlap_msgs: int = 2

    # --- Embeddings ---
    # Qwen3-Embedding-8B via OpenRouter (~$0.01/1M tokens -> ~$6 for the corpus) vs
    # text-embedding-3-large ($0.13/1M -> ~$80). Compared on a subset in ADR 003.
    embed_model: str = "qwen/qwen3-embedding-8b"
    # Native size is 4096; Qwen3 is Matryoshka-trained, so the first 1024 dims re-normalized
    # are a valid embedding. 1.45M x 4096 float32 = 24 GB would not fit this machine.
    embed_dims: int = 1024
    # Asymmetric retrieval: Qwen3 expects an instruction on queries only, never on documents.
    embed_query_instruction: str = (
        "Given a question from an employee, retrieve internal company documents "
        "(Slack, email, tickets, wiki pages, meeting notes) that answer it"
    )
    # Measured on OpenRouter: 128 x 8 concurrent = 12 chunks/s; 32 x 32 = 180 chunks/s.
    embed_batch: int = 32  # inputs per API request
    # batch = OpenAI Batch API (50% cheaper, native provider only); OpenRouter has no batch API
    embed_mode: Literal["batch", "sync"] = "sync"
    embed_sync_tpm: int = 20_000_000  # token-per-minute budget for sync mode
    # Spend guards (OpenRouter): never route to a provider above this price, and stop the
    # run once the billed cost reported by OpenRouter reaches the budget.
    embed_max_price_per_m: float = 0.02  # USD per 1M input tokens
    embed_budget_usd: float = 8.0
    sparse_model: str = "Qdrant/bm25"

    # --- Index (HNSW / quantization) ---
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    hnsw_ef: int = 512  # search-time; 99.4% agreement with exact top-50 at ~10 ms (ADR 010)
    quantization: Literal["none", "int8"] = "int8"
    vectors_on_disk: bool = True  # originals on disk (float16), int8 copies in RAM

    # --- Retrieval ---
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    fusion: Literal["rrf", "dbsf"] = "rrf"
    prefetch_k: int = 50
    rerank: bool = True  # Claude Haiku listwise rerank of the top 100 (ADR 007)
    # "local:<fastembed cross-encoder>" (free, CPU) or "cohere:<model>" (API). See ADR 005.
    # "llm:<model>" (listwise, ADR 007), "local:<cross-encoder>" or "cohere:<model>"
    reranker: str = "llm:anthropic/claude-haiku-5.5"
    # Also search three rewordings of the question written by Haiku (ADR 012). Needs reranking.
    # For cheaper, faster answers: ES_REWRITE_QUERIES=false with ES_RERANK_TOP_N=8.
    rewrite_queries: bool = True
    rerank_pool: int = 100  # fused candidates shown to the reranker
    # Always send search's first N results, even if the reranker leaves them out. On dev, 2 gave
    # +2.3 points of gold docs in context (3 better, 0 worse). See ADR 011.
    rerank_keep_top: int = 2
    rerank_model: str = "rerank-v4.0-pro"
    rerank_top_n: int = 16  # chunks for the answer model; 16 keeps the documents rewording finds

    # --- Generation ---
    gen_model: str = "claude-sonnet-5-5"
    prompt_version: str = "v2"  # entity matching + coverage/missing (ADR 008); "v1" = original
    # Context expansion: for the first N chunks, also send the chunk before and after from the
    # same document, so details split across chunks arrive together. 0 = off.
    expand_neighbors_top: int = 4
    # Instead of neighbours, send the best N documents in full (up to max_chunks_per_doc each).
    # When on, it replaces neighbour expansion (ADR 011). 0 = off.
    expand_docs_top: int = 3
    max_chunks_per_doc: int = 10
    max_context_chunks: int = 14
    judge_model: str = "claude-opus-5-5"
    # Includes the model's reasoning tokens. 1024 truncated long multi-claim answers mid-JSON.
    gen_max_tokens: int = 4096
    citation_retry: bool = True
    llm_entailment_check: bool = False

    # --- Timeouts (seconds) ---
    rerank_timeout: float = 5.0
    llm_timeout: float = 120.0  # a 4096-token answer can take well over 30 s


@lru_cache
def get_settings() -> Settings:
    import os

    from dotenv import dotenv_values

    s = Settings()
    # Allow conventional unprefixed vendor key names, from the environment or from .env.
    dotenv = {k: v for k, v in dotenv_values(ROOT / ".env").items() if v}
    for field, env in [
        ("openrouter_api_key", "OPENROUTER_API_KEY"),
        ("openai_api_key", "OPENAI_API_KEY"),
        ("anthropic_api_key", "ANTHROPIC_API_KEY"),
        ("cohere_api_key", "COHERE_API_KEY"),
        ("arize_space_id", "ARIZE_SPACE_ID"),
        ("arize_api_key", "ARIZE_API_KEY"),
    ]:
        value = os.getenv(env) or dotenv.get(env)
        if not getattr(s, field) and value:
            setattr(s, field, value)
    return s
