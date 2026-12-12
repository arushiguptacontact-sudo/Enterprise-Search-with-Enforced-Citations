"""Qdrant client factory: remote server if ES_QDRANT_URL is set, else embedded local mode."""

import warnings
from functools import lru_cache
from urllib.parse import urlparse

from qdrant_client import QdrantClient

from es.config import get_settings

LOOPBACK = {"localhost", "127.0.0.1", "::1"}


@lru_cache
def get_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        host = urlparse(s.qdrant_url).hostname
        with warnings.catch_warnings():
            # Plain HTTP is fine on loopback; keep the warning for any remote http:// URL.
            if host in LOOPBACK:
                warnings.filterwarnings("ignore", message="Api key is used with an insecure")
            return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key or None, timeout=60)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(s.qdrant_path))
