"""Per-user token bucket. In-process only: with several server instances each one keeps its own
buckets, so the effective limit is per instance (fine for one Cloud Run instance; use a shared
store such as Redis to enforce a global limit)."""

from __future__ import annotations

import threading
import time


class RateLimiter:
    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # user -> (tokens, last_ts)

    def allow(self, user: str, per_minute: int) -> tuple[bool, float]:
        """Returns (allowed, seconds until the next token if not allowed)."""
        if per_minute <= 0:
            return True, 0.0
        rate = per_minute / 60.0
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.get(user, (float(per_minute), now))
            tokens = min(float(per_minute), tokens + (now - last) * rate)
            if tokens >= 1.0:
                self._buckets[user] = (tokens - 1.0, now)
                return True, 0.0
            self._buckets[user] = (tokens, now)
            return False, (1.0 - tokens) / rate
