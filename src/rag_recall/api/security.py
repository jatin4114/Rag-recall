"""API key check, same-origin enforcement and rate limiting."""

import hmac
import threading
import time
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from rag_recall.config import Settings


class RateLimiter:
    """Fixed one-minute window per client. Per process, which suits a single instance."""

    def __init__(self, per_minute: int, clock=time.monotonic) -> None:
        self.per_minute = per_minute
        self._clock = clock
        self._window = -1
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        with self._lock:
            window = int(self._clock() // 60)
            if window != self._window:
                self._window, self._counts = window, {}
            self._counts[client] = self._counts.get(client, 0) + 1
            return self._counts[client] <= self.per_minute


def guard(settings: Settings, limiter: RateLimiter):
    def dependency(request: Request) -> None:
        # Browsers send Origin on cross-site writes; refuse them so that a web page
        # cannot drive a locally running instance.
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "cross-origin requests are not allowed")
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "60"})
        if settings.api_key:
            supplied = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(supplied.encode(), settings.api_key.encode()):
                raise HTTPException(401, "missing or invalid API key")

    return dependency
