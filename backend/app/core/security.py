"""Security headers and lightweight sliding-window rate-limiting middleware."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.exceptions import build_error_response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline defensive HTTP headers to all API responses."""

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "geolocation=(), microphone=(), camera=()"
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client-IP sliding-window rate limiter returning uniform 429 JSON envelopes.

    Single-process in-memory implementation suited for demo/portfolio deployments.
    For multi-replica production deployments, back this with Redis.
    """

    def __init__(
        self,
        app: Callable,
        *,
        requests_per_minute: int = 120,
        exempt_paths: frozenset[str] = frozenset({"/api/v1/health"}),
    ) -> None:
        super().__init__(app)
        self._limit = requests_per_minute
        self._window_sec = 60.0
        self._exempt = exempt_paths
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.url.path in self._exempt or request.method == "OPTIONS":
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        cutoff = now - self._window_sec
        bucket = self._hits[client_ip]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self._limit:
            return build_error_response(
                code="rate_limited",
                message=f"Rate limit exceeded ({self._limit} requests/minute).",
                status_code=429,
                details={"limit_per_minute": self._limit},
            )

        bucket.append(now)
        return await call_next(request)
