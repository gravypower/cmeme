"""Limits applied to uploads before they are parsed.

Uploads are held in memory, never spooled to disk, so both the size of a request
and the number being handled at once have to be bounded.
"""
from __future__ import annotations

from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartParser
from starlette.responses import JSONResponse


class UploadGuard:
    """ASGI middleware. `limits` maps path → (max body bytes, max requests at once)."""

    def __init__(self, app, limits: dict[str, tuple[int, int]]):
        self.app = app
        self.limits = limits
        self.active = dict.fromkeys(limits, 0)
        # Starlette writes uploads above this size to a temporary file. Bodies
        # are capped below it, so that never happens.
        MultiPartParser.spool_max_size = max(size for size, _ in limits.values()) + 1

    async def __call__(self, scope, receive, send):
        path = scope.get("path")
        if scope["type"] != "http" or scope["method"] != "POST" or path not in self.limits:
            return await self.app(scope, receive, send)

        max_bytes, max_active = self.limits[path]
        too_large = f"Upload is too large (max {max_bytes >> 20} MB in total)."
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > max_bytes:
            return await JSONResponse({"detail": too_large}, 413)(scope, receive, send)
        if self.active[path] >= max_active:
            busy = JSONResponse({"detail": "The server is busy — try again in a moment."}, 503,
                                {"Retry-After": "5"})
            return await busy(scope, receive, send)

        received = 0

        async def limited_receive():
            # Chunked requests carry no Content-Length, so count as we go.
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > max_bytes:
                raise HTTPException(413, too_large)
            return message

        self.active[path] += 1
        try:
            await self.app(scope, limited_receive, send)
        finally:
            self.active[path] -= 1
