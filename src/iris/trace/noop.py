"""No-op tracer implementation used when tracing is disabled."""

from __future__ import annotations

from iris.core.types import Screenshot, TraceEvent


class NoOpTracer:
    """Zero-overhead tracer that discards all events."""

    async def record(
        self,
        event: TraceEvent,
        *,
        screenshot: Screenshot | None = None,
        after_screenshot: Screenshot | None = None,
    ) -> None:
        return None
