"""No-op action cache used when visual caching is disabled."""

from __future__ import annotations

from iris.core.types import GroundingResult, NormalizedPoint, Screenshot


class NoOpActionCache:
    """Cache implementation that always misses and stores nothing."""

    async def lookup(
        self,
        screenshot: Screenshot,
        key: str,
    ) -> GroundingResult | None:
        return None

    async def store(
        self,
        screenshot: Screenshot,
        key: str,
        point: NormalizedPoint,
    ) -> None:
        return None

    async def invalidate(self, key: str) -> None:
        return None
