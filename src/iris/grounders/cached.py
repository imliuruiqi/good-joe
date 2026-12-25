"""Caching decorator wrapping any Grounder with an ActionCache."""

from __future__ import annotations

from iris.core.protocols import ActionCache, Grounder
from iris.core.types import GroundingResult, NormalizedPoint, Screenshot


class CachingGrounder:
    """Decorates any `Grounder` with visual template caching.

    Checks `cache.lookup()` first. On a cache hit, returns immediately without calling the
    underlying model. On a miss, delegates to `inner.locate()` and persists the resulting point
    and surrounding visual patch into `cache`.
    """

    def __init__(
        self,
        inner: Grounder,
        cache: ActionCache,
        *,
        namespace: str = "default",
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._namespace = namespace

    def _cache_key(self, target: str) -> str:
        return f"{self._namespace}::{target.strip().lower()}"

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        key = self._cache_key(target)
        cached = await self._cache.lookup(screenshot, key)
        if cached is not None:
            return cached

        result = await self._inner.locate(screenshot, target, hint=hint)
        await self._cache.store(screenshot, key, result.point)
        return result

    async def invalidate(self, target: str) -> None:
        """Invalidate the cached patch for `target` (e.g., if a click failed to take effect)."""
        await self._cache.invalidate(self._cache_key(target))

    async def health_check(self) -> bool:
        """Delegate health probing to the wrapped grounder if supported."""
        probe = getattr(self._inner, "health_check", None)
        if callable(probe):
            return bool(await probe())
        return True

    async def aclose(self) -> None:
        """Delegate cleanup to the wrapped grounder if supported."""
        close_fn = getattr(self._inner, "aclose", None)
        if callable(close_fn):
            await close_fn()
