"""Caching decorator wrapping any Grounder with an ActionCache."""

from __future__ import annotations

from collections.abc import Sequence

from joe.core.protocols import ActionCache, Grounder
from joe.core.types import GroundingResult, NormalizedPoint, Screenshot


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

    async def locate_batch(
        self,
        screenshot: Screenshot,
        targets: Sequence[str],
        *,
        hints: Sequence[NormalizedPoint | None] | None = None,
    ) -> list[GroundingResult]:
        """Serve cached visual hits immediately and batch all cache misses into one call."""
        target_list = list(targets)
        hint_list: list[NormalizedPoint | None] = (
            list(hints) if hints is not None else [None] * len(target_list)
        )
        resolved: list[GroundingResult | None] = [None] * len(target_list)
        miss_indices: list[int] = []
        miss_targets: list[str] = []
        miss_hints: list[NormalizedPoint | None] = []

        for idx, (target, hint) in enumerate(zip(target_list, hint_list, strict=True)):
            cached = await self._cache.lookup(screenshot, self._cache_key(target))
            if cached is not None:
                resolved[idx] = cached
            else:
                miss_indices.append(idx)
                miss_targets.append(target)
                miss_hints.append(hint)

        if miss_targets:
            batch_fn = getattr(self._inner, "locate_batch", None)
            if len(miss_targets) > 1 and callable(batch_fn):
                miss_results: list[GroundingResult] = await batch_fn(
                    screenshot, miss_targets, hints=miss_hints
                )
            else:
                miss_results = [
                    await self._inner.locate(screenshot, t, hint=h)
                    for t, h in zip(miss_targets, miss_hints, strict=True)
                ]
            for idx, target, res in zip(miss_indices, miss_targets, miss_results, strict=True):
                await self._cache.store(screenshot, self._cache_key(target), res.point)
                resolved[idx] = res

        return [res for res in resolved if res is not None]

    async def invalidate(self, target: str) -> None:
        """Invalidate the cached patch for `target` (e.g., if a click failed to take effect)."""
        await self._cache.invalidate(self._cache_key(target))

    async def health_check(self) -> bool:
        """Delegate health probing to the wrapped grounder if supported."""
        probe = getattr(self._inner, "health_check", None)
        if callable(probe):
            return bool(await probe())
        return True

    async def prefetch(self, screenshot: Screenshot) -> str | None:
        """Forward speculative visual prefetching to the wrapped grounder if supported."""
        prefetch_fn = getattr(self._inner, "prefetch", None)
        if callable(prefetch_fn):
            res = await prefetch_fn(screenshot)
            return str(res) if isinstance(res, str) else None
        return None

    async def aclose(self) -> None:
        """Delegate cleanup to the wrapped grounder if supported."""
        close_fn = getattr(self._inner, "aclose", None)
        if callable(close_fn):
            await close_fn()
