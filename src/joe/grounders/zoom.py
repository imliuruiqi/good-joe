"""Two-stage coarse-to-fine Zoom-in Grounder decorator for high-resolution (e.g. 4K) displays."""

from __future__ import annotations

import time

from joe.core.geometry import clamp01
from joe.core.protocols import Grounder
from joe.core.types import GroundingResult, NormalizedBox, NormalizedPoint, Screenshot


def _build_crop_box(center: NormalizedPoint, *, crop_ratio: float) -> NormalizedBox:
    half = crop_ratio / 2.0
    x1 = clamp01(center.x - half)
    y1 = clamp01(center.y - half)
    x2 = clamp01(center.x + half)
    y2 = clamp01(center.y + half)

    # Keep crop span near `crop_ratio` even when center is near a display edge
    if (x2 - x1) < crop_ratio:
        if x1 == 0.0:
            x2 = min(1.0, crop_ratio)
        elif x2 == 1.0:
            x1 = max(0.0, 1.0 - crop_ratio)
    if (y2 - y1) < crop_ratio:
        if y1 == 0.0:
            y2 = min(1.0, crop_ratio)
        elif y2 == 1.0:
            y1 = max(0.0, 1.0 - crop_ratio)

    return NormalizedBox(x1=x1, y1=y1, x2=x2, y2=y2)


class ZoomInGrounder:
    """Coarse-to-fine Grounder decorator improving small-target precision on HiDPI/4K screens.

    1. Runs `inner.locate()` on the full screenshot to obtain a coarse location (or uses `hint`
       directly when `skip_coarse_if_hint=True`).
    2. Crops a native-resolution region of size `crop_ratio` around the coarse point.
    3. Runs `inner.locate()` on the cropped high-res image and maps the refined coordinates back
       into full-screen `[0.0, 1.0]` normalized space.
    """

    def __init__(
        self,
        inner: Grounder,
        *,
        crop_ratio: float = 0.35,
        skip_coarse_if_hint: bool = False,
    ) -> None:
        if not (0.05 <= crop_ratio <= 0.9):
            raise ValueError(f"crop_ratio must be within [0.05, 0.9], got {crop_ratio}")
        self._inner = inner
        self._crop_ratio = crop_ratio
        self._skip_coarse_if_hint = skip_coarse_if_hint

    async def prefetch(self, screenshot: Screenshot) -> str | None:
        """Forward speculative visual prefetching to the wrapped grounder if supported."""
        prefetch_fn = getattr(self._inner, "prefetch", None)
        if callable(prefetch_fn):
            res = await prefetch_fn(screenshot)
            return str(res) if isinstance(res, str) else None
        return None

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        start = time.perf_counter()

        if self._skip_coarse_if_hint and hint is not None:
            coarse_point = hint
        else:
            coarse_res = await self._inner.locate(screenshot, target, hint=hint)
            coarse_point = coarse_res.point

        crop_box = _build_crop_box(coarse_point, crop_ratio=self._crop_ratio)
        cropped_img = screenshot.crop_normalized(crop_box)
        cropped_shot = Screenshot.from_pil(cropped_img)

        refined = await self._inner.locate(cropped_shot, target)
        global_x = clamp01(crop_box.x1 + refined.point.x * (crop_box.x2 - crop_box.x1))
        global_y = clamp01(crop_box.y1 + refined.point.y * (crop_box.y2 - crop_box.y1))

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GroundingResult(
            point=NormalizedPoint(x=global_x, y=global_y),
            box=crop_box,
            confidence=refined.confidence,
            source=refined.source,
            raw_text=refined.raw_text,
            latency_ms=elapsed_ms,
        )
