"""Grounding drift guard and zoom-in retry strategy for dual-model coordinate resolution."""

from __future__ import annotations

import math

from iris.core.errors import GroundingError
from iris.core.geometry import clamp01, normalized_to_pixel
from iris.core.protocols import Grounder
from iris.core.types import GroundingResult, NormalizedBox, NormalizedPoint, Screenshot


def compute_point_delta_px(
    a: NormalizedPoint,
    b: NormalizedPoint,
    screenshot: Screenshot,
) -> float:
    """Compute Euclidean pixel distance between two normalized points on `screenshot`."""
    pa = normalized_to_pixel(a, screenshot.size)
    pb = normalized_to_pixel(b, screenshot.size)
    return round(math.hypot(pa.x - pb.x, pa.y - pb.y), 1)


def _is_inside_padded_box(point: NormalizedPoint, box: NormalizedBox) -> bool:
    box_w = box.x2 - box.x1
    box_h = box.y2 - box.y1
    pad_x = max(0.01, 0.35 * box_w)
    pad_y = max(0.01, 0.35 * box_h)
    return (box.x1 - pad_x) <= point.x <= (box.x2 + pad_x) and (
        box.y1 - pad_y
    ) <= point.y <= (box.y2 + pad_y)


async def _retry_with_zoom_crop(
    grounder: Grounder,
    screenshot: Screenshot,
    target: str,
    *,
    hint: NormalizedPoint,
    hint_box: NormalizedBox,
    original_point: NormalizedPoint,
) -> tuple[NormalizedPoint, str] | None:
    """Re-run grounder on a zoomed crop around `hint_box` when full-frame grounding drifts."""
    if screenshot.width < 640:
        return None
    box_w = hint_box.x2 - hint_box.x1
    box_h = hint_box.y2 - hint_box.y1
    crop_w = min(0.5, max(0.18, 3.0 * box_w))
    crop_h = min(0.5, max(0.18, 3.0 * box_h))
    cx1 = clamp01(hint.x - crop_w / 2.0)
    cy1 = clamp01(hint.y - crop_h / 2.0)
    cx2 = clamp01(cx1 + crop_w)
    cy2 = clamp01(cy1 + crop_h)
    cx1 = clamp01(cx2 - crop_w)
    cy1 = clamp01(cy2 - crop_h)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop_box = NormalizedBox(x1=cx1, y1=cy1, x2=cx2, y2=cy2)
    cropped_shot = Screenshot.from_pil(screenshot.crop_normalized(crop_box))
    local_hint = NormalizedPoint(
        x=clamp01((hint.x - cx1) / (cx2 - cx1)),
        y=clamp01((hint.y - cy1) / (cy2 - cy1)),
    )
    try:
        zoom_res = await grounder.locate(cropped_shot, target, hint=local_hint)
    except GroundingError:
        return None

    gx = clamp01(cx1 + zoom_res.point.x * (cx2 - cx1))
    gy = clamp01(cy1 + zoom_res.point.y * (cy2 - cy1))
    zoomed = NormalizedPoint(x=gx, y=gy)
    if not _is_inside_padded_box(zoomed, hint_box):
        return None
    raw = (
        f"[zoom_drift_retry: ({original_point.x:.3f}, {original_point.y:.3f}) "
        f"-> ({gx:.3f}, {gy:.3f})]"
    )
    return zoomed, raw


async def locate_with_drift_guard(
    grounder: Grounder,
    screenshot: Screenshot,
    target: str,
    *,
    hint: NormalizedPoint | None = None,
    hint_box: NormalizedBox | None = None,
    max_drift: float = 0.0,
) -> GroundingResult:
    """Locate `target` via `grounder` and guard against extreme drift from Planner `hint`."""
    located = await grounder.locate(screenshot, target, hint=hint)
    if hint is None or max_drift <= 0.0:
        return located

    inside_padded_box = False
    effective_max_drift = max_drift
    if hint_box is not None:
        inside_padded_box = _is_inside_padded_box(located.point, hint_box)
        if not inside_padded_box:
            box_diag = math.hypot(hint_box.x2 - hint_box.x1, hint_box.y2 - hint_box.y1)
            effective_max_drift = min(max_drift, max(0.05, 1.25 * box_diag))

    norm_drift = math.hypot(located.point.x - hint.x, located.point.y - hint.y)
    if inside_padded_box or norm_drift <= effective_max_drift:
        return located

    if hint_box is not None:
        zoomed = await _retry_with_zoom_crop(
            grounder,
            screenshot,
            target,
            hint=hint,
            hint_box=hint_box,
            original_point=located.point,
        )
        if zoomed is not None:
            zoomed_point, zoomed_raw = zoomed
            return GroundingResult(
                point=zoomed_point,
                box=located.box,
                confidence=located.confidence,
                source="model",
                raw_text=zoomed_raw,
                latency_ms=located.latency_ms,
            )

    return GroundingResult(
        point=hint,
        box=located.box,
        confidence=located.confidence,
        source="direct",
        raw_text=(
            f"[drift_guard fallback: grounder=({located.point.x:.3f}, "
            f"{located.point.y:.3f}) drifted {norm_drift:.3f} > "
            f"{effective_max_drift:.3f}]"
        ),
        latency_ms=located.latency_ms,
    )
