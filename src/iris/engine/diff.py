"""Fast, zero-LLM screen change detection for post-action pre-checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from iris.core.geometry import normalized_to_pixel
from iris.core.types import NormalizedPoint, Screenshot


@dataclass(frozen=True, slots=True)
class ScreenDiff:
    """Summary of visual change between two screenshots."""

    changed: bool
    changed_ratio: float
    mean_abs_diff: float
    roi_changed_ratio: float | None = None


def _compute_gray_diff_ratio(
    rgb_a: NDArray[np.uint8],
    rgb_b: NDArray[np.uint8],
    pixel_diff_threshold: int,
) -> tuple[float, float]:
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)
    abs_diff = cv2.absdiff(gray_a, gray_b)
    changed_pixels = int(np.count_nonzero(abs_diff >= pixel_diff_threshold))
    total_pixels = int(abs_diff.size)
    return changed_pixels / float(max(total_pixels, 1)), float(np.mean(abs_diff))


def compare_screenshots(
    before: Screenshot,
    after: Screenshot,
    *,
    pixel_diff_threshold: int = 12,
    changed_ratio_threshold: float = 0.001,
    sample_width: int = 640,
    focus_point: NormalizedPoint | None = None,
    roi_radius_px: int = 360,
    roi_changed_ratio_threshold: float = 0.002,
) -> ScreenDiff:
    """Compare two screenshots using downsampled full-frame diff + optional native-res local ROI.

    Uses OpenCV `INTER_AREA` directly on RGB NumPy arrays (~8x faster than PIL on 4K frames).
    Passing `focus_point` also inspects a native-resolution local window around the interacted
    element in ~2ms, eliminating false-negative `screen_changed=False` readings on 4K displays.
    """
    arr_before = before.to_rgb_array()
    arr_after = after.to_rgb_array()
    h, w = arr_before.shape[:2]

    target_w = min(w, sample_width)
    target_h = max(1, round(h * (target_w / float(w))))

    small_before = cast(
        NDArray[np.uint8],
        cv2.resize(arr_before, (target_w, target_h), interpolation=cv2.INTER_AREA),
    )
    small_after = cast(
        NDArray[np.uint8],
        cv2.resize(arr_after, (target_w, target_h), interpolation=cv2.INTER_AREA),
    )
    changed_ratio, mean_abs = _compute_gray_diff_ratio(
        small_before, small_after, pixel_diff_threshold
    )

    roi_changed_ratio: float | None = None
    if focus_point is not None and arr_after.shape[:2] == (h, w):
        px = normalized_to_pixel(focus_point, before.size)
        left = max(0, px.x - roi_radius_px)
        top = max(0, px.y - roi_radius_px)
        right = min(w, px.x + roi_radius_px)
        bottom = min(h, px.y + roi_radius_px)
        if right > left and bottom > top:
            roi_changed_ratio, _ = _compute_gray_diff_ratio(
                arr_before[top:bottom, left:right],
                arr_after[top:bottom, left:right],
                pixel_diff_threshold,
            )

    changed = changed_ratio >= changed_ratio_threshold or (
        roi_changed_ratio is not None and roi_changed_ratio >= roi_changed_ratio_threshold
    )
    return ScreenDiff(
        changed=changed,
        changed_ratio=changed_ratio,
        mean_abs_diff=mean_abs,
        roi_changed_ratio=roi_changed_ratio,
    )
