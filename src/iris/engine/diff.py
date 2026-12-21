"""Fast, zero-LLM screen change detection for post-action pre-checks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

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
    img_a: Image.Image,
    img_b: Image.Image,
    pixel_diff_threshold: int,
) -> tuple[float, float]:
    gray_a = cv2.cvtColor(np.asarray(img_a.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(np.asarray(img_b.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2GRAY)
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

    On 4K displays, small UI updates (e.g. a single digit in Calculator or a checkbox toggle)
    change fewer than 0.1% of full-screen pixels and get washed out by aggressive downsampling.
    Passing `focus_point` inspects a native-resolution local window around the interacted element
    in ~2ms, eliminating false-negative `screen_changed=False` readings.
    """
    w, h = before.width, before.height
    target_w = min(w, sample_width)
    target_h = max(1, round(h * (target_w / float(w))))

    small_before = before.image.resize((target_w, target_h), Image.Resampling.BILINEAR)
    small_after = after.image.resize((target_w, target_h), Image.Resampling.BILINEAR)
    changed_ratio, mean_abs = _compute_gray_diff_ratio(
        small_before, small_after, pixel_diff_threshold
    )

    roi_changed_ratio: float | None = None
    if focus_point is not None and after.width == w and after.height == h:
        px = normalized_to_pixel(focus_point, before.size)
        left = max(0, px.x - roi_radius_px)
        top = max(0, px.y - roi_radius_px)
        right = min(w, px.x + roi_radius_px)
        bottom = min(h, px.y + roi_radius_px)
        if right > left and bottom > top:
            roi_before = before.image.crop((left, top, right, bottom))
            roi_after = after.image.crop((left, top, right, bottom))
            roi_changed_ratio, _ = _compute_gray_diff_ratio(
                roi_before, roi_after, pixel_diff_threshold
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
