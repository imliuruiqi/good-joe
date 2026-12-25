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
    max_tile_changed_ratio: float | None = None


def _compute_gray_diff_mask(
    rgb_a: NDArray[np.uint8],
    rgb_b: NDArray[np.uint8],
    pixel_diff_threshold: int,
) -> tuple[NDArray[np.bool_], float, float]:
    gray_a = cv2.cvtColor(rgb_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(rgb_b, cv2.COLOR_RGB2GRAY)
    abs_diff = cv2.absdiff(gray_a, gray_b)
    mask: NDArray[np.bool_] = abs_diff >= pixel_diff_threshold
    changed_pixels = int(np.count_nonzero(mask))
    total_pixels = int(abs_diff.size)
    return mask, changed_pixels / float(max(total_pixels, 1)), float(np.mean(abs_diff))


def _compute_max_tile_changed_ratio(
    mask: NDArray[np.bool_],
    cols: int,
    rows: int,
) -> float:
    h, w = mask.shape[:2]
    eff_rows = min(max(1, rows), h)
    eff_cols = min(max(1, cols), w)
    crop_h = (h // eff_rows) * eff_rows
    crop_w = (w // eff_cols) * eff_cols
    if crop_h <= 0 or crop_w <= 0:
        return float(np.mean(mask))
    tiles = mask[:crop_h, :crop_w].reshape(
        eff_rows, crop_h // eff_rows, eff_cols, crop_w // eff_cols
    )
    tile_ratios = tiles.mean(axis=(1, 3))
    return float(tile_ratios.max())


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
    tile_grid: tuple[int, int] = (10, 6),
    tile_changed_ratio_threshold: float = 0.005,
) -> ScreenDiff:
    """Compare two screenshots using downsampled full-frame, grid-tile, and optional local ROI diff.

    Uses OpenCV `INTER_AREA` directly on RGB NumPy arrays (~8x faster than PIL on 4K frames).
    In addition to global ratio and optional `focus_point` native-resolution ROI, a fast
    `tile_grid` (default 10x6) max-tile check catches localized UI updates far away from the
    clicked button (e.g. a calculator display, status bar, or form validation message on 4K).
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
    small_mask, changed_ratio, mean_abs = _compute_gray_diff_mask(
        small_before, small_after, pixel_diff_threshold
    )
    max_tile_changed_ratio = _compute_max_tile_changed_ratio(
        small_mask, tile_grid[0], tile_grid[1]
    )

    roi_changed_ratio: float | None = None
    if focus_point is not None and arr_after.shape[:2] == (h, w):
        px = normalized_to_pixel(focus_point, before.size)
        left = max(0, px.x - roi_radius_px)
        top = max(0, px.y - roi_radius_px)
        right = min(w, px.x + roi_radius_px)
        bottom = min(h, px.y + roi_radius_px)
        if right > left and bottom > top:
            _, roi_changed_ratio, _ = _compute_gray_diff_mask(
                arr_before[top:bottom, left:right],
                arr_after[top:bottom, left:right],
                pixel_diff_threshold,
            )

    changed = (
        changed_ratio >= changed_ratio_threshold
        or max_tile_changed_ratio >= tile_changed_ratio_threshold
        or (roi_changed_ratio is not None and roi_changed_ratio >= roi_changed_ratio_threshold)
    )
    return ScreenDiff(
        changed=changed,
        changed_ratio=changed_ratio,
        mean_abs_diff=mean_abs,
        roi_changed_ratio=roi_changed_ratio,
        max_tile_changed_ratio=max_tile_changed_ratio,
    )
