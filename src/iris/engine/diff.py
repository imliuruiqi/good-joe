"""Fast, zero-LLM screen change detection for post-action pre-checks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from iris.core.types import Screenshot


@dataclass(frozen=True, slots=True)
class ScreenDiff:
    """Summary of visual change between two screenshots."""

    changed: bool
    changed_ratio: float
    mean_abs_diff: float


def compare_screenshots(
    before: Screenshot,
    after: Screenshot,
    *,
    pixel_diff_threshold: int = 12,
    changed_ratio_threshold: float = 0.001,
    sample_width: int = 320,
) -> ScreenDiff:
    """Compare two screenshots using downsampled grayscale pixel differences.

    Runs in a few milliseconds without any model calls, enabling cheap pre-checks
    to detect no-op clicks or frozen UI states.
    """
    arr_before = before.to_rgb_array()
    arr_after = after.to_rgb_array()

    h, w = arr_before.shape[:2]
    target_w = min(w, sample_width)
    target_h = max(1, round(h * (target_w / float(w))))

    gray_before = cv2.cvtColor(
        cv2.resize(arr_before, (target_w, target_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    gray_after = cv2.cvtColor(
        cv2.resize(arr_after, (target_w, target_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )

    abs_diff = cv2.absdiff(gray_before, gray_after)
    changed_pixels = int(np.count_nonzero(abs_diff >= pixel_diff_threshold))
    total_pixels = int(abs_diff.size)
    changed_ratio = changed_pixels / float(max(total_pixels, 1))
    mean_abs = float(np.mean(abs_diff))

    return ScreenDiff(
        changed=changed_ratio >= changed_ratio_threshold,
        changed_ratio=changed_ratio,
        mean_abs_diff=mean_abs,
    )
