"""Unit tests for pure coordinate and scaling geometry utilities."""

from __future__ import annotations

import pytest
from PIL import Image

from iris.core.geometry import (
    clamp01,
    compute_thumbnail_size,
    display_pixel_to_normalized,
    normalized_to_display_pixel,
    normalized_to_pixel,
    pixel_to_normalized,
    pixel_to_win32_absolute,
)
from iris.core.types import DisplayInfo, NormalizedPoint, PixelPoint, PixelSize


def test_clamp01() -> None:
    assert clamp01(-0.5) == 0.0
    assert clamp01(0.0) == 0.0
    assert clamp01(0.42) == 0.42
    assert clamp01(1.0) == 1.0
    assert clamp01(1.7) == 1.0


def test_pixel_normalized_roundtrip() -> None:
    size = PixelSize(width=1920, height=1080)
    pt = NormalizedPoint(x=0.5, y=0.25)
    px = normalized_to_pixel(pt, size)
    assert px == PixelPoint(x=960, y=270)

    back = pixel_to_normalized(px, size)
    assert back.x == pytest.approx(960 / 1920)
    assert back.y == pytest.approx(270 / 1080)


def test_normalized_extremes_stay_in_bounds() -> None:
    size = PixelSize(width=2560, height=1440)
    assert normalized_to_pixel(NormalizedPoint(x=0.0, y=0.0), size) == PixelPoint(x=0, y=0)
    assert normalized_to_pixel(NormalizedPoint(x=1.0, y=1.0), size) == PixelPoint(x=2559, y=1439)


def test_display_pixel_mapping_with_offset() -> None:
    display = DisplayInfo(name="secondary", width=1920, height=1080, left=-1920, top=100)
    mapped = normalized_to_display_pixel(NormalizedPoint(x=0.5, y=0.5), display)
    assert mapped == PixelPoint(x=-960, y=640)

    restored = display_pixel_to_normalized(mapped, display)
    assert restored.x == pytest.approx(0.5, abs=1e-3)
    assert restored.y == pytest.approx(0.5, abs=1e-3)


@pytest.mark.parametrize(
    ("orig", "max_dim"),
    [
        ((2560, 1440), 1024),
        ((1920, 1080), 1024),
        ((1080, 1920), 1024),
        ((800, 600), 1024),
        ((3840, 2160), 1024),
    ],
)
def test_compute_thumbnail_size_matches_pil(orig: tuple[int, int], max_dim: int) -> None:
    img = Image.new("RGB", orig)
    img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    computed = compute_thumbnail_size(PixelSize(width=orig[0], height=orig[1]), max_dim)
    assert (computed.width, computed.height) == img.size


def test_pixel_to_win32_absolute_corners_and_center() -> None:
    assert pixel_to_win32_absolute(
        PixelPoint(x=0, y=0),
        virtual_left=0,
        virtual_top=0,
        virtual_width=1920,
        virtual_height=1080,
    ) == (0, 0)
    assert pixel_to_win32_absolute(
        PixelPoint(x=1919, y=1079),
        virtual_left=0,
        virtual_top=0,
        virtual_width=1920,
        virtual_height=1080,
    ) == (65535, 65535)
    # Multi-monitor negative left offset
    ax, ay = pixel_to_win32_absolute(
        PixelPoint(x=-1920, y=0),
        virtual_left=-1920,
        virtual_top=0,
        virtual_width=3840,
        virtual_height=1080,
    )
    assert (ax, ay) == (0, 0)
