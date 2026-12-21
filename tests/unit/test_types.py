"""Unit tests for core immutable domain types and validation."""

from __future__ import annotations

import pytest
from PIL import Image
from pydantic import ValidationError

from iris.core.types import NormalizedBox, NormalizedPoint, Screenshot


def test_normalized_point_validation() -> None:
    pt = NormalizedPoint(x=0.25, y=0.75)
    assert pt.x == 0.25
    with pytest.raises(ValidationError):
        NormalizedPoint(x=-0.01, y=0.5)
    with pytest.raises(ValidationError):
        NormalizedPoint(x=0.5, y=1.01)


def test_normalized_box_center_and_validation() -> None:
    box = NormalizedBox(x1=0.2, y1=0.4, x2=0.6, y2=0.8)
    assert box.center.x == pytest.approx(0.4)
    assert box.center.y == pytest.approx(0.6)

    with pytest.raises(ValidationError):
        NormalizedBox(x1=0.7, y1=0.2, x2=0.3, y2=0.5)
    with pytest.raises(ValidationError):
        NormalizedBox(x1=0.2, y1=0.9, x2=0.5, y2=0.4)


def test_screenshot_helpers() -> None:
    img = Image.new("RGB", (200, 100), color=(10, 20, 30))
    shot = Screenshot.from_pil(img)
    assert shot.width == 200
    assert shot.height == 100
    assert shot.to_rgb_array().shape == (100, 200, 3)
    assert shot.to_png_bytes().startswith(b"\x89PNG")
    assert shot.to_jpeg_bytes().startswith(b"\xff\xd8")

    crop = shot.crop_normalized(NormalizedBox(x1=0.25, y1=0.5, x2=0.75, y2=1.0))
    assert crop.size == (100, 50)
