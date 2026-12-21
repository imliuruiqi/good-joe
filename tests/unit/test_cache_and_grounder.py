"""Unit tests for VisualPatchCache and CachingGrounder using pytest-mock."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from iris.cache import NoOpActionCache, VisualPatchCache
from iris.core.config import CacheConfig
from iris.core.protocols import ActionCache, Grounder
from iris.core.types import NormalizedPoint, Screenshot
from iris.grounders import CachingGrounder
from tests.unit.conftest import GrounderFactory


def _make_ui_screenshot(*, button_xy: tuple[int, int] = (200, 150)) -> Screenshot:
    img = Image.new("RGB", (640, 480), color=(245, 246, 250))
    draw = ImageDraw.Draw(img)
    bx, by = button_xy
    draw.rounded_rectangle([bx - 40, by - 18, bx + 40, by + 18], radius=6, fill=(220, 53, 69))
    draw.rectangle([bx - 24, by - 6, bx - 12, by + 6], fill=(255, 255, 255))
    draw.rectangle([bx - 4, by - 4, bx + 26, by + 4], fill=(255, 220, 120))
    return Screenshot.from_pil(img)


async def test_visual_patch_cache_hits_same_and_slightly_shifted_target(tmp_path: Path) -> None:
    cache = VisualPatchCache(
        tmp_path,
        config=CacheConfig(
            enabled=True,
            patch_radius_px=24,
            search_margin_ratio=0.20,
            similarity_threshold=0.90,
        ),
    )
    assert isinstance(cache, ActionCache)

    shot1 = _make_ui_screenshot(button_xy=(200, 150))
    orig_pt = NormalizedPoint(x=200 / 640, y=150 / 480)
    await cache.store(shot1, "submit button", orig_pt)

    hit1 = await cache.lookup(shot1, "submit button")
    assert hit1 is not None
    assert hit1.source == "cache"
    assert hit1.confidence is not None and hit1.confidence >= 0.99
    assert hit1.point.x == pytest.approx(orig_pt.x, abs=0.01)
    assert hit1.point.y == pytest.approx(orig_pt.y, abs=0.01)

    shot2 = _make_ui_screenshot(button_xy=(218, 162))
    hit2 = await cache.lookup(shot2, "submit button")
    assert hit2 is not None
    assert hit2.source == "cache"
    assert hit2.point.x == pytest.approx(218 / 640, abs=0.01)
    assert hit2.point.y == pytest.approx(162 / 480, abs=0.01)

    blank = Screenshot.from_pil(Image.new("RGB", (640, 480), color=(245, 246, 250)))
    assert await cache.lookup(blank, "submit button") is None


async def test_visual_patch_cache_persists_across_instances(tmp_path: Path) -> None:
    shot = _make_ui_screenshot(button_xy=(300, 220))
    pt = NormalizedPoint(x=300 / 640, y=220 / 480)

    cache1 = VisualPatchCache(tmp_path)
    await cache1.store(shot, "login btn", pt)

    cache2 = VisualPatchCache(tmp_path)
    hit = await cache2.lookup(shot, "login btn")
    assert hit is not None
    assert hit.source == "cache"
    assert hit.point.x == pytest.approx(pt.x, abs=0.01)


async def test_caching_grounder_avoids_second_model_call(
    tmp_path: Path,
    make_grounder: GrounderFactory,
) -> None:
    shot = _make_ui_screenshot(button_xy=(260, 180))
    inner = make_grounder(NormalizedPoint(x=260 / 640, y=180 / 480))
    grounder = CachingGrounder(inner, VisualPatchCache(tmp_path))
    assert isinstance(grounder, Grounder)

    res1 = await grounder.locate(shot, "Red submit button")
    assert res1.source == "model"
    assert inner.locate.await_count == 1

    res2 = await grounder.locate(shot, "Red submit button")
    assert res2.source == "cache"
    assert inner.locate.await_count == 1

    await grounder.invalidate("Red submit button")
    res3 = await grounder.locate(shot, "Red submit button")
    assert res3.source == "model"
    assert inner.locate.await_count == 2


async def test_noop_cache_always_misses() -> None:
    cache = NoOpActionCache()
    shot = _make_ui_screenshot()
    await cache.store(shot, "x", NormalizedPoint(x=0.5, y=0.5))
    assert await cache.lookup(shot, "x") is None
