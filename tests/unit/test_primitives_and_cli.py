"""Unit tests for screen diff, AsyncPrimitives, sync facade, and CLI using pytest-mock."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from iris.cache import VisualPatchCache
from iris.cli.app import app as cli_app
from iris.core.errors import (
    ActionDeniedError,
    ExpectationFailedError,
    GroundingError,
    VisionError,
)
from iris.core.types import NormalizedPoint
from iris.engine import AsyncPrimitives, Iris, compare_screenshots, parse_key_chord
from iris.grounders import CachingGrounder
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


class _BoxedInt(BaseModel):
    value: int


def test_screen_diff_detects_change() -> None:
    s1 = make_screenshot((255, 255, 255))
    s2 = make_screenshot((255, 255, 255))
    s3 = make_screenshot((240, 240, 240), draw_button=True)

    same = compare_screenshots(s1, s2)
    assert same.changed is False
    assert same.changed_ratio == 0.0

    diff = compare_screenshots(s1, s3)
    assert diff.changed is True
    assert diff.changed_ratio > 0.02


def test_parse_key_chord() -> None:
    assert parse_key_chord("ctrl+shift+s") == ["ctrl", "shift", "s"]
    assert parse_key_chord(["Ctrl", "C"]) == ["Ctrl", "C"]


async def test_primitives_click_type_press_and_lazy_provider_errors(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot((200, 200, 200)), make_screenshot((100, 100, 100))])
    grounder = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    engine = AsyncPrimitives(driver, grounder=grounder)

    click_res = await engine.click("Submit button", verify_change=True)
    assert click_res.succeeded is True
    assert click_res.screen_changed is True
    assert click_res.grounding_source == "model"
    driver.click.assert_awaited_once_with(NormalizedPoint(x=0.5, y=0.5), button="left", clicks=1)

    await engine.type_text("你好", target="Search box")
    await engine.press("ctrl+a")
    driver.type_text.assert_awaited_once_with("你好", paste=False, interval_s=0.0)
    driver.press.assert_awaited_once_with(["ctrl", "a"])

    with pytest.raises(VisionError):
        await engine.see("dialog visible")

    vision_only = AsyncPrimitives(driver, vision=make_vision(see_values=[True]))
    with pytest.raises(GroundingError):
        await vision_only.click("some button")


async def test_primitives_invalidates_stale_cache_when_no_screen_change(
    tmp_path: Path,
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
) -> None:
    shot = make_screenshot(draw_button=True)
    driver = make_driver([shot])
    inner = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    cached = CachingGrounder(inner, VisualPatchCache(tmp_path))
    engine = AsyncPrimitives(driver, grounder=cached)

    # 1st click populates cache
    r1 = await engine.click("Red button")
    assert r1.grounding_source == "model"
    assert inner.locate.await_count == 1

    # 2nd click hits cache, verify_change detects unchanged screen -> invalidates cache
    r2 = await engine.click("Red button", verify_change=True)
    assert r2.grounding_source == "cache"
    assert r2.screen_changed is False
    assert inner.locate.await_count == 1

    # 3rd click must re-query inner grounder after invalidation
    r3 = await engine.click("Red button")
    assert r3.grounding_source == "model"
    assert inner.locate.await_count == 2


async def test_primitives_see_extract_expect_wait_for_and_confirmation_hook(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
    deny_hook: MagicMock,
) -> None:
    driver = make_driver()
    vision = make_vision(see_values=[False, True])
    vision.extract.return_value = _BoxedInt(value=99)
    engine = AsyncPrimitives(
        driver,
        grounder=make_grounder(NormalizedPoint(x=0.3, y=0.4)),
        vision=vision,
        confirmation_hook=deny_hook,
    )

    with pytest.raises(ActionDeniedError):
        await engine.click("Delete all")
    deny_hook.confirm.assert_awaited_once()

    await engine.wait_for("Ready banner", timeout_s=2.0, poll_interval_s=0.01)
    assert vision.see.await_count == 2

    extracted = await engine.extract("Get number", schema=_BoxedInt)
    assert extracted.value == 99

    failing_engine = AsyncPrimitives(driver, vision=make_vision(see_values=[False]))
    with pytest.raises(ExpectationFailedError):
        await failing_engine.expect("Missing banner")


def test_sync_iris_facade_works_outside_event_loop(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    client = Iris(
        driver=make_driver(),
        grounder=make_grounder(NormalizedPoint(x=0.25, y=0.75)),
        vision=make_vision(see_values=[True]),
    )
    res = client.click("Menu")
    assert res.point == NormalizedPoint(x=0.25, y=0.75)
    assert client.see("Menu opened") is True


def test_cli_help_renders_all_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("doctor", "screenshot", "ground", "click", "type", "press", "see", "expect", "act"):
        assert cmd in result.stdout


def test_cli_vision_command_errors_cleanly_without_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("IRIS_VISION_MODEL", raising=False)
    runner = CliRunner()
    result = runner.invoke(cli_app, ["see", "Login button visible"])
    assert result.exit_code == 2
    assert "IRIS_VISION_MODEL" in result.output
