"""Shared pytest-mock typed fixtures for Joe unit tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from unittest.mock import MagicMock

import pytest
from PIL import Image, ImageDraw
from pytest_mock import MockerFixture

from joe.core.protocols import ConfirmationHook, Driver, Grounder, VisionProvider
from joe.core.types import (
    GroundingResult,
    NormalizedPoint,
    PixelPoint,
    PlannedAction,
    Screenshot,
)

DriverFactory = Callable[..., MagicMock]
GrounderFactory = Callable[..., MagicMock]
VisionFactory = Callable[..., MagicMock]


@pytest.fixture(autouse=True)
def _plain_cli_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable ANSI escape codes & narrow wrapping for deterministic Typer/Rich CLI tests."""
    import typer.rich_utils

    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("CLICOLOR_FORCE", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "dumb")
    monkeypatch.setenv("COLUMNS", "200")


def make_screenshot(
    color: tuple[int, int, int] = (240, 240, 240),
    *,
    size: tuple[int, int] = (400, 300),
    draw_button: bool = False,
) -> Screenshot:
    """Create a synthetic RGB Screenshot with optional high-contrast red target button."""
    img = Image.new("RGB", size, color=color)
    if draw_button:
        draw = ImageDraw.Draw(img)
        cx, cy = size[0] // 2, size[1] // 2
        draw.rectangle([cx - 40, cy - 30, cx + 40, cy + 30], fill=(220, 40, 40))
        draw.rectangle([cx - 20, cy - 12, cx + 20, cy + 12], fill=(255, 255, 255))
    return Screenshot.from_pil(img)


def _repeating_sequence[T](items: Sequence[T]) -> Callable[..., T]:
    idx = 0

    def _next(*_args: object, **_kwargs: object) -> T:
        nonlocal idx
        val = items[min(idx, len(items) - 1)]
        idx += 1
        return val

    return _next


@pytest.fixture
def make_driver(mocker: MockerFixture) -> DriverFactory:
    """Factory creating a `Driver`-spec mock with repeating screenshot sequence."""

    def _build(
        screenshots: Sequence[Screenshot] | None = None,
    ) -> MagicMock:
        shots = list(screenshots) if screenshots else [make_screenshot()]
        driver: MagicMock = mocker.MagicMock(spec=Driver)
        driver.display_info.return_value = shots[0].display
        driver.screenshot = mocker.AsyncMock(side_effect=_repeating_sequence(shots))
        driver.cursor_position = mocker.AsyncMock(return_value=PixelPoint(x=100, y=100))
        driver.move = mocker.AsyncMock(return_value=None)
        driver.click = mocker.AsyncMock(return_value=None)
        driver.drag = mocker.AsyncMock(return_value=None)
        driver.scroll = mocker.AsyncMock(return_value=None)
        driver.type_text = mocker.AsyncMock(return_value=None)
        driver.press = mocker.AsyncMock(return_value=None)
        driver.wait = mocker.AsyncMock(return_value=None)
        return driver

    return _build


@pytest.fixture
def make_grounder(mocker: MockerFixture) -> GrounderFactory:
    """Factory creating a `Grounder`-spec mock."""

    def _build(
        point: NormalizedPoint | None = None,
        *,
        side_effect: object = None,
    ) -> MagicMock:
        grounder: MagicMock = mocker.MagicMock(spec=Grounder)
        if side_effect is not None:
            grounder.locate = mocker.AsyncMock(side_effect=side_effect)
        else:
            resolved = point or NormalizedPoint(x=0.5, y=0.5)
            grounder.locate = mocker.AsyncMock(
                return_value=GroundingResult(point=resolved, source="model", latency_ms=5.0)
            )
        return grounder

    return _build


@pytest.fixture
def make_vision(mocker: MockerFixture) -> VisionFactory:
    """Factory creating a `VisionProvider`-spec mock."""

    def _build(
        *,
        see_values: Sequence[bool] | None = None,
        plans: Sequence[PlannedAction] | None = None,
        verify_result: tuple[bool, str] = (True, "verified ok"),
    ) -> MagicMock:
        vision: MagicMock = mocker.MagicMock(spec=VisionProvider)
        if see_values:
            seq = [(val, f"verdict={val}") for val in see_values]
            vision.see = mocker.AsyncMock(side_effect=_repeating_sequence(seq))
        else:
            vision.see = mocker.AsyncMock(return_value=(True, "ok"))

        vision.extract = mocker.AsyncMock()
        if plans:
            vision.plan_step = mocker.AsyncMock(side_effect=_repeating_sequence(list(plans)))
        else:
            vision.plan_step = mocker.AsyncMock(
                return_value=PlannedAction(action="finish", reasoning="done", final_answer="ok")
            )
        vision.verify_step = mocker.AsyncMock(return_value=verify_result)
        return vision

    return _build


@pytest.fixture
def deny_hook(mocker: MockerFixture) -> MagicMock:
    """ConfirmationHook mock that denies every action."""
    hook: MagicMock = mocker.MagicMock(spec=ConfirmationHook)
    hook.confirm = mocker.AsyncMock(return_value=False)
    return hook
