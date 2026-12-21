"""Unit tests for Step 2 features: dry_run, reflection, human interrupts, and grounder factory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pytest_mock import MockerFixture
from typer.testing import CliRunner

from iris.cli.app import app
from iris.core.config import DriverConfig, IrisConfig
from iris.core.errors import HumanInterruptError
from iris.core.types import NormalizedPoint, PixelPoint, PlannedAction, StepRecord
from iris.engine.agent import AsyncAgent
from iris.engine.primitives import AsyncPrimitives
from iris.grounders import MolmoPointHttpGrounder, OpenAIVisionGrounder, create_grounder
from iris.trace import LocalArtifactTracer, load_trace_events
from iris.vision.pydantic_ai import _format_history
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


@pytest.mark.asyncio
async def test_primitives_dry_run_skips_driver_injection(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    tmp_path: Path,
) -> None:
    driver = make_driver([make_screenshot()])
    grounder = make_grounder(NormalizedPoint(x=0.3, y=0.4))
    tracer = LocalArtifactTracer(tmp_path / "traces")
    engine = AsyncPrimitives(
        driver=driver,
        grounder=grounder,
        tracer=tracer,
        config=IrisConfig(dry_run=True),
    )

    click_res = await engine.click("Submit button")
    assert click_res.succeeded is True
    assert click_res.details["dry_run"] is True
    assert click_res.point == NormalizedPoint(x=0.3, y=0.4)
    driver.click.assert_not_awaited()

    type_res = await engine.type_text("secret", target="Password box")
    assert type_res.details["dry_run"] is True
    driver.type_text.assert_not_awaited()

    press_res = await engine.press("ctrl+s")
    assert press_res.details["dry_run"] is True
    driver.press.assert_not_awaited()

    scroll_res = await engine.scroll(-2)
    assert scroll_res.details["dry_run"] is True
    driver.scroll.assert_not_awaited()

    drag_res = await engine.drag(NormalizedPoint(x=0.1, y=0.1), NormalizedPoint(x=0.9, y=0.9))
    assert drag_res.details["dry_run"] is True
    driver.drag.assert_not_awaited()


@pytest.mark.asyncio
async def test_agent_act_dry_run_and_reflection_recorded_in_trace(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
    tmp_path: Path,
) -> None:
    driver = make_driver([make_screenshot()])
    grounder = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    vision = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Try clicking the Submit button",
                reflection="Previous button was disabled; switching to active submit button.",
                target_description="Submit button",
                expected_outcome="Form submits",
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="Dry run complete"),
        ]
    )
    tracer = LocalArtifactTracer(tmp_path / "traces")
    agent = AsyncAgent(driver=driver, grounder=grounder, vision=vision, tracer=tracer)

    res = await agent.act("Submit form", dry_run=True, max_steps=5)
    assert res.succeeded is True
    assert len(res.steps) == 1
    assert res.steps[0].result.details["dry_run"] is True
    assert res.steps[0].verified is True
    driver.click.assert_not_awaited()

    events = load_trace_events(tracer.run_dir)
    assert events[0].reflection == (
        "Previous button was disabled; switching to active submit button."
    )
    assert events[0].metadata["dry_run"] is True

    # Verify _format_history surfaces reflection for subsequent planner calls
    history_text = _format_history([StepRecord.model_validate(res.steps[0].model_dump())])
    assert "reflection=" in history_text


@pytest.mark.asyncio
async def test_agent_aborts_on_escape_key_press(
    make_driver: DriverFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot()])
    driver.is_escape_pressed = lambda: True
    vision = make_vision(
        plans=[PlannedAction(action="wait", reasoning="waiting", wait_seconds=0.1)]
    )
    agent = AsyncAgent(driver=driver, vision=vision)

    with pytest.raises(HumanInterruptError, match="Escape"):
        await agent.act("Do something", max_steps=3)


@pytest.mark.asyncio
async def test_agent_aborts_on_human_mouse_takeover(
    make_driver: DriverFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot((200, 200, 200)), make_screenshot((10, 10, 10))])
    # After step 1 cursor is at (100, 100); before step 2 human moved cursor to (300, 100)
    driver.cursor_position.side_effect = [PixelPoint(x=100, y=100), PixelPoint(x=300, y=100)]
    vision = make_vision(
        plans=[
            PlannedAction(action="wait", reasoning="step 1", wait_seconds=0.0),
            PlannedAction(action="finish", reasoning="step 2", final_answer="ok"),
        ]
    )
    agent = AsyncAgent(
        driver=driver,
        vision=vision,
        config=IrisConfig(
            driver=DriverConfig(detect_human_takeover=True, takeover_threshold_px=80)
        ),
    )

    with pytest.raises(HumanInterruptError, match="human mouse takeover"):
        await agent.act("Run multi-step task", max_steps=5)


@pytest.mark.asyncio
async def test_agent_skips_mouse_takeover_for_touch_drivers(
    make_driver: DriverFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot()])
    driver.supports_cursor_takeover = False
    driver.cursor_position.side_effect = [PixelPoint(x=0, y=0), PixelPoint(x=999, y=999)]
    vision = make_vision(
        plans=[
            PlannedAction(action="wait", reasoning="step 1", wait_seconds=0.0),
            PlannedAction(action="finish", reasoning="done", final_answer="ok"),
        ]
    )
    agent = AsyncAgent(driver=driver, vision=vision)
    result = await agent.act("Tap Android app", max_steps=3)
    assert result.succeeded is True


def test_create_grounder_factory_supports_molmo_and_openai() -> None:
    molmo = create_grounder(IrisConfig(grounder_kind="molmo", molmo_url="http://localhost:8000"))
    assert isinstance(molmo, MolmoPointHttpGrounder)

    openai = create_grounder(
        IrisConfig(
            grounder_kind="openai",
            openai_grounder_url="http://localhost:8080/v1",
            openai_grounder_model="Hcompany/Holo1.5-3B",
            openai_grounder_preset="holo15",
        )
    )
    assert isinstance(openai, OpenAIVisionGrounder)


def test_cli_doctor_supports_openai_grounder_and_android_driver(
    mocker: MockerFixture,
    make_driver: DriverFactory,
) -> None:
    fake_driver = make_driver([make_screenshot(size=(1080, 2400))])
    mocker.patch("iris.cli.app.create_driver", return_value=fake_driver)
    mocker.patch("iris.cli.app.list_adb_devices", return_value=[])
    fake_grounder = mocker.MagicMock()
    fake_grounder.health_check = mocker.AsyncMock(return_value=True)
    mocker.patch("iris.cli.app.create_grounder", return_value=fake_grounder)

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "doctor",
            "--driver",
            "android",
            "--grounder-kind",
            "openai",
            "--grounder-url",
            "http://localhost:8080/v1",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["driver"] == "android"
    assert payload["grounder_kind"] == "openai"
    assert payload["grounder_reachable"] is True
    assert payload["adb_devices"] == []
