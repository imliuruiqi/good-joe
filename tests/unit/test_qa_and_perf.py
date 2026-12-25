"""Unit tests for 4K ROI pixel diff, thinking_budget, QA assertions, and game/app lifecycle."""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp.types import CallToolResult, TextContent
from PIL import Image, ImageDraw
from pytest_mock import MockerFixture

from iris.core.config import DriverConfig
from iris.core.errors import ExpectationFailedError
from iris.core.types import (
    ActionResult,
    NormalizedPoint,
    PlannedAction,
    Screenshot,
    TaskResult,
)
from iris.drivers import AndroidDriver
from iris.engine.agent import AsyncAgent
from iris.engine.diff import compare_screenshots
from iris.engine.primitives import AsyncPrimitives
from iris.mcp_server import create_mcp_server
from iris.vision.pydantic_ai import _resolve_model_settings
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


def _tool_json(res: Any) -> dict[str, Any]:
    assert isinstance(res, CallToolResult)
    if res.structured_content is not None:
        return dict(res.structured_content)
    assert res.content and isinstance(res.content[0], TextContent)
    parsed = json.loads(res.content[0].text)
    assert isinstance(parsed, dict)
    return parsed


def test_4k_roi_diff_detects_small_localized_digit_change() -> None:
    # Simulate a 3840x2160 4K screen where only a small 45x45 digit changes near (0.12, 0.40)
    img_a = Image.new("RGB", (3840, 2160), color=(245, 245, 245))
    img_b = img_a.copy()
    draw = ImageDraw.Draw(img_b)
    cx, cy = round(0.12 * 3840), round(0.40 * 2160)
    draw.rectangle([cx - 22, cy - 22, cx + 22, cy + 22], fill=(20, 20, 20))

    shot_a = Screenshot.from_pil(img_a)
    shot_b = Screenshot.from_pil(img_b)

    # Global ratio alone is 0.024% < 0.1%, yet grid-tile diff catches it without focus_point
    diff_global = compare_screenshots(shot_a, shot_b)
    assert diff_global.changed_ratio < 0.001
    assert diff_global.max_tile_changed_ratio is not None
    assert diff_global.max_tile_changed_ratio >= 0.005
    assert diff_global.changed is True
    assert diff_global.roi_changed_ratio is None

    # With focus_point near the interacted element, native-res local ROI detects it cleanly!
    diff_roi = compare_screenshots(shot_a, shot_b, focus_point=NormalizedPoint(x=0.12, y=0.44))
    assert diff_roi.changed is True
    assert diff_roi.roi_changed_ratio is not None
    assert diff_roi.roi_changed_ratio >= 0.002


def test_resolve_model_settings_thinking_budget() -> None:
    assert _resolve_model_settings("google:gemini-3.8-flash", None, None) is None

    google_cfg = _resolve_model_settings("google:gemini-3.8-flash", None, 0)
    assert google_cfg is not None
    assert google_cfg.get("google_thinking_config") == {"thinking_budget": 0}

    other_cfg = _resolve_model_settings("openai:gpt-4o-mini", None, 0)
    assert other_cfg is not None
    assert other_cfg.get("thinking") is False


def test_fluent_result_assertions() -> None:
    ok_act = ActionResult(kind="click", succeeded=True, target="Submit", screen_changed=True)
    assert ok_act.expect_succeeded().expect_changed() is ok_act

    no_change = ActionResult(kind="click", succeeded=True, target="Submit", screen_changed=False)
    with pytest.raises(ExpectationFailedError, match="Expected screen change"):
        no_change.expect_changed()

    failed_act = ActionResult(kind="click", succeeded=False, target="Submit", error="missed")
    with pytest.raises(ExpectationFailedError, match="missed"):
        failed_act.expect_succeeded()

    ok_task = TaskResult(goal="g", succeeded=True, summary="done")
    assert ok_task.expect_succeeded() is ok_task

    bad_task = TaskResult(goal="g", succeeded=False, summary="stuck")
    with pytest.raises(ExpectationFailedError, match="stuck"):
        bad_task.expect_succeeded()


@pytest.mark.asyncio
async def test_agent_act_with_expect_postcondition(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot()])
    grounder = make_grounder()

    # 1. Passing act + passing post-condition expect
    vision_ok = make_vision(
        see_values=[True],
        plans=[PlannedAction(action="finish", reasoning="done", final_answer="ok")],
    )
    agent_ok = AsyncAgent(driver=driver, grounder=grounder, vision=vision_ok)
    res = await agent_ok.act("Complete form", expect="Green banner visible")
    assert res.succeeded is True
    vision_ok.see.assert_awaited_once()

    # 2. Passing act + failing post-condition expect -> raises ExpectationFailedError
    vision_fail = make_vision(
        see_values=[False],
        plans=[PlannedAction(action="finish", reasoning="done", final_answer="ok")],
    )
    agent_fail = AsyncAgent(driver=driver, grounder=grounder, vision=vision_fail)
    with pytest.raises(ExpectationFailedError, match="Green banner visible"):
        await agent_fail.act("Complete form", expect="Green banner visible")


@pytest.mark.asyncio
async def test_hold_key_and_new_mcp_qa_tools(
    mocker: MockerFixture,
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    # AndroidDriver.hold_key sends --longpress
    android = AndroidDriver(serial="emu-1", config=DriverConfig(post_action_delay_s=0.0))
    adb_mock = mocker.AsyncMock(return_value=b"")
    mocker.patch.object(android, "_run_adb", new=adb_mock)
    await android.hold_key("power", 0.8)
    adb_mock.assert_awaited_once_with("shell", "input", "keyevent", "--longpress", "KEYCODE_POWER")

    # MCP server exposes iris_expect, iris_hold_key, and app lifecycle tools
    driver = make_driver([make_screenshot()])
    driver.hold_key = mocker.AsyncMock(return_value=None)
    primitives = AsyncPrimitives(
        driver=driver,
        grounder=make_grounder(),
        vision=make_vision(see_values=[True]),
    )
    server = create_mcp_server(primitives=primitives)

    mocker.patch(
        "iris.mcp_server.launch_app",
        return_value={"launched": "calc.exe", "method": "process", "pid": 1234},
    )
    mocker.patch("iris.mcp_server.is_process_running", return_value=True)
    mocker.patch("iris.mcp_server.close_process", return_value=True)
    mocker.patch("iris.mcp_server.focus_window", return_value="Calculator")

    exp_res = _tool_json(await server.call_tool("iris_expect", {"condition": "Menu visible"}))
    assert exp_res == {"condition": "Menu visible", "passed": True}

    hold_res = _tool_json(
        await server.call_tool("iris_hold_key", {"key": "w", "duration_s": 0.4})
    )
    assert hold_res["succeeded"] is True
    driver.hold_key.assert_awaited_once_with("w", 0.4)

    launched = _tool_json(await server.call_tool("iris_launch_app", {"target": "calc.exe"}))
    assert launched["pid"] == 1234

    alive = _tool_json(await server.call_tool("iris_process_alive", {"process_name": "calc.exe"}))
    assert alive == {"process_name": "calc.exe", "running": True}

    focused = _tool_json(
        await server.call_tool("iris_focus_window", {"title_substring": "Calculator"})
    )
    assert focused == {"query": "Calculator", "focused": True, "title": "Calculator"}

    closed = _tool_json(await server.call_tool("iris_close_app", {"process_name": "calc.exe"}))
    assert closed == {"process_name": "calc.exe", "closed": True}


@pytest.mark.asyncio
async def test_drift_guard_falls_back_to_planner_hint(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
) -> None:
    driver = make_driver([make_screenshot(size=(1080, 2400))])
    # Grounder drifts wildly to bottom-left (0.07, 0.99) while Planner hint is top-left (0.11, 0.08)
    grounder = make_grounder(NormalizedPoint(x=0.07, y=0.99))
    engine = AsyncPrimitives(driver=driver, grounder=grounder)
    hint = NormalizedPoint(x=0.11, y=0.08)

    res = await engine.click("Top-left back arrow", hint=hint)
    assert res.point == hint
    assert res.grounding_source == "direct"
    assert "drift_guard fallback" in str(res.details.get("grounder_raw_text", ""))
