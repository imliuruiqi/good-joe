"""Unit tests for the Joe MCP Server (`src/joe/mcp_server.py`) and `joe mcp` CLI."""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp.types import CallToolResult, ImageContent, TextContent
from pytest_mock import MockerFixture
from typer.testing import CliRunner

from joe.cli.app import app
from joe.core.config import JoeConfig
from joe.core.types import NormalizedPoint, PlannedAction
from joe.engine.primitives import AsyncPrimitives
from joe.mcp_server import build_dynamic_extract_schema, create_mcp_server
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


def _extract_json_result(result: Any) -> dict[str, Any]:
    assert isinstance(result, CallToolResult)
    if result.structured_content is not None:
        return dict(result.structured_content)
    assert result.content
    first = result.content[0]
    assert isinstance(first, TextContent)
    parsed = json.loads(first.text)
    assert isinstance(parsed, dict)
    return parsed


def test_build_dynamic_extract_schema_validation() -> None:
    schema = build_dynamic_extract_schema(
        {"price": "float", "title": "str", "count": "int", "ok": "bool", "tags": "list[str]"}
    )
    inst = schema.model_validate(
        {"price": 9.5, "title": "Widget", "count": 2, "ok": True, "tags": ["a", "b"]}
    )
    assert inst.model_dump() == {
        "price": 9.5,
        "title": "Widget",
        "count": 2,
        "ok": True,
        "tags": ["a", "b"],
    }

    with pytest.raises(ValueError, match="non-empty"):
        build_dynamic_extract_schema({})

    with pytest.raises(ValueError, match="Invalid field name"):
        build_dynamic_extract_schema({"bad-name": "str"})

    with pytest.raises(ValueError, match="Unsupported field type"):
        build_dynamic_extract_schema({"x": "datetime"})


@pytest.mark.asyncio
async def test_mcp_server_registers_all_tools(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    primitives = AsyncPrimitives(
        driver=make_driver([make_screenshot()]),
        grounder=make_grounder(),
        vision=make_vision(),
    )
    server = create_mcp_server(primitives=primitives)
    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert {
        "joe_display_info",
        "joe_screenshot",
        "joe_ground",
        "joe_click",
        "joe_drag",
        "joe_scroll",
        "joe_type_text",
        "joe_batch",
        "joe_press",
        "joe_wait",
        "joe_see",
        "joe_wait_for",
        "joe_extract",
        "joe_act",
    }.issubset(names)


@pytest.mark.asyncio
async def test_mcp_server_tool_calls_end_to_end(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot(size=(800, 600))])
    grounder = make_grounder(NormalizedPoint(x=0.5, y=0.25))
    vision = make_vision(
        see_values=[True],
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click submit",
                target_description="Submit button",
                expected_outcome="Submitted",
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="Completed"),
        ],
    )

    async def _fake_extract(_shot: Any, _prompt: str, schema: type[Any]) -> Any:
        return schema.model_validate({"total": 42.5, "currency": "USD"})

    vision.extract.side_effect = _fake_extract

    primitives = AsyncPrimitives(
        driver=driver,
        grounder=grounder,
        vision=vision,
        config=JoeConfig(),
    )
    server = create_mcp_server(primitives=primitives)

    # 1. display_info
    info = _extract_json_result(await server.call_tool("joe_display_info", {}))
    assert info["display"]["width"] == 800
    assert info["display"]["height"] == 600
    assert info["grounder_configured"] is True
    assert info["grounder_healthy"] is True
    assert info["vision_configured"] is True

    # 2. screenshot -> ImageContent (JPEG)
    shot_res = await server.call_tool("joe_screenshot", {"max_size": 400, "quality": 80})
    assert isinstance(shot_res, CallToolResult)
    assert any(
        isinstance(item, ImageContent) and item.mime_type == "image/jpeg"
        for item in shot_res.content
    )

    # 3. ground
    grounded = _extract_json_result(await server.call_tool("joe_ground", {"target": "Login"}))
    assert grounded["normalized"] == {"x": 0.5, "y": 0.25}
    assert grounded["source"] == "model"

    # 4. click (natural language + dry_run)
    clicked_dry = _extract_json_result(
        await server.call_tool("joe_click", {"target": "Login", "dry_run": True})
    )
    assert clicked_dry["succeeded"] is True
    assert clicked_dry["details"]["dry_run"] is True
    driver.click.assert_not_awaited()

    # 5. click (direct normalized coords)
    clicked = _extract_json_result(
        await server.call_tool("joe_click", {"x": 0.2, "y": 0.3, "button": "right"})
    )
    assert clicked["kind"] == "right_click"
    driver.click.assert_awaited_once()

    # 6. drag, scroll, type_text, press, wait
    dragged = _extract_json_result(
        await server.call_tool(
            "joe_drag",
            {"start_x": 0.1, "start_y": 0.2, "end_x": 0.8, "end_y": 0.9},
        )
    )
    assert dragged["kind"] == "drag"

    scrolled = _extract_json_result(await server.call_tool("joe_scroll", {"delta_y": -3}))
    assert scrolled["kind"] == "scroll"

    typed = _extract_json_result(
        await server.call_tool("joe_type_text", {"text": "你好Joe", "target": "Search box"})
    )
    assert typed["kind"] == "type_text"

    pressed = _extract_json_result(await server.call_tool("joe_press", {"keys": "back"}))
    assert pressed["kind"] == "press"
    assert pressed["target"] == "back"

    waited = _extract_json_result(await server.call_tool("joe_wait", {"seconds": 0.0}))
    assert waited["kind"] == "wait"

    # 7. see, wait_for, extract, act
    seen = _extract_json_result(await server.call_tool("joe_see", {"condition": "Banner visible"}))
    assert seen["satisfied"] is True

    waited_for = _extract_json_result(
        await server.call_tool(
            "joe_wait_for",
            {"condition": "Banner visible", "timeout_s": 1.0, "poll_interval_s": 0.1},
        )
    )
    assert waited_for["passed"] is True

    extracted = _extract_json_result(
        await server.call_tool(
            "joe_extract",
            {"prompt": "Read total", "fields": {"total": "float", "currency": "str"}},
        )
    )
    assert extracted == {"total": 42.5, "currency": "USD"}

    acted = _extract_json_result(
        await server.call_tool("joe_act", {"goal": "Submit form", "max_steps": 4, "dry_run": True})
    )
    assert acted["succeeded"] is True
    assert acted["summary"] == "Completed"


def test_cli_mcp_command_delegates_to_run_mcp_server(mocker: MockerFixture) -> None:
    mock_run = mocker.patch("joe.cli.serving.run_mcp_server")
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "mcp",
            "--transport",
            "streamable-http",
            "--port",
            "9001",
            "--driver",
            "android",
            "--adb-serial",
            "emulator-5554",
            "--grounder-kind",
            "openai",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.output
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert kwargs["transport"] == "streamable-http"
    assert kwargs["port"] == 9001
    assert kwargs["driver_kind"] == "android"
    assert kwargs["adb_serial"] == "emulator-5554"
    assert kwargs["grounder_kind"] == "openai"
    assert kwargs["dry_run"] is True


@pytest.mark.asyncio
async def test_mcp_batch_and_window_scoped_screenshot(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    mocker: MockerFixture,
) -> None:
    driver = make_driver([make_screenshot(size=(1600, 900))])
    grounder = make_grounder(NormalizedPoint(x=0.3, y=0.4))
    primitives = AsyncPrimitives(driver=driver, grounder=grounder, config=JoeConfig())
    server = create_mcp_server(primitives=primitives)

    # Window-scoped screenshot crops to mocked window rect
    mocker.patch("joe.mcp_server.get_window_rect", return_value=(100, 100, 500, 400))
    win_shot = await server.call_tool(
        "joe_screenshot", {"window_title": "Calculator", "max_size": 800}
    )
    assert isinstance(win_shot, CallToolResult)
    assert any(
        isinstance(c, ImageContent) and c.mime_type == "image/jpeg" for c in win_shot.content
    )

    # Batch execution runs multiple actions in a single MCP call
    batch_res = _extract_json_result(
        await server.call_tool(
            "joe_batch",
            {
                "actions": [
                    {"action": "click", "target": "Input box"},
                    {"action": "type_text", "text": "12*8", "clear": True, "press_enter": True},
                    {"action": "wait", "seconds": 0.01},
                ]
            },
        )
    )
    assert batch_res["succeeded"] is True
    assert batch_res["executed"] == 3
    assert batch_res["total"] == 3
    assert batch_res["results"][1]["details"]["clear"] is True
    assert batch_res["results"][1]["details"]["press_enter"] is True


def test_run_mcp_server_forwards_remote_worker_options(mocker: MockerFixture) -> None:
    from joe.mcp_server import run_mcp_server

    fake_server = mocker.MagicMock()
    mock_create = mocker.patch("joe.mcp_server.create_mcp_server", return_value=fake_server)

    run_mcp_server(
        transport="stdio",
        driver_kind="remote",
        remote_url="http://127.0.0.1:8765",
        remote_token="secret-token",
    )

    mock_create.assert_called_once()
    kwargs = mock_create.call_args.kwargs
    assert kwargs["driver_kind"] == "remote"
    assert kwargs["remote_url"] == "http://127.0.0.1:8765"
    assert kwargs["remote_token"] == "secret-token"
    fake_server.run.assert_called_once_with(transport="stdio")

