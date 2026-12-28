"""MCP tool registrations for screen capture, grounding, and input primitives."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import Image as MCPImage
from mcp.server.mcpserver import MCPServer

from iris.core.geometry import clamp01, normalized_to_display_pixel
from iris.core.types import MouseButton, NormalizedBox, Screenshot
from iris.drivers import AndroidDriver, list_adb_devices
from iris.engine.primitives import AsyncPrimitives
from iris.mcp.batch import execute_batch_actions, resolve_target_or_point

WindowRectFn = Callable[[str], tuple[int, int, int, int] | None]


def _register_observation_tools(
    server: MCPServer,
    get_primitives: Callable[[], AsyncPrimitives],
    *,
    get_window_rect_fn: WindowRectFn,
) -> None:
    @server.tool(
        name="iris_display_info",
        description="Return active display geometry (resolution, DPI scale) and driver info.",
    )
    async def iris_display_info() -> dict[str, Any]:
        engine = get_primitives()
        display = engine.driver.display_info()
        grounder_healthy = False
        if engine.grounder is not None:
            probe = getattr(engine.grounder, "health_check", None)
            grounder_healthy = bool(await probe()) if callable(probe) else True
        payload: dict[str, Any] = {
            "driver": type(engine.driver).__name__,
            "dry_run": engine.dry_run,
            "grounder_configured": engine.grounder is not None,
            "grounder_healthy": grounder_healthy,
            "grounder_kind": engine.config.grounder_kind if engine.grounder is not None else None,
            "vision_configured": engine.vision is not None,
            "display": display.model_dump(mode="json"),
        }
        if isinstance(engine.driver, AndroidDriver):
            payload["adb_devices"] = [
                d.model_dump(mode="json")
                for d in list_adb_devices(
                    adb_path=engine.config.adb_path,
                    server_port=engine.config.adb_server_port,
                )
            ]
        return payload

    @server.tool(
        name="iris_screenshot",
        description=(
            "Capture the active screen (Windows or Android) and return a JPEG image. "
            "Optionally pass `window_title` (Windows) to crop tightly to a specific window for "
            "crisp high-density reading (note: `iris_click(x, y)` always uses full-screen [0,1])."
        ),
    )
    async def iris_screenshot(
        max_size: int = 1280,
        quality: int = 85,
        window_title: str | None = None,
    ) -> MCPImage:
        engine = get_primitives()
        shot = await engine.screenshot()
        if window_title:
            rect = await asyncio.to_thread(get_window_rect_fn, window_title)
            if rect is not None:
                left, top, right, bottom = rect
                disp = shot.display
                x1 = clamp01((left - disp.left) / float(max(disp.width, 1)))
                y1 = clamp01((top - disp.top) / float(max(disp.height, 1)))
                x2 = clamp01((right - disp.left) / float(max(disp.width, 1)))
                y2 = clamp01((bottom - disp.top) / float(max(disp.height, 1)))
                if x2 > x1 and y2 > y1:
                    cropped = shot.crop_normalized(NormalizedBox(x1=x1, y1=y1, x2=x2, y2=y2))
                    shot = Screenshot.from_pil(cropped)
        jpeg_bytes, _ = shot.resize_jpeg(max_size=max_size, quality=quality)
        return MCPImage(data=jpeg_bytes, format="jpeg")

    @server.tool(
        name="iris_ground",
        description="Locate a UI element described in natural language without clicking it.",
    )
    async def iris_ground(target: str) -> dict[str, Any]:
        engine = get_primitives()
        shot = await engine.screenshot()
        res = await engine.ground(target, screenshot=shot)
        px = normalized_to_display_pixel(res.point, shot.display)
        return {
            "target": target,
            "normalized": res.point.model_dump(mode="json"),
            "pixel": px.model_dump(mode="json"),
            "source": res.source,
            "confidence": res.confidence,
            "latency_ms": round(res.latency_ms, 2),
        }


def _register_input_tools(
    server: MCPServer,
    get_primitives: Callable[[], AsyncPrimitives],
) -> None:
    @server.tool(
        name="iris_click",
        description=(
            "Click or tap a UI target described in natural language (`target`) or at normalized "
            "[0.0, 1.0] coordinates (`x`, `y`). Use `button='right'` for right-click / Android "
            "long-press, or `clicks=2` for double-click."
        ),
    )
    async def iris_click(
        target: str | None = None,
        x: float | None = None,
        y: float | None = None,
        button: MouseButton = "left",
        clicks: int = 1,
        verify_change: bool = False,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = get_primitives()
        resolved = resolve_target_or_point(target, x, y)
        res = await engine.click(
            resolved,
            button=button,
            clicks=clicks,
            verify_change=verify_change,
            dry_run=dry_run,
        )
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_drag",
        description=(
            "Drag or swipe from start (`start_target` or `start_x`/`start_y`) to end "
            "(`end_target` or `end_x`/`end_y`)."
        ),
    )
    async def iris_drag(
        start_target: str | None = None,
        end_target: str | None = None,
        start_x: float | None = None,
        start_y: float | None = None,
        end_x: float | None = None,
        end_y: float | None = None,
        duration_s: float = 0.25,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = get_primitives()
        start = resolve_target_or_point(start_target, start_x, start_y, label="start_target")
        end = resolve_target_or_point(end_target, end_x, end_y, label="end_target")
        res = await engine.drag(start, end, duration_s=duration_s, dry_run=dry_run)
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_scroll",
        description=(
            "Scroll vertically (`delta_y`: positive=up, negative=down) and/or horizontally. "
            "Optionally specify `target` to hover/center on first."
        ),
    )
    async def iris_scroll(
        delta_y: int,
        target: str | None = None,
        delta_x: int = 0,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = get_primitives()
        res = await engine.scroll(delta_y, target=target, delta_x=delta_x, dry_run=dry_run)
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_type_text",
        description=(
            "Type Unicode/Chinese text into the focused input (or click/tap `target` first). "
            "Set `clear=True` to Ctrl+A & Backspace before typing, and `press_enter=True` to "
            "press Enter immediately after typing."
        ),
    )
    async def iris_type_text(
        text: str,
        target: str | None = None,
        paste: bool = False,
        clear: bool = False,
        press_enter: bool = False,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = get_primitives()
        res = await engine.type_text(
            text,
            target=target,
            paste=paste,
            clear=clear,
            press_enter=press_enter,
            dry_run=dry_run,
        )
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_batch",
        description=(
            "Execute a sequence of primitive GUI actions in a single MCP call (ideal for forms, "
            "calculators, and repetitive sequences). Each item in `actions` is an object with "
            "`action` ('click'|'double_click'|'right_click'|'type_text'|'press'|'hold_key'|"
            "'scroll'|'wait') plus that action's parameters (e.g. target/x/y, text/clear/"
            "press_enter, keys, delta_y, seconds)."
        ),
    )
    async def iris_batch(
        actions: list[dict[str, Any]],
        stop_on_error: bool = True,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = get_primitives()
        return await execute_batch_actions(
            engine, actions, stop_on_error=stop_on_error, dry_run=dry_run
        )

    @server.tool(
        name="iris_press",
        description=(
            "Press a single key or key chord (e.g. 'enter', 'ctrl+s', 'back', 'home', 'recent')."
        ),
    )
    async def iris_press(keys: str, dry_run: bool | None = None) -> dict[str, Any]:
        engine = get_primitives()
        res = await engine.press(keys, dry_run=dry_run)
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_hold_key",
        description=(
            "Press and hold a single key for `duration_s` seconds (useful for game movement, "
            "charging actions, or Android long-press keyevents)."
        ),
    )
    async def iris_hold_key(
        key: str,
        duration_s: float = 0.5,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = get_primitives()
        res = await engine.hold_key(key, duration_s, dry_run=dry_run)
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_wait",
        description="Pause asynchronously for `seconds`.",
    )
    async def iris_wait(seconds: float) -> dict[str, Any]:
        engine = get_primitives()
        res = await engine.wait(seconds)
        return res.model_dump(mode="json")


def register_action_tools(
    server: MCPServer,
    get_primitives: Callable[[], AsyncPrimitives],
    *,
    get_window_rect_fn: WindowRectFn,
) -> None:
    """Register observation, grounding, input, and batch tools on `server`."""
    _register_observation_tools(server, get_primitives, get_window_rect_fn=get_window_rect_fn)
    _register_input_tools(server, get_primitives)
