"""Model Context Protocol (MCP) Server exposing Iris GUI automation tools.

Compatible with `mcp` SDK v2 (`MCPServer`) over `stdio`, `streamable-http`, and `sse` transports,
allowing external AI agents (Claude Code, Antigravity, Cursor, etc.) to natively observe and
control Windows desktop or Android ADB devices through Iris.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import Image as MCPImage
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, create_model

from iris.cache.experience import LocalExperienceStore
from iris.core.config import DriverKind, GrounderKind, IrisConfig, OpenAIGrounderPreset
from iris.core.geometry import clamp01, normalized_to_display_pixel
from iris.core.types import MouseButton, NormalizedBox, NormalizedPoint, Screenshot
from iris.drivers import (
    AndroidDriver,
    close_process,
    focus_window,
    get_window_rect,
    is_process_running,
    launch_app,
    list_adb_devices,
)
from iris.engine.agent import AsyncAgent
from iris.engine.primitives import AsyncPrimitives
from iris.engine.sync import build_primitives
from iris.grounders import create_grounder

McpTransport = Literal["stdio", "streamable-http", "sse"]

_EXTRACT_TYPE_MAP: dict[str, Any] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": float,
    "bool": bool,
    "boolean": bool,
    "list[str]": list[str],
    "list[int]": list[int],
    "list[float]": list[float],
}


def build_dynamic_extract_schema(fields: dict[str, str]) -> type[BaseModel]:
    """Build a Pydantic v2 schema dynamically from a `{field_name: type_name}` mapping."""
    if not fields:
        raise ValueError("`fields` must be a non-empty mapping of field names to types.")
    model_fields: dict[str, Any] = {}
    for name, raw_type in fields.items():
        clean_name = name.strip()
        if not clean_name.isidentifier():
            raise ValueError(f"Invalid field name {name!r}: must be a valid Python identifier.")
        resolved_type = _EXTRACT_TYPE_MAP.get(raw_type.strip().lower())
        if resolved_type is None:
            supported = ", ".join(sorted(_EXTRACT_TYPE_MAP))
            raise ValueError(
                f"Unsupported field type {raw_type!r} for field {name!r}. Supported: {supported}."
            )
        model_fields[clean_name] = (resolved_type, ...)
    return create_model("IrisExtractedData", **model_fields)


def _resolve_target_or_point(
    target: str | None,
    x: float | None,
    y: float | None,
    *,
    label: str = "target",
) -> str | NormalizedPoint:
    if target is not None and target.strip():
        return target.strip()
    if x is not None and y is not None:
        return NormalizedPoint(x=x, y=y)
    raise ValueError(f"Provide either `{label}` (natural language) or normalized `x` and `y`.")


def create_mcp_server(
    *,
    primitives: AsyncPrimitives | None = None,
    config: IrisConfig | None = None,
    driver_kind: DriverKind | None = None,
    adb_serial: str | None = None,
    adb_server_port: int | None = None,
    grounder_kind: GrounderKind | None = None,
    grounder_url: str | None = None,
    grounder_model: str | None = None,
    grounder_preset: OpenAIGrounderPreset | None = None,
    use_grounder: bool = True,
    vision: str | None = None,
    cache_dir: Path | None = None,
    trace_dir: Path | None = None,
    dry_run: bool = False,
) -> MCPServer:
    """Create a configured Iris `MCPServer` instance exposing GUI automation tools."""
    cached_primitives: AsyncPrimitives | None = primitives

    def _get_primitives() -> AsyncPrimitives:
        nonlocal cached_primitives
        if cached_primitives is not None:
            return cached_primitives

        load_dotenv(Path.cwd() / ".env")
        cfg = config or IrisConfig()
        updates: dict[str, Any] = {}
        if driver_kind is not None:
            updates["driver_kind"] = driver_kind
        if adb_serial is not None:
            updates["adb_serial"] = adb_serial
        if adb_server_port is not None:
            updates["adb_server_port"] = adb_server_port
        if grounder_kind is not None:
            updates["grounder_kind"] = grounder_kind
        if dry_run:
            updates["dry_run"] = True
        if updates:
            cfg = cfg.model_copy(update=updates)

        resolved_grounder = (
            create_grounder(
                cfg,
                kind=grounder_kind,
                base_url=grounder_url,
                model=grounder_model,
                preset=grounder_preset,
            )
            if use_grounder
            else None
        )
        cached_primitives = build_primitives(
            grounder=resolved_grounder,
            vision=vision if vision is not None else cfg.vision_model,
            cache=(cache_dir if cache_dir is not None else cfg.cache_dir) if use_grounder else None,
            tracer=trace_dir if trace_dir is not None else cfg.trace_dir,
            config=cfg,
        )
        return cached_primitives

    server = MCPServer(
        name="iris",
        title="Iris GUI Automation",
        description=(
            "Pure-vision, local-first GUI automation server for Windows desktop and Android ADB."
        ),
        instructions=(
            "Call iris_display_info once to check active driver, resolution, grounder_healthy, "
            "and vision_configured. Use iris_screenshot to observe the screen before acting. "
            "When grounder_healthy=True (recommended), pass natural-language `target` descriptions "
            "to iris_click/iris_type_text for pixel-accurate local grounding. Note that iris mcp "
            "does NOT auto-start the local MolmoPoint GPU server; if grounder_configured=True but "
            "grounder_healthy=False, either ask the user to start `iris serve-molmo` (recommended "
            "for dense 4K/game UI) or pass normalized [0.0, 1.0] `(x, y)` coordinates directly. "
            "On Android, ALWAYS use iris_scroll (delta_y < 0 down, delta_y > 0 up) instead of "
            "iris_drag for scrolling lists/feeds. Use dry_run=True to preview risky actions, and "
            "never execute destructive, account-modifying, or financial actions without approval."
        ),
        version="0.1.0",
    )

    @server.tool(
        name="iris_display_info",
        description="Return active display geometry (resolution, DPI scale) and driver info.",
    )
    async def iris_display_info() -> dict[str, Any]:
        engine = _get_primitives()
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
        engine = _get_primitives()
        shot = await engine.screenshot()
        if window_title:
            rect = await asyncio.to_thread(get_window_rect, window_title)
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
        engine = _get_primitives()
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
        engine = _get_primitives()
        resolved = _resolve_target_or_point(target, x, y)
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
        engine = _get_primitives()
        start = _resolve_target_or_point(start_target, start_x, start_y, label="start_target")
        end = _resolve_target_or_point(end_target, end_x, end_y, label="end_target")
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
        engine = _get_primitives()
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
        engine = _get_primitives()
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
        engine = _get_primitives()
        results: list[dict[str, Any]] = []
        all_ok = True
        for idx, item in enumerate(actions):
            act_name = str(item.get("action", "")).strip().lower()
            step_dry = item.get("dry_run", dry_run)
            try:
                if act_name in ("click", "double_click", "right_click"):
                    resolved = _resolve_target_or_point(
                        item.get("target"), item.get("x"), item.get("y")
                    )
                    btn: MouseButton = (
                        "right"
                        if act_name == "right_click"
                        else str(item.get("button", "left"))  # type: ignore[assignment]
                    )
                    clicks = 2 if act_name == "double_click" else int(item.get("clicks", 1))
                    res = await engine.click(
                        resolved,
                        button=btn,
                        clicks=clicks,
                        verify_change=bool(item.get("verify_change", False)),
                        dry_run=step_dry,
                    )
                elif act_name == "type_text":
                    raw_target = item.get("target")
                    has_xy = item.get("x") is not None and item.get("y") is not None
                    if raw_target is None and has_xy:
                        resolved_opt: str | NormalizedPoint | None = NormalizedPoint(
                            x=float(item["x"]), y=float(item["y"])
                        )
                    else:
                        resolved_opt = str(raw_target) if raw_target is not None else None
                    res = await engine.type_text(
                        str(item["text"]),
                        target=resolved_opt,
                        paste=bool(item.get("paste", False)),
                        clear=bool(item.get("clear", False)),
                        press_enter=bool(item.get("press_enter", False)),
                        dry_run=step_dry,
                    )
                elif act_name == "press":
                    res = await engine.press(str(item["keys"]), dry_run=step_dry)
                elif act_name == "hold_key":
                    res = await engine.hold_key(
                        str(item["key"]),
                        float(item.get("duration_s", 0.5)),
                        dry_run=step_dry,
                    )
                elif act_name == "scroll":
                    res = await engine.scroll(
                        int(item.get("delta_y", 0)),
                        target=item.get("target"),
                        delta_x=int(item.get("delta_x", 0)),
                        dry_run=step_dry,
                    )
                elif act_name == "wait":
                    res = await engine.wait(float(item.get("seconds", 0.5)))
                else:
                    raise ValueError(f"Unsupported batch action[{idx}]: {act_name!r}")
                results.append(res.model_dump(mode="json"))
            except Exception as exc:
                all_ok = False
                results.append(
                    {"index": idx, "action": act_name, "succeeded": False, "error": str(exc)}
                )
                if stop_on_error:
                    break
        return {
            "succeeded": all_ok,
            "executed": len(results),
            "total": len(actions),
            "results": results,
        }

    @server.tool(
        name="iris_press",
        description=(
            "Press a single key or key chord (e.g. 'enter', 'ctrl+s', 'back', 'home', 'recent')."
        ),
    )
    async def iris_press(keys: str, dry_run: bool | None = None) -> dict[str, Any]:
        engine = _get_primitives()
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
        engine = _get_primitives()
        res = await engine.hold_key(key, duration_s, dry_run=dry_run)
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_launch_app",
        description=(
            "Launch a desktop application, shortcut (.lnk/.url), or URI scheme (e.g. steam://)."
        ),
    )
    async def iris_launch_app(
        target: str,
        args: list[str] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(launch_app, target, args=args or ())

    @server.tool(
        name="iris_process_alive",
        description="Check whether a desktop process (e.g. 'Overcooked2.exe') is running.",
    )
    async def iris_process_alive(process_name: str) -> dict[str, Any]:
        alive = await asyncio.to_thread(is_process_running, process_name)
        return {"process_name": process_name, "running": alive}

    @server.tool(
        name="iris_close_app",
        description="Close a desktop process by image name (graceful by default, or `force=True`).",
    )
    async def iris_close_app(process_name: str, force: bool = False) -> dict[str, Any]:
        closed = await asyncio.to_thread(close_process, process_name, force=force)
        return {"process_name": process_name, "closed": closed}

    @server.tool(
        name="iris_focus_window",
        description="Bring the first visible window matching `title_substring` to the foreground.",
    )
    async def iris_focus_window(title_substring: str) -> dict[str, Any]:
        title = await asyncio.to_thread(focus_window, title_substring)
        return {"query": title_substring, "focused": title is not None, "title": title}

    @server.tool(
        name="iris_wait",
        description="Pause asynchronously for `seconds`.",
    )
    async def iris_wait(seconds: float) -> dict[str, Any]:
        engine = _get_primitives()
        res = await engine.wait(seconds)
        return res.model_dump(mode="json")

    @server.tool(
        name="iris_see",
        description="Evaluate whether a visual condition is currently true on screen.",
    )
    async def iris_see(condition: str) -> dict[str, Any]:
        engine = _get_primitives()
        satisfied = await engine.see(condition)
        return {"condition": condition, "satisfied": satisfied}

    @server.tool(
        name="iris_expect",
        description="Assert that a visual condition is currently true; raises error if false.",
    )
    async def iris_expect(condition: str) -> dict[str, Any]:
        engine = _get_primitives()
        await engine.expect(condition)
        return {"condition": condition, "passed": True}

    @server.tool(
        name="iris_wait_for",
        description="Poll until a visual condition becomes true or raise an error on timeout.",
    )
    async def iris_wait_for(
        condition: str,
        timeout_s: float = 10.0,
        poll_interval_s: float = 0.5,
    ) -> dict[str, Any]:
        engine = _get_primitives()
        await engine.wait_for(condition, timeout_s=timeout_s, poll_interval_s=poll_interval_s)
        return {"condition": condition, "passed": True}

    @server.tool(
        name="iris_extract",
        description=(
            "Extract structured data from the current screenshot. Pass `fields` as a JSON object "
            "mapping field names to primitive types (str, int, float, bool, list[str])."
        ),
    )
    async def iris_extract(prompt: str, fields: dict[str, str]) -> dict[str, Any]:
        engine = _get_primitives()
        schema = build_dynamic_extract_schema(fields)
        extracted = await engine.extract(prompt, schema=schema)
        return extracted.model_dump(mode="json")

    @server.tool(
        name="iris_act",
        description=(
            "Autonomously execute a multi-step GUI goal using Iris's dual-model Observe -> Plan "
            "-> Ground -> Act -> Verify loop. Optional `expect` asserts a post-condition and "
            "optional `output_fields` extracts structured JSON data upon completion."
        ),
    )
    async def iris_act(
        goal: str,
        max_steps: int = 15,
        expect: str | None = None,
        output_fields: dict[str, str] | None = None,
        dry_run: bool | None = None,
    ) -> dict[str, Any]:
        engine = _get_primitives()
        exp_store = (
            LocalExperienceStore(engine.config.experience_dir)
            if engine.config.experience_dir is not None
            else None
        )
        agent = AsyncAgent(
            driver=engine.driver,
            grounder=engine.grounder,
            vision=engine.vision,
            tracer=engine.tracer,
            experience_store=exp_store,
            config=engine.config,
        )
        schema = build_dynamic_extract_schema(output_fields) if output_fields else None
        result = await agent.act(
            goal,
            max_steps=max_steps,
            dry_run=dry_run,
            expect=expect,
            output_schema=schema,
        )
        return result.model_dump(mode="json")

    return server


def run_mcp_server(
    *,
    transport: McpTransport = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    driver_kind: DriverKind | None = None,
    adb_serial: str | None = None,
    adb_server_port: int | None = None,
    grounder_kind: GrounderKind | None = None,
    grounder_url: str | None = None,
    grounder_model: str | None = None,
    grounder_preset: OpenAIGrounderPreset | None = None,
    use_grounder: bool = True,
    vision: str | None = None,
    cache_dir: Path | None = None,
    trace_dir: Path | None = None,
    dry_run: bool = False,
) -> None:
    """Start the Iris MCP Server using `stdio` (default), `streamable-http`, or `sse`."""
    server = create_mcp_server(
        driver_kind=driver_kind,
        adb_serial=adb_serial,
        adb_server_port=adb_server_port,
        grounder_kind=grounder_kind,
        grounder_url=grounder_url,
        grounder_model=grounder_model,
        grounder_preset=grounder_preset,
        use_grounder=use_grounder,
        vision=vision,
        cache_dir=cache_dir,
        trace_dir=trace_dir,
        dry_run=dry_run,
    )
    if transport == "stdio":
        server.run(transport="stdio")
    elif transport == "streamable-http":
        asyncio.run(server.run_streamable_http_async(host=host, port=port))
    else:
        asyncio.run(server.run_sse_async(host=host, port=port))
