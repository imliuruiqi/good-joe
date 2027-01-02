"""Model Context Protocol (MCP) Server exposing Joe GUI automation tools.

Compatible with `mcp` SDK v2 (`MCPServer`) over `stdio`, `streamable-http`, and `sse` transports,
allowing external AI agents (Claude Code, Antigravity, Cursor, etc.) to natively observe and
control Windows desktop or Android ADB devices through Joe.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from joe.core.config import DriverKind, GrounderKind, JoeConfig, OpenAIGrounderPreset
from joe.core.protocols import MachineProvider
from joe.drivers import (
    close_process,
    focus_window,
    get_window_rect,
    is_process_running,
    launch_app,
)
from joe.engine.factory import build_primitives
from joe.engine.primitives import AsyncPrimitives
from joe.grounders import create_grounder
from joe.machines import create_machine_provider
from joe.mcp.batch import resolve_target_or_point as _resolve_target_or_point
from joe.mcp.tools_actions import register_action_tools
from joe.mcp.tools_lifecycle import register_lifecycle_tools
from joe.mcp.tools_machines import register_machine_tools
from joe.mcp.tools_vision import (
    build_dynamic_extract_schema as build_dynamic_extract_schema,
)
from joe.mcp.tools_vision import register_vision_tools

McpTransport = Literal["stdio", "streamable-http", "sse"]

_MCP_SERVER_INSTRUCTIONS = (
    "Call joe_display_info once to check active driver, resolution, grounder_healthy, "
    "and vision_configured. Use joe_screenshot to observe the screen before acting. "
    "When grounder_healthy=True (recommended), pass natural-language `target` descriptions "
    "to joe_click/joe_type_text for pixel-accurate local grounding. Note that joe mcp "
    "does NOT auto-start the local MolmoPoint GPU server; if grounder_configured=True but "
    "grounder_healthy=False, either ask the user to start `joe serve-molmo` (recommended "
    "for dense 4K/game UI) or pass normalized [0.0, 1.0] `(x, y)` coordinates directly. "
    "On Android, ALWAYS use joe_scroll (delta_y < 0 down, delta_y > 0 up) instead of "
    "joe_drag for scrolling lists/feeds. Use dry_run=True to preview risky actions, and "
    "never execute destructive, account-modifying, or financial actions without approval."
)

__all__ = [
    "McpTransport",
    "_resolve_target_or_point",
    "build_dynamic_extract_schema",
    "create_mcp_server",
    "run_mcp_server",
]


def create_mcp_server(
    *,
    primitives: AsyncPrimitives | None = None,
    machine_provider: MachineProvider | None = None,
    config: JoeConfig | None = None,
    driver_kind: DriverKind | None = None,
    adb_serial: str | None = None,
    adb_server_port: int | None = None,
    rdp_host: str | None = None,
    rdp_port: int | None = None,
    rdp_username: str | None = None,
    rdp_password: str | None = None,
    remote_url: str | None = None,
    remote_token: str | None = None,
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
    """Create a configured Joe `MCPServer` instance exposing GUI automation tools."""
    cached_primitives: AsyncPrimitives | None = primitives

    def _get_primitives() -> AsyncPrimitives:
        nonlocal cached_primitives
        if cached_primitives is not None:
            return cached_primitives

        load_dotenv(Path.cwd() / ".env")
        cfg = (config or JoeConfig()).with_overrides(
            driver_kind=driver_kind,
            adb_serial=adb_serial,
            adb_server_port=adb_server_port,
            rdp_host=rdp_host,
            rdp_port=rdp_port,
            rdp_username=rdp_username,
            rdp_password=rdp_password,
            remote_url=remote_url,
            remote_token=remote_token,
            grounder_kind=grounder_kind,
            dry_run=True if dry_run else None,
        )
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
        name="joe",
        title="Joe GUI Automation",
        description=(
            "Pure-vision, local-first GUI automation server for Windows desktop and Android ADB."
        ),
        instructions=_MCP_SERVER_INSTRUCTIONS,
        version="0.1.0",
    )

    register_action_tools(
        server,
        _get_primitives,
        get_window_rect_fn=lambda title: get_window_rect(title),
    )
    cached_provider: MachineProvider | None = machine_provider

    def _get_machine_provider() -> MachineProvider:
        nonlocal cached_provider
        if cached_provider is None:
            cached_provider = create_machine_provider("auto")
        return cached_provider

    register_lifecycle_tools(
        server,
        launch_app_fn=lambda target, args: launch_app(target, args=args),
        is_process_running_fn=lambda name: is_process_running(name),
        close_process_fn=lambda name, force: close_process(name, force=force),
        focus_window_fn=lambda sub: focus_window(sub),
    )
    register_machine_tools(server, _get_machine_provider)
    register_vision_tools(server, _get_primitives)

    return server


def run_mcp_server(
    *,
    transport: McpTransport = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    driver_kind: DriverKind | None = None,
    adb_serial: str | None = None,
    adb_server_port: int | None = None,
    rdp_host: str | None = None,
    rdp_port: int | None = None,
    rdp_username: str | None = None,
    rdp_password: str | None = None,
    remote_url: str | None = None,
    remote_token: str | None = None,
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
    """Start the Joe MCP Server using `stdio` (default), `streamable-http`, or `sse`."""
    server = create_mcp_server(
        driver_kind=driver_kind,
        adb_serial=adb_serial,
        adb_server_port=adb_server_port,
        rdp_host=rdp_host,
        rdp_port=rdp_port,
        rdp_username=rdp_username,
        rdp_password=rdp_password,
        remote_url=remote_url,
        remote_token=remote_token,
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
