"""MCP tool registrations for desktop app & window lifecycle operations."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from mcp.server.mcpserver import MCPServer


def register_lifecycle_tools(
    server: MCPServer,
    *,
    launch_app_fn: Callable[[str, Sequence[str]], dict[str, Any]],
    is_process_running_fn: Callable[[str], bool],
    close_process_fn: Callable[[str, bool], bool],
    focus_window_fn: Callable[[str], str | None],
) -> None:
    """Register `iris_launch_app`, `iris_process_alive`, `iris_close_app`, `iris_focus_window`."""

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
        return await asyncio.to_thread(launch_app_fn, target, args or ())

    @server.tool(
        name="iris_process_alive",
        description="Check whether a desktop process (e.g. 'Overcooked2.exe') is running.",
    )
    async def iris_process_alive(process_name: str) -> dict[str, Any]:
        alive = await asyncio.to_thread(is_process_running_fn, process_name)
        return {"process_name": process_name, "running": alive}

    @server.tool(
        name="iris_close_app",
        description="Close a desktop process by image name (graceful by default, or `force=True`).",
    )
    async def iris_close_app(process_name: str, force: bool = False) -> dict[str, Any]:
        closed = await asyncio.to_thread(close_process_fn, process_name, force)
        return {"process_name": process_name, "closed": closed}

    @server.tool(
        name="iris_focus_window",
        description="Bring the first visible window matching `title_substring` to the foreground.",
    )
    async def iris_focus_window(title_substring: str) -> dict[str, Any]:
        title = await asyncio.to_thread(focus_window_fn, title_substring)
        return {"query": title_substring, "focused": title is not None, "title": title}
