"""Modular MCP tool registrations and batch execution helpers for Iris."""

from __future__ import annotations

from iris.mcp.batch import execute_batch_actions, resolve_target_or_point
from iris.mcp.tools_actions import register_action_tools
from iris.mcp.tools_lifecycle import register_lifecycle_tools
from iris.mcp.tools_vision import build_dynamic_extract_schema, register_vision_tools

__all__ = [
    "build_dynamic_extract_schema",
    "execute_batch_actions",
    "register_action_tools",
    "register_lifecycle_tools",
    "register_vision_tools",
    "resolve_target_or_point",
]
