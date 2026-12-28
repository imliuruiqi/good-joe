"""MCP tool registrations for VLM perception, extraction, and autonomous act()."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, create_model

from iris.cache.experience import LocalExperienceStore
from iris.engine.agent import AsyncAgent
from iris.engine.primitives import AsyncPrimitives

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


def register_vision_tools(
    server: MCPServer,
    get_primitives: Callable[[], AsyncPrimitives],
) -> None:
    """Register `iris_see`, `iris_expect`, `iris_wait_for`, `iris_extract`, and `iris_act`."""

    @server.tool(
        name="iris_see",
        description="Evaluate whether a visual condition is currently true on screen.",
    )
    async def iris_see(condition: str) -> dict[str, Any]:
        engine = get_primitives()
        satisfied = await engine.see(condition)
        return {"condition": condition, "satisfied": satisfied}

    @server.tool(
        name="iris_expect",
        description="Assert that a visual condition is currently true; raises error if false.",
    )
    async def iris_expect(condition: str) -> dict[str, Any]:
        engine = get_primitives()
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
        engine = get_primitives()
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
        engine = get_primitives()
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
        engine = get_primitives()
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
