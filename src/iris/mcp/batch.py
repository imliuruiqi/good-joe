"""Target resolution and batch action dispatch helpers for the Iris MCP server."""

from __future__ import annotations

from typing import Any

from iris.core.types import ActionResult, MouseButton, NormalizedPoint
from iris.engine.primitives import AsyncPrimitives


def resolve_target_or_point(
    target: str | None,
    x: float | None,
    y: float | None,
    *,
    label: str = "target",
) -> str | NormalizedPoint:
    """Resolve either a natural-language `target` string or normalized `(x, y)` coordinates."""
    if target is not None and target.strip():
        return target.strip()
    if x is not None and y is not None:
        return NormalizedPoint(x=x, y=y)
    raise ValueError(f"Provide either `{label}` (natural language) or normalized `x` and `y`.")


async def dispatch_batch_item(
    engine: AsyncPrimitives,
    item: dict[str, Any],
    *,
    index: int,
    default_dry_run: bool | None = None,
) -> ActionResult:
    """Execute a single action dict from `iris_batch` against `engine`."""
    act_name = str(item.get("action", "")).strip().lower()
    step_dry = item.get("dry_run", default_dry_run)

    if act_name in ("click", "double_click", "right_click"):
        resolved = resolve_target_or_point(item.get("target"), item.get("x"), item.get("y"))
        btn: MouseButton = (
            "right"
            if act_name == "right_click"
            else str(item.get("button", "left"))  # type: ignore[assignment]
        )
        clicks = 2 if act_name == "double_click" else int(item.get("clicks", 1))
        return await engine.click(
            resolved,
            button=btn,
            clicks=clicks,
            verify_change=bool(item.get("verify_change", False)),
            dry_run=step_dry,
        )

    if act_name == "type_text":
        raw_target = item.get("target")
        has_xy = item.get("x") is not None and item.get("y") is not None
        if raw_target is None and has_xy:
            resolved_opt: str | NormalizedPoint | None = NormalizedPoint(
                x=float(item["x"]), y=float(item["y"])
            )
        else:
            resolved_opt = str(raw_target) if raw_target is not None else None
        return await engine.type_text(
            str(item["text"]),
            target=resolved_opt,
            paste=bool(item.get("paste", False)),
            clear=bool(item.get("clear", False)),
            press_enter=bool(item.get("press_enter", False)),
            dry_run=step_dry,
        )

    if act_name == "press":
        return await engine.press(str(item["keys"]), dry_run=step_dry)

    if act_name == "hold_key":
        return await engine.hold_key(
            str(item["key"]),
            float(item.get("duration_s", 0.5)),
            dry_run=step_dry,
        )

    if act_name == "scroll":
        return await engine.scroll(
            int(item.get("delta_y", 0)),
            target=item.get("target"),
            delta_x=int(item.get("delta_x", 0)),
            dry_run=step_dry,
        )

    if act_name == "wait":
        return await engine.wait(float(item.get("seconds", 0.5)))

    raise ValueError(f"Unsupported batch action[{index}]: {act_name!r}")


async def execute_batch_actions(
    engine: AsyncPrimitives,
    actions: list[dict[str, Any]],
    *,
    stop_on_error: bool = True,
    dry_run: bool | None = None,
) -> dict[str, Any]:
    """Run a list of primitive GUI action dicts sequentially and aggregate JSON results."""
    results: list[dict[str, Any]] = []
    all_ok = True
    for idx, item in enumerate(actions):
        act_name = str(item.get("action", "")).strip().lower()
        try:
            res = await dispatch_batch_item(engine, item, index=idx, default_dry_run=dry_run)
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
