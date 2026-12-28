"""Helpers for resolving and executing `PlannedAction` objects via `AsyncPrimitives`."""

from __future__ import annotations

from typing import Any

from iris.core.errors import VisionError
from iris.core.types import ActionResult, NormalizedPoint, PlannedAction, Screenshot
from iris.engine.primitives import AsyncPrimitives


def resolve_plan_target(
    primitives: AsyncPrimitives,
    plan: PlannedAction,
) -> str | NormalizedPoint:
    """Choose semantic description (dual-model) or direct point (single-model)."""
    if primitives.grounder is not None and plan.target_description:
        return plan.target_description
    if plan.planner_point is not None:
        return plan.planner_point
    if plan.target_description:
        return plan.target_description
    raise VisionError(
        f"Planned `{plan.action}` action provided neither `target_description` "
        "nor `target_box`/`coarse_point`."
    )


def resolve_secondary_target(
    primitives: AsyncPrimitives,
    plan: PlannedAction,
) -> str | NormalizedPoint:
    """Resolve drag destination target for dual-model or single-model mode."""
    if primitives.grounder is not None and plan.secondary_target_description:
        return plan.secondary_target_description
    if plan.secondary_target_box is not None:
        return plan.secondary_target_box.center
    if plan.secondary_target_description:
        return plan.secondary_target_description
    raise VisionError(
        "Planned `drag` action must provide `secondary_target_description` "
        "or `secondary_target_box`."
    )


def resolve_optional_target(
    primitives: AsyncPrimitives,
    plan: PlannedAction,
) -> str | NormalizedPoint | None:
    """Resolve an optional focus/hover target for `scroll` or `type_text`."""
    if primitives.grounder is not None and plan.target_description:
        return plan.target_description
    if plan.planner_point is not None:
        return plan.planner_point
    return plan.target_description


def plan_action_args(plan: PlannedAction) -> dict[str, Any]:
    """Summarize a `PlannedAction`'s arguments for TraceEvent logging."""
    args: dict[str, Any] = {}
    if plan.action == "type_text" and plan.text is not None:
        args["text"] = plan.text if len(plan.text) <= 200 else f"{plan.text[:197]}..."
    elif plan.action == "press" and plan.keys:
        args["keys"] = "+".join(plan.keys)
    elif plan.action == "scroll":
        args["delta_y"] = plan.scroll_delta_y
    elif plan.action == "wait":
        args["seconds"] = plan.wait_seconds
    elif plan.action in ("click", "double_click", "right_click"):
        args["button"] = "right" if plan.action == "right_click" else "left"
        if plan.action == "double_click":
            args["clicks"] = 2
    return args


def format_batch_action(plan: PlannedAction) -> str:
    """Format a compact human-readable label for a batched planned action."""
    if plan.text:
        preview = plan.text if len(plan.text) <= 24 else f"{plan.text[:23]}…"
        return f'{plan.action}: "{preview}"'
    if plan.keys:
        return f"{plan.action}: {'+'.join(plan.keys)}"
    if plan.target_description:
        return f"{plan.action}: {plan.target_description}"
    if plan.scroll_delta_y:
        return f"{plan.action}: Δy {plan.scroll_delta_y}"
    if plan.action == "wait":
        return f"{plan.action}: {plan.wait_seconds:.1f}s"
    return plan.action


async def execute_planned_action(
    primitives: AsyncPrimitives,
    plan: PlannedAction,
    *,
    screenshot: Screenshot | None = None,
    dry_run: bool = False,
) -> ActionResult:
    """Dispatch a single executable `PlannedAction` onto `primitives`."""
    action = plan.action
    planner_pt = plan.planner_point
    hint_box = plan.target_box
    if action == "click":
        target = resolve_plan_target(primitives, plan)
        return await primitives.click(
            target,
            hint=planner_pt,
            hint_box=hint_box,
            screenshot=screenshot,
            dry_run=dry_run,
            record_trace=False,
        )
    if action == "double_click":
        target = resolve_plan_target(primitives, plan)
        return await primitives.double_click(
            target,
            hint=planner_pt,
            hint_box=hint_box,
            screenshot=screenshot,
            dry_run=dry_run,
            record_trace=False,
        )
    if action == "right_click":
        target = resolve_plan_target(primitives, plan)
        return await primitives.right_click(
            target,
            hint=planner_pt,
            hint_box=hint_box,
            screenshot=screenshot,
            dry_run=dry_run,
            record_trace=False,
        )
    if action == "drag":
        start_target = resolve_plan_target(primitives, plan)
        end_target = resolve_secondary_target(primitives, plan)
        return await primitives.drag(
            start_target,
            end_target,
            screenshot=screenshot,
            dry_run=dry_run,
            record_trace=False,
        )
    if action == "scroll":
        scroll_target = resolve_optional_target(primitives, plan)
        return await primitives.scroll(
            plan.scroll_delta_y,
            target=scroll_target,
            hint=planner_pt,
            hint_box=hint_box,
            screenshot=screenshot,
            dry_run=dry_run,
            record_trace=False,
        )
    if action == "type_text":
        if plan.text is None:
            raise VisionError("Planned `type_text` action is missing `text`.")
        type_target = resolve_optional_target(primitives, plan)
        return await primitives.type_text(
            plan.text,
            target=type_target,
            hint=planner_pt,
            hint_box=hint_box,
            screenshot=screenshot,
            clear=plan.clear,
            press_enter=plan.press_enter,
            dry_run=dry_run,
            record_trace=False,
        )
    if action == "press":
        if not plan.keys:
            raise VisionError("Planned `press` action is missing `keys`.")
        return await primitives.press(plan.keys, dry_run=dry_run, record_trace=False)
    if action == "wait":
        return await primitives.wait(plan.wait_seconds, record_trace=False)
    raise VisionError(f"Unsupported executable planned action: {action!r}")
