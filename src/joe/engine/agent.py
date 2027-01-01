"""Stateful async Agent orchestrating history-aware primitives and the dual-model act() loop."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from joe.cache.experience import (
    LocalExperienceStore,
    NoOpExperienceStore,
    distill_experience_steps,
    format_experiences_for_prompt,
)
from joe.core.config import JoeConfig
from joe.core.errors import (
    ActionDeniedError,
    ElevatedWindowError,
    ExpectationFailedError,
    FailSafeTriggeredError,
    GroundingError,
    HumanInterruptError,
    JoeError,
    MaxStepsExceededError,
    VisionError,
)
from joe.core.protocols import (
    ConfirmationHook,
    Driver,
    ExperienceStore,
    Grounder,
    Tracer,
    VisionProvider,
)
from joe.core.types import (
    ActionKind,
    ActionResult,
    BatchInfo,
    ExperienceRecord,
    GroundingResult,
    MouseButton,
    NormalizedPoint,
    PixelPoint,
    PlannedAction,
    Screenshot,
    StepRecord,
    StepTimings,
    TaskResult,
    TokenUsage,
    TraceEvent,
)
from joe.engine._plan_exec import (
    execute_planned_action,
    format_batch_action,
    plan_action_args,
    resolve_optional_target,
    resolve_plan_target,
    resolve_secondary_target,
)
from joe.engine.diff import compare_screenshots
from joe.engine.memory import SlidingWindowMemory
from joe.engine.primitives import AsyncPrimitives, _read_vision_usage
from joe.trace.callsite import CallContext, call_scope, describe_component

TModel = TypeVar("TModel", bound=BaseModel)

_FATAL_AGENT_ERRORS = (
    FailSafeTriggeredError,
    HumanInterruptError,
    ActionDeniedError,
    ElevatedWindowError,
)


@dataclass
class _ActRunState:
    """Mutable per-run state threaded across helper methods of `AsyncAgent.act()`."""

    goal: str
    planner_goal: str
    driver_name: str
    max_steps: int
    max_consecutive_failures: int
    is_dry_run: bool
    expect: str | None
    output_schema: type[BaseModel] | None
    on_step: Callable[[StepRecord], None] | None
    call_ctx: CallContext
    base_prompt_ctx: dict[str, Any]
    start_total: float
    run_steps: list[StepRecord] = field(default_factory=list)
    total_usage: TokenUsage = field(default_factory=TokenUsage)
    consecutive_failures: int = 0
    plan_turn: int = 0
    last_cursor: PixelPoint | None = None

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start_total) * 1000.0


class AsyncAgent:
    """Stateful async GUI agent preserving operation history across calls.

    Unlike stateless module functions, every `agent.click(...)`, `agent.type_text(...)`,
    `agent.press(...)`, `agent.see(...)`, and `agent.act(...)` records its outcome into
    `SlidingWindowMemory` so subsequent calls have full context of prior actions and results.
    """

    def __init__(
        self,
        driver: Driver,
        *,
        grounder: Grounder | None = None,
        vision: VisionProvider | None = None,
        tracer: Tracer | None = None,
        confirmation_hook: ConfirmationHook | None = None,
        config: JoeConfig | None = None,
        memory: SlidingWindowMemory | None = None,
        experience_store: ExperienceStore | None = None,
    ) -> None:
        self._config = config or JoeConfig()
        self._primitives = AsyncPrimitives(
            driver=driver,
            grounder=grounder,
            vision=vision,
            tracer=tracer,
            confirmation_hook=confirmation_hook,
            config=self._config,
        )
        self._memory = memory or SlidingWindowMemory(
            max_recent_screenshots=self._config.max_recent_screenshots
        )
        if experience_store is not None:
            self._experience_store: ExperienceStore = experience_store
        elif self._config.experience_dir is not None:
            self._experience_store = LocalExperienceStore(self._config.experience_dir)
        else:
            self._experience_store = NoOpExperienceStore()

    @property
    def experience_store(self) -> ExperienceStore:
        return self._experience_store

    @property
    def primitives(self) -> AsyncPrimitives:
        return self._primitives

    @property
    def memory(self) -> SlidingWindowMemory:
        return self._memory

    @property
    def history(self) -> tuple[StepRecord, ...]:
        """Return all recorded steps executed by this agent."""
        return self._memory.steps

    def reset_history(self) -> None:
        """Clear accumulated step history and recent screenshots."""
        self._memory.clear()

    def _record_direct_step(
        self,
        result: ActionResult,
        *,
        screenshot: Screenshot | None = None,
        plan: PlannedAction | None = None,
        verified: bool | None = None,
        verification_reason: str | None = None,
        usage: TokenUsage | None = None,
        timings: StepTimings | None = None,
    ) -> StepRecord:
        record = StepRecord(
            step_index=self._memory.next_step_index,
            plan=plan,
            result=result,
            verified=verified,
            verification_reason=verification_reason,
            usage=usage,
            timings=timings,
        )
        self._memory.record(record, screenshot=screenshot)
        return record

    # -----------------------------------------------------------------------
    # History-aware primitive wrappers
    # -----------------------------------------------------------------------

    async def screenshot(self) -> Screenshot:
        return await self._primitives.screenshot()

    async def ground(
        self,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
        screenshot: Screenshot | None = None,
    ) -> GroundingResult:
        with call_scope("agent.ground", call_args={"target": target}):
            return await self._primitives.ground(target, hint=hint, screenshot=screenshot)

    async def click(
        self,
        target: str | NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        hint: NormalizedPoint | None = None,
        verify_change: bool = False,
    ) -> ActionResult:
        with call_scope("agent.click", call_args={"button": button, "clicks": clicks}):
            res = await self._primitives.click(
                target,
                button=button,
                clicks=clicks,
                hint=hint,
                verify_change=verify_change,
            )
        self._record_direct_step(res)
        return res

    async def double_click(
        self,
        target: str | NormalizedPoint,
        *,
        hint: NormalizedPoint | None = None,
        verify_change: bool = False,
    ) -> ActionResult:
        with call_scope("agent.double_click"):
            res = await self._primitives.double_click(
                target, hint=hint, verify_change=verify_change
            )
        self._record_direct_step(res)
        return res

    async def right_click(
        self,
        target: str | NormalizedPoint,
        *,
        hint: NormalizedPoint | None = None,
        verify_change: bool = False,
    ) -> ActionResult:
        with call_scope("agent.right_click"):
            res = await self._primitives.right_click(
                target, hint=hint, verify_change=verify_change
            )
        self._record_direct_step(res)
        return res

    async def drag(
        self,
        start: str | NormalizedPoint,
        end: str | NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> ActionResult:
        with call_scope("agent.drag", call_args={"button": button, "duration_s": duration_s}):
            res = await self._primitives.drag(start, end, button=button, duration_s=duration_s)
        self._record_direct_step(res)
        return res

    async def scroll(
        self,
        delta_y: int,
        *,
        target: str | NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> ActionResult:
        with call_scope("agent.scroll", call_args={"delta_y": delta_y, "delta_x": delta_x}):
            res = await self._primitives.scroll(delta_y, target=target, delta_x=delta_x)
        self._record_direct_step(res)
        return res

    async def type_text(
        self,
        text: str,
        *,
        target: str | NormalizedPoint | None = None,
        paste: bool = False,
        clear: bool = False,
        press_enter: bool = False,
        interval_s: float = 0.0,
    ) -> ActionResult:
        with call_scope(
            "agent.type_text",
            call_args={
                "text": text,
                "paste": paste,
                **({"clear": True} if clear else {}),
                **({"press_enter": True} if press_enter else {}),
            },
        ):
            res = await self._primitives.type_text(
                text,
                target=target,
                paste=paste,
                clear=clear,
                press_enter=press_enter,
                interval_s=interval_s,
            )
        self._record_direct_step(res)
        return res

    async def press(self, keys: str | Sequence[str]) -> ActionResult:
        with call_scope("agent.press"):
            res = await self._primitives.press(keys)
        self._record_direct_step(res)
        return res

    async def hold_key(self, key: str, duration_s: float = 0.5) -> ActionResult:
        with call_scope("agent.hold_key", call_args={"key": key, "duration_s": duration_s}):
            res = await self._primitives.hold_key(key, duration_s)
        self._record_direct_step(res)
        return res

    async def wait(self, seconds: float) -> ActionResult:
        with call_scope("agent.wait", call_args={"seconds": seconds}):
            res = await self._primitives.wait(seconds)
        self._record_direct_step(res)
        return res

    async def see(
        self,
        condition: str,
        *,
        screenshot: Screenshot | None = None,
    ) -> bool:
        with call_scope("agent.see", call_args={"condition": condition}):
            shot = screenshot or await self._primitives.screenshot()
            satisfied = await self._primitives.see(condition, screenshot=shot)
        self._record_direct_step(
            ActionResult(kind="see", succeeded=satisfied, target=condition),
            screenshot=shot,
        )
        return satisfied

    async def extract(
        self,
        prompt: str,
        *,
        schema: type[TModel],
        screenshot: Screenshot | None = None,
    ) -> TModel:
        with call_scope("agent.extract", call_args={"prompt": prompt, "schema": schema.__name__}):
            shot = screenshot or await self._primitives.screenshot()
            data = await self._primitives.extract(prompt, schema=schema, screenshot=shot)
        self._record_direct_step(
            ActionResult(
                kind="extract",
                succeeded=True,
                target=prompt,
                details={"schema": schema.__name__},
            ),
            screenshot=shot,
        )
        return data

    async def expect(
        self,
        condition: str,
        *,
        screenshot: Screenshot | None = None,
    ) -> None:
        with call_scope("agent.expect", call_args={"condition": condition}):
            shot = screenshot or await self._primitives.screenshot()
            try:
                await self._primitives.expect(condition, screenshot=shot)
            except JoeError as exc:
                self._record_direct_step(
                    ActionResult(
                        kind="expect", succeeded=False, target=condition, error=str(exc)
                    ),
                    screenshot=shot,
                )
                raise
        self._record_direct_step(
            ActionResult(kind="expect", succeeded=True, target=condition),
            screenshot=shot,
        )

    async def wait_for(
        self,
        condition: str,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float | None = None,
    ) -> None:
        with call_scope("agent.wait_for", call_args={"condition": condition}):
            try:
                await self._primitives.wait_for(
                    condition,
                    timeout_s=timeout_s,
                    poll_interval_s=poll_interval_s,
                )
            except JoeError as exc:
                self._record_direct_step(
                    ActionResult(
                        kind="wait_for", succeeded=False, target=condition, error=str(exc)
                    )
                )
                raise
        self._record_direct_step(
            ActionResult(kind="wait_for", succeeded=True, target=condition)
        )

    # -----------------------------------------------------------------------
    # Autonomous dual-model act() loop & stage helpers
    # -----------------------------------------------------------------------

    async def _check_human_interrupt(self, last_cursor: PixelPoint | None) -> None:
        """Abort immediately if the user pressed Escape or manually took over the mouse."""
        driver = self._primitives.driver
        driver_cfg = self._config.driver

        if driver_cfg.abort_on_esc:
            esc_fn = getattr(driver, "is_escape_pressed", None)
            if callable(esc_fn) and bool(esc_fn()):
                raise HumanInterruptError("Automation aborted: global Escape key pressed.")

        if (
            driver_cfg.detect_human_takeover
            and last_cursor is not None
            and getattr(driver, "supports_cursor_takeover", True)
        ):
            cur = await driver.cursor_position()
            dist = math.hypot(cur.x - last_cursor.x, cur.y - last_cursor.y)
            if dist >= driver_cfg.takeover_threshold_px:
                raise HumanInterruptError(
                    f"Automation aborted: human mouse takeover detected "
                    f"(cursor moved {dist:.0f}px from ({last_cursor.x}, {last_cursor.y}) "
                    f"to ({cur.x}, {cur.y}))."
                )

    async def _execute_plan(
        self,
        plan: PlannedAction,
        *,
        screenshot: Screenshot | None = None,
        dry_run: bool = False,
    ) -> ActionResult:
        return await execute_planned_action(
            self._primitives, plan, screenshot=screenshot, dry_run=dry_run
        )

    def _resolve_plan_target(self, plan: PlannedAction) -> str | NormalizedPoint:
        return resolve_plan_target(self._primitives, plan)

    def _resolve_secondary_target(self, plan: PlannedAction) -> str | NormalizedPoint:
        return resolve_secondary_target(self._primitives, plan)

    def _resolve_optional_target(self, plan: PlannedAction) -> str | NormalizedPoint | None:
        return resolve_optional_target(self._primitives, plan)

    @staticmethod
    def _plan_action_args(plan: PlannedAction) -> dict[str, Any]:
        return plan_action_args(plan)

    @staticmethod
    def _format_batch_action(plan: PlannedAction) -> str:
        return format_batch_action(plan)

    def _step_prompt_context(self, base: dict[str, Any]) -> dict[str, Any]:
        return {
            **base,
            "history_steps": len(self._memory.steps),
            "recent_screenshots": len(self._memory.recent_screenshots),
        }

    async def _verify_execution(
        self,
        *,
        vision: VisionProvider,
        plan: PlannedAction,
        result: ActionResult,
        before: Screenshot,
        after: Screenshot,
    ) -> tuple[bool | None, str | None, bool, float, TokenUsage | None]:
        diff = compare_screenshots(before, after, focus_point=result.point)
        policy = self._config.verification_policy

        await self._primitives.invalidate_cached_if_stale(
            target=result.target,
            source=result.grounding_source,
            screen_changed=diff.changed,
        )

        if policy == "never" or plan.action == "wait":
            return None, None, diff.changed, diff.changed_ratio, None

        if policy == "always":
            if plan.expected_outcome:
                ok, reason = await vision.verify_step(plan.expected_outcome, before, after)
                return ok, reason, diff.changed, diff.changed_ratio, _read_vision_usage(vision)
            msg = "Screen changed" if diff.changed else "No screen change"
            return diff.changed, msg, diff.changed, diff.changed_ratio, None

        if diff.changed:
            return (
                True,
                f"Screen changed ({diff.changed_ratio:.2%})",
                True,
                diff.changed_ratio,
                None,
            )

        if plan.expected_outcome:
            ok, reason = await vision.verify_step(plan.expected_outcome, before, after)
            return ok, reason, False, diff.changed_ratio, _read_vision_usage(vision)

        return (
            False,
            "No visible screen change detected after action",
            False,
            diff.changed_ratio,
            None,
        )

    async def _record_step_failure(
        self,
        *,
        plan: PlannedAction,
        before: Screenshot,
        error: Exception,
        plan_ms: float,
        step_usage: TokenUsage | None,
        total_ms: float,
        call_ctx: CallContext,
        prompt_context: dict[str, Any],
        batch: BatchInfo | None = None,
    ) -> StepRecord:
        failed_kind: ActionKind = (
            "wait" if plan.action == "finish" or plan.action == "fail" else plan.action
        )
        timings = StepTimings(plan_ms=plan_ms, total_ms=total_ms)
        failed_result = ActionResult(
            kind=failed_kind,
            succeeded=False,
            target=plan.target_description,
            planner_point=plan.planner_point,
            error=str(error),
        )
        record = self._record_direct_step(
            failed_result,
            screenshot=before,
            plan=plan,
            verified=False,
            verification_reason=str(error),
            usage=step_usage,
            timings=timings,
        )
        await self._primitives.tracer.record(
            TraceEvent(
                step=record.step_index,
                kind=failed_kind,
                invocation_id=call_ctx.invocation_id,
                api=call_ctx.api,
                goal=call_ctx.goal,
                action_args=self._plan_action_args(plan),
                source=call_ctx.source,
                batch=batch,
                target=plan.target_description,
                planner_point=plan.planner_point,
                box=plan.target_box,
                succeeded=False,
                latency_ms=total_ms,
                timings=timings,
                usage=step_usage,
                reasoning=plan.reasoning,
                reflection=plan.reflection,
                expected_outcome=plan.expected_outcome,
                verified=False,
                verification_reason=str(error),
                error=str(error),
                prompt_context=prompt_context,
            ),
            screenshot=before,
        )
        return record

    async def _handle_finish(
        self,
        state: _ActRunState,
        *,
        vision: VisionProvider,
        plan: PlannedAction,
        before: Screenshot,
        plan_ms: float,
        plan_usage: TokenUsage | None,
        step_start: float,
        step_prompt_ctx: dict[str, Any],
    ) -> TaskResult:
        summary = plan.final_answer or plan.reasoning
        step_total_ms = (time.perf_counter() - step_start) * 1000.0
        finish_step = self._memory.next_step_index
        await self._primitives.tracer.record(
            TraceEvent(
                step=finish_step,
                kind="finish",
                invocation_id=state.call_ctx.invocation_id,
                api=state.call_ctx.api,
                goal=state.goal,
                action_args={"max_steps": state.max_steps},
                source=state.call_ctx.source,
                target=state.goal,
                succeeded=True,
                latency_ms=step_total_ms,
                timings=StepTimings(plan_ms=plan_ms, total_ms=step_total_ms),
                usage=plan_usage,
                reasoning=summary,
                prompt_context=step_prompt_ctx,
            ),
            screenshot=before,
        )
        extracted_output: Any = None
        if state.expect is not None and not state.is_dry_run:
            await self.expect(state.expect, screenshot=before)
        if state.output_schema is not None and not state.is_dry_run:
            extract_start = time.perf_counter()
            extracted_output = await vision.extract(before, state.goal, state.output_schema)
            extract_ms = (time.perf_counter() - extract_start) * 1000.0
            extract_usage = _read_vision_usage(vision)
            if extract_usage is not None:
                state.total_usage = state.total_usage + extract_usage
            await self._primitives.tracer.record(
                TraceEvent(
                    step=finish_step + 1,
                    kind="extract",
                    invocation_id=state.call_ctx.invocation_id,
                    api=state.call_ctx.api,
                    goal=state.goal,
                    action_args={"prompt": state.goal, "schema": state.output_schema.__name__},
                    source=state.call_ctx.source,
                    target=state.goal,
                    succeeded=True,
                    latency_ms=extract_ms,
                    timings=StepTimings(total_ms=extract_ms),
                    usage=extract_usage,
                    reasoning=extracted_output.model_dump_json(),
                    prompt_context=step_prompt_ctx,
                    metadata={"schema": state.output_schema.__name__},
                ),
                screenshot=before,
            )

        task_result = TaskResult(
            goal=state.goal,
            succeeded=True,
            summary=summary,
            steps=state.run_steps,
            output=extracted_output,
            total_latency_ms=state.elapsed_ms(),
            total_usage=state.total_usage,
        )
        if not state.is_dry_run and state.run_steps:
            distilled = distill_experience_steps(state.run_steps)
            if distilled:
                await self._experience_store.store(
                    ExperienceRecord(
                        goal=state.goal,
                        driver_name=state.driver_name,
                        steps=distilled,
                        summary=summary,
                    )
                )
        flush_fn = getattr(self._primitives.tracer, "flush", None)
        if callable(flush_fn):
            await flush_fn()
        return task_result

    async def _handle_fail(
        self,
        state: _ActRunState,
        *,
        plan: PlannedAction,
        before: Screenshot,
        plan_ms: float,
        plan_usage: TokenUsage | None,
        step_start: float,
        step_prompt_ctx: dict[str, Any],
    ) -> TaskResult:
        step_total_ms = (time.perf_counter() - step_start) * 1000.0
        await self._primitives.tracer.record(
            TraceEvent(
                step=self._memory.next_step_index,
                kind="fail",
                invocation_id=state.call_ctx.invocation_id,
                api=state.call_ctx.api,
                goal=state.goal,
                action_args={"max_steps": state.max_steps},
                source=state.call_ctx.source,
                target=state.goal,
                succeeded=False,
                latency_ms=step_total_ms,
                timings=StepTimings(plan_ms=plan_ms, total_ms=step_total_ms),
                usage=plan_usage,
                reasoning=plan.reasoning,
                error=plan.reasoning,
                prompt_context=step_prompt_ctx,
            ),
            screenshot=before,
        )
        if state.expect is not None and not state.is_dry_run:
            raise ExpectationFailedError(
                f"Task {state.goal!r} failed before verifying expectation {state.expect!r}: "
                f"{plan.reasoning}"
            )
        return TaskResult(
            goal=state.goal,
            succeeded=False,
            summary=plan.reasoning,
            steps=state.run_steps,
            total_latency_ms=state.elapsed_ms(),
            total_usage=state.total_usage,
        )

    async def _verify_batch_step(
        self,
        *,
        is_dry_run: bool,
        is_last_in_batch: bool,
        vision: VisionProvider,
        sub_plan: PlannedAction,
        exec_result: ActionResult,
        sub_before: Screenshot,
    ) -> tuple[Screenshot, bool | None, str | None, bool, float, TokenUsage | None]:
        if is_dry_run:
            return (
                sub_before,
                True,
                "Dry run (action simulated, not injected)",
                False,
                0.0,
                None,
            )
        after = await self._primitives.screenshot()
        if not is_last_in_batch:
            diff = compare_screenshots(sub_before, after, focus_point=exec_result.point)
            await self._primitives.invalidate_cached_if_stale(
                target=exec_result.target,
                source=exec_result.grounding_source,
                screen_changed=diff.changed,
            )
            verified: bool | None = True if diff.changed else None
            batch_reason: str | None = (
                f"Screen changed ({diff.changed_ratio:.2%})"
                if diff.changed
                else "Batched intermediate step"
            )
            return after, verified, batch_reason, diff.changed, diff.changed_ratio, None

        verified, reason, screen_changed, diff_ratio, verify_usage = await self._verify_execution(
            vision=vision,
            plan=sub_plan,
            result=exec_result,
            before=sub_before,
            after=after,
        )
        return after, verified, reason, screen_changed, diff_ratio, verify_usage

    async def _record_executed_step(
        self,
        state: _ActRunState,
        *,
        sub_plan: PlannedAction,
        exec_result: ActionResult,
        sub_before: Screenshot,
        after: Screenshot,
        sub_plan_ms: float,
        verify_ms: float,
        step_total_ms: float,
        step_usage: TokenUsage | None,
        verified: bool | None,
        reason: str | None,
        screen_changed: bool,
        diff_ratio: float,
        sub_prompt_ctx: dict[str, Any],
        step_batch: BatchInfo | None,
    ) -> None:
        ground_ms = exec_result.ground_ms
        timings = StepTimings(
            plan_ms=sub_plan_ms,
            ground_ms=ground_ms,
            act_ms=max(0.0, exec_result.latency_ms - ground_ms),
            verify_ms=verify_ms,
            total_ms=step_total_ms,
        )
        enriched_result = exec_result.model_copy(
            update={
                "screen_changed": screen_changed,
                "target": exec_result.target or sub_plan.target_description,
                "planner_point": exec_result.planner_point or sub_plan.planner_point,
            }
        )
        record = self._record_direct_step(
            enriched_result,
            screenshot=sub_before,
            plan=sub_plan,
            verified=verified,
            verification_reason=reason,
            usage=step_usage,
            timings=timings,
        )
        state.run_steps.append(record)
        if state.on_step is not None:
            state.on_step(record)

        raw_grounder_text = exec_result.details.get("grounder_raw_text")
        if isinstance(raw_grounder_text, str):
            sub_prompt_ctx["grounder_raw_text"] = raw_grounder_text

        await self._primitives.tracer.record(
            TraceEvent(
                step=record.step_index,
                kind=enriched_result.kind,
                invocation_id=state.call_ctx.invocation_id,
                api=state.call_ctx.api,
                goal=state.goal,
                action_args=self._plan_action_args(sub_plan),
                source=state.call_ctx.source,
                batch=step_batch,
                target=enriched_result.target,
                point=enriched_result.point,
                planner_point=enriched_result.planner_point,
                planner_grounder_delta_px=enriched_result.planner_grounder_delta_px,
                box=sub_plan.target_box,
                grounding_source=enriched_result.grounding_source,
                succeeded=enriched_result.succeeded,
                latency_ms=step_total_ms,
                timings=timings,
                usage=step_usage,
                diff_ratio=diff_ratio,
                reasoning=sub_plan.reasoning,
                reflection=sub_plan.reflection,
                expected_outcome=sub_plan.expected_outcome,
                verified=verified,
                verification_reason=reason,
                prompt_context=sub_prompt_ctx,
                metadata={"screen_changed": screen_changed, **enriched_result.details},
            ),
            screenshot=sub_before,
            after_screenshot=after,
        )

    async def _pre_resolve_batch_targets(
        self,
        batch_plans: list[PlannedAction],
        screenshot: Screenshot,
    ) -> dict[tuple[str, NormalizedPoint | None], GroundingResult]:
        """Batch-ground all natural-language targets in `batch_plans` on `screenshot` at once."""
        grounder = self._primitives.grounder
        if grounder is None or len(batch_plans) <= 1:
            return {}
        batch_fn = getattr(grounder, "locate_batch", None)
        if not callable(batch_fn):
            return {}

        queries: list[tuple[str, NormalizedPoint | None]] = []
        seen: set[tuple[str, NormalizedPoint | None]] = set()
        for sub_plan in batch_plans:
            if sub_plan.action in ("press", "wait", "finish", "fail"):
                continue
            if sub_plan.target_description:
                key = (sub_plan.target_description, sub_plan.planner_point)
                if key not in seen:
                    seen.add(key)
                    queries.append(key)
            if sub_plan.action == "drag" and sub_plan.secondary_target_description:
                sec_key = (sub_plan.secondary_target_description, None)
                if sec_key not in seen:
                    seen.add(sec_key)
                    queries.append(sec_key)

        if len(queries) <= 1:
            return {}
        targets = [q[0] for q in queries]
        hints = [q[1] for q in queries]
        try:
            results: list[GroundingResult] = await batch_fn(screenshot, targets, hints=hints)
        except Exception:
            return {}
        if len(results) != len(queries):
            return {}
        return dict(zip(queries, results, strict=True))

    async def _execute_batch_turn(
        self,
        state: _ActRunState,
        *,
        vision: VisionProvider,
        plan: PlannedAction,
        before: Screenshot,
        plan_ms: float,
        plan_usage: TokenUsage | None,
        step_start: float,
        step_prompt_ctx: dict[str, Any],
    ) -> TaskResult | None:
        remaining_budget = max(1, state.max_steps - len(state.run_steps))
        batch_plans: list[PlannedAction] = [plan]
        for sub in plan.follow_up_actions[: min(4, remaining_budget - 1)]:
            batch_plans.append(sub.to_planned_action(reasoning=plan.reasoning))

        is_batch = len(batch_plans) > 1
        batch_id = f"{state.call_ctx.invocation_id}:p{state.plan_turn}" if is_batch else None
        batch_labels = [self._format_batch_action(p) for p in batch_plans] if is_batch else []

        pre_resolved = await self._pre_resolve_batch_targets(batch_plans, before)
        prev_after: Screenshot | None = None
        with self._primitives.batch_grounding_results(before, pre_resolved):
            for batch_idx, sub_plan in enumerate(batch_plans):
                is_last_in_batch = batch_idx == len(batch_plans) - 1
                step_batch = (
                    BatchInfo(
                        id=batch_id,
                        index=batch_idx,
                        size=len(batch_plans),
                        planned_actions=batch_labels,
                    )
                    if batch_id is not None
                    else None
                )
                if batch_idx == 0:
                    sub_step_start = step_start
                    sub_before = before
                    sub_plan_ms = plan_ms
                    sub_plan_usage = plan_usage
                    sub_prompt_ctx = step_prompt_ctx
                else:
                    await self._check_human_interrupt(state.last_cursor)
                    sub_step_start = time.perf_counter()
                    sub_before = (
                        prev_after
                        if prev_after is not None
                        else await self._primitives.screenshot()
                    )
                    sub_plan_ms = 0.0
                    sub_plan_usage = None
                    sub_prompt_ctx = self._step_prompt_context(state.base_prompt_ctx)

                try:
                    # All actions in a batch are planned against static controls on the same
                    # initial `before` frame. Grounding against `before` lets Screenshot JPEG
                    # caching and Molmo KV-prefix/batch caching hit across follow-up actions,
                    # while `sub_before` tracks the live frame for per-step diff verification.
                    exec_result = await self._execute_plan(
                        sub_plan, screenshot=before, dry_run=state.is_dry_run
                    )
                except _FATAL_AGENT_ERRORS:
                    raise
                except (GroundingError, VisionError, JoeError) as exc:
                    state.consecutive_failures += 1
                    state.run_steps.append(
                        await self._record_step_failure(
                            plan=sub_plan,
                            before=sub_before,
                            error=exc,
                            plan_ms=sub_plan_ms,
                            step_usage=sub_plan_usage,
                            total_ms=(time.perf_counter() - sub_step_start) * 1000.0,
                            call_ctx=state.call_ctx,
                            prompt_context=sub_prompt_ctx,
                            batch=step_batch,
                        )
                    )
                    if state.consecutive_failures >= state.max_consecutive_failures:
                        return TaskResult(
                            goal=state.goal,
                            succeeded=False,
                            summary=(
                                f"Aborted after {state.consecutive_failures} consecutive step "
                                f"failures. Last error: {exc}"
                            ),
                            steps=state.run_steps,
                            total_latency_ms=state.elapsed_ms(),
                            total_usage=state.total_usage,
                        )
                    break

                state.consecutive_failures = 0
                if not state.is_dry_run and getattr(
                    self._primitives.driver, "supports_cursor_takeover", True
                ):
                    state.last_cursor = await self._primitives.driver.cursor_position()

                verify_start = time.perf_counter()
                (
                    after,
                    verified,
                    reason,
                    screen_changed,
                    diff_ratio,
                    verify_usage,
                ) = await self._verify_batch_step(
                    is_dry_run=state.is_dry_run,
                    is_last_in_batch=is_last_in_batch,
                    vision=vision,
                    sub_plan=sub_plan,
                    exec_result=exec_result,
                    sub_before=sub_before,
                )
                verify_ms = (time.perf_counter() - verify_start) * 1000.0
                prev_after = after

                step_usage = sub_plan_usage
                if verify_usage is not None:
                    state.total_usage = state.total_usage + verify_usage
                    step_usage = (
                        (step_usage + verify_usage) if step_usage is not None else verify_usage
                    )

                step_total_ms = (time.perf_counter() - sub_step_start) * 1000.0
                await self._record_executed_step(
                    state,
                    sub_plan=sub_plan,
                    exec_result=exec_result,
                    sub_before=sub_before,
                    after=after,
                    sub_plan_ms=sub_plan_ms,
                    verify_ms=verify_ms,
                    step_total_ms=step_total_ms,
                    step_usage=step_usage,
                    verified=verified,
                    reason=reason,
                    screen_changed=screen_changed,
                    diff_ratio=diff_ratio,
                    sub_prompt_ctx=sub_prompt_ctx,
                    step_batch=step_batch,
                )

        return None

    def _start_speculative_prefetch(self, screenshot: Screenshot) -> asyncio.Task[None] | None:
        if not self._config.speculative_prefetch or self._primitives.grounder is None:
            return None
        prefetch_fn = getattr(self._primitives.grounder, "prefetch", None)
        if not callable(prefetch_fn):
            return None

        async def _run() -> None:
            with contextlib.suppress(Exception):
                await prefetch_fn(screenshot)

        return asyncio.create_task(_run())

    @staticmethod
    async def _finish_prefetch(
        task: asyncio.Task[None] | None,
        *,
        cancel: bool,
    ) -> None:
        if task is None:
            return
        if cancel and not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def act(
        self,
        goal: str,
        *,
        max_steps: int = 15,
        max_consecutive_failures: int = 3,
        raise_on_max_steps: bool = False,
        dry_run: bool | None = None,
        expect: str | None = None,
        output_schema: type[BaseModel] | None = None,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> TaskResult:
        """Autonomously execute `goal` via Observe -> Plan -> Ground -> Act -> Verify loop.

        Supports both:
        - Dual-model mode (`grounder` configured): Planner outputs semantic description + box;
          Grounder resolves exact coordinates and Trace records Planner-vs-Grounder drift.
        - Single-model mode (`grounder=None`): uses Planner's own `target_box`/`coarse_point`.
        - Dry-run mode (`dry_run=True` or `config.dry_run=True`): runs Planner + Grounder + Trace
          without injecting real mouse/keyboard/touch events.
        """
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if self._primitives.vision is None:
            raise VisionError(
                "`agent.act()` requires a VisionProvider (e.g. PydanticAIVisionProvider)."
            )
        vision = self._primitives.vision
        is_dry_run = self._config.dry_run if dry_run is None else dry_run
        driver_name = type(self._primitives.driver).__name__
        past_experiences = await self._experience_store.retrieve(
            goal, limit=2, driver_name=driver_name
        )
        exp_hint = format_experiences_for_prompt(past_experiences)
        planner_goal = f"{goal}\n\n{exp_hint}" if exp_hint else goal

        base_prompt_ctx: dict[str, Any] = {
            "mode": "dual-model" if self._primitives.grounder is not None else "single-model",
            "vision_model": describe_component(vision),
            "grounder": describe_component(self._primitives.grounder),
            "max_steps": max_steps,
            "experience_hits": len(past_experiences),
            **({"dry_run": True} if is_dry_run else {}),
        }

        with call_scope(
            "agent.act",
            goal=goal,
            call_args={"max_steps": max_steps, **({"dry_run": True} if is_dry_run else {})},
        ) as call_ctx:
            state = _ActRunState(
                goal=goal,
                planner_goal=planner_goal,
                driver_name=driver_name,
                max_steps=max_steps,
                max_consecutive_failures=max_consecutive_failures,
                is_dry_run=is_dry_run,
                expect=expect,
                output_schema=output_schema,
                on_step=on_step,
                call_ctx=call_ctx,
                base_prompt_ctx=base_prompt_ctx,
                start_total=time.perf_counter(),
            )

            while len(state.run_steps) < max_steps:
                await self._check_human_interrupt(state.last_cursor)
                state.plan_turn += 1
                step_start = time.perf_counter()
                before = await self._primitives.screenshot()
                step_prompt_ctx = self._step_prompt_context(base_prompt_ctx)

                prefetch_task = self._start_speculative_prefetch(before)
                plan_start = time.perf_counter()
                try:
                    plan = await vision.plan_step(
                        planner_goal,
                        before,
                        self._memory.steps,
                        self._memory.recent_screenshots,
                    )
                except BaseException:
                    await self._finish_prefetch(prefetch_task, cancel=True)
                    raise
                plan_ms = (time.perf_counter() - plan_start) * 1000.0
                plan_usage = plan.usage or _read_vision_usage(vision)
                if plan_usage is not None:
                    state.total_usage = state.total_usage + plan_usage

                if plan.action == "finish":
                    await self._finish_prefetch(prefetch_task, cancel=True)
                    return await self._handle_finish(
                        state,
                        vision=vision,
                        plan=plan,
                        before=before,
                        plan_ms=plan_ms,
                        plan_usage=plan_usage,
                        step_start=step_start,
                        step_prompt_ctx=step_prompt_ctx,
                    )
                if plan.action == "fail":
                    await self._finish_prefetch(prefetch_task, cancel=True)
                    return await self._handle_fail(
                        state,
                        plan=plan,
                        before=before,
                        plan_ms=plan_ms,
                        plan_usage=plan_usage,
                        step_start=step_start,
                        step_prompt_ctx=step_prompt_ctx,
                    )

                needs_grounding = plan.action not in ("press", "wait") or any(
                    sub.action not in ("press", "wait") for sub in plan.follow_up_actions
                )
                await self._finish_prefetch(prefetch_task, cancel=not needs_grounding)

                aborted = await self._execute_batch_turn(
                    state,
                    vision=vision,
                    plan=plan,
                    before=before,
                    plan_ms=plan_ms,
                    plan_usage=plan_usage,
                    step_start=step_start,
                    step_prompt_ctx=step_prompt_ctx,
                )
                if aborted is not None:
                    return aborted

            total_ms = state.elapsed_ms()
            if raise_on_max_steps:
                raise MaxStepsExceededError(
                    f"Goal {goal!r} did not finish within max_steps={max_steps}."
                )
            if expect is not None and not is_dry_run:
                raise ExpectationFailedError(
                    f"Goal {goal!r} reached max_steps={max_steps} without satisfying "
                    f"expectation {expect!r}."
                )
            return TaskResult(
                goal=goal,
                succeeded=False,
                summary=f"Reached max_steps={max_steps} without completing goal.",
                steps=state.run_steps,
                total_latency_ms=total_ms,
                total_usage=state.total_usage,
            )
