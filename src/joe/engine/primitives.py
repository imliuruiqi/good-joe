"""Async primitive execution engine combining Driver, Grounder, VisionProvider, and Tracer."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Iterator, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel

from joe.core.config import JoeConfig
from joe.core.errors import (
    ActionDeniedError,
    ExpectationFailedError,
    GroundingError,
    VisionError,
)
from joe.core.protocols import ConfirmationHook, Driver, Grounder, Tracer, VisionProvider
from joe.core.types import (
    ActionKind,
    ActionResult,
    GroundingResult,
    GroundingSource,
    MouseButton,
    NormalizedBox,
    NormalizedPoint,
    Screenshot,
    TokenUsage,
    TraceEvent,
)
from joe.engine.diff import compare_screenshots
from joe.engine.grounding_guard import (
    compute_point_delta_px as compute_point_delta_px,
)
from joe.engine.grounding_guard import (
    locate_with_drift_guard,
)
from joe.grounders.cached import CachingGrounder
from joe.trace.callsite import CallContext, call_scope, describe_component
from joe.trace.noop import NoOpTracer

TModel = TypeVar("TModel", bound=BaseModel)


def _read_vision_usage(vision: VisionProvider) -> TokenUsage | None:
    raw = getattr(vision, "last_usage", None)
    return raw if isinstance(raw, TokenUsage) else None


class _PreResolvedGrounder:
    """Short-lived decorator serving pre-batched results for one `Screenshot` frame."""

    def __init__(
        self,
        inner: Grounder,
        screenshot: Screenshot,
        results: dict[tuple[str, NormalizedPoint | None], GroundingResult],
    ) -> None:
        self._inner = inner
        self._screenshot = screenshot
        self._results = results

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        if screenshot is self._screenshot:
            hit = self._results.get((target, hint))
            if hit is not None:
                return hit
        return await self._inner.locate(screenshot, target, hint=hint)

    async def invalidate(self, target: str) -> None:
        inv = getattr(self._inner, "invalidate", None)
        if callable(inv):
            await inv(target)

    async def health_check(self) -> bool:
        probe = getattr(self._inner, "health_check", None)
        if callable(probe):
            return bool(await probe())
        return True

    async def aclose(self) -> None:
        close_fn = getattr(self._inner, "aclose", None)
        if callable(close_fn):
            await close_fn()


def parse_key_chord(keys: str | Sequence[str]) -> list[str]:
    """Normalize either `'ctrl+shift+s'` or `['ctrl', 'shift', 's']` into a key list."""
    if isinstance(keys, str):
        parts = [part.strip() for part in keys.split("+") if part.strip()]
        return parts or [keys.strip()]
    return [k.strip() for k in keys if k.strip()]


class AsyncPrimitives:
    """Async primitive GUI actions and visual perception operations.

    Supports lazy component wiring:
    - Grounder-only workflows (`ground`, `click`, `drag`, `type_text`, `press`) do not require a
      configured `VisionProvider` (avoiding unnecessary GPU/API usage).
    - Vision-only workflows (`see`, `extract`, `expect`, `wait_for`) do not require a `Grounder`.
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
    ) -> None:
        self._driver = driver
        self._grounder = grounder
        self._vision = vision
        self._tracer: Tracer = tracer or NoOpTracer()
        self._confirmation_hook = confirmation_hook
        self._config = config or JoeConfig()
        self._step_counter = 0

    @property
    def driver(self) -> Driver:
        return self._driver

    @property
    def grounder(self) -> Grounder | None:
        return self._grounder

    @contextlib.contextmanager
    def batch_grounding_results(
        self,
        screenshot: Screenshot,
        results: dict[tuple[str, NormalizedPoint | None], GroundingResult],
    ) -> Iterator[None]:
        """Temporarily serve pre-batched grounding results for `screenshot` (drift guard intact)."""
        orig = self._grounder
        if orig is None or not results:
            yield
            return
        self._grounder = _PreResolvedGrounder(orig, screenshot, results)
        try:
            yield
        finally:
            self._grounder = orig

    @property
    def vision(self) -> VisionProvider | None:
        return self._vision

    @property
    def tracer(self) -> Tracer:
        return self._tracer

    @property
    def config(self) -> JoeConfig:
        return self._config

    @property
    def dry_run(self) -> bool:
        return self._config.dry_run

    def _is_dry_run(self, override: bool | None) -> bool:
        return self._config.dry_run if override is None else override

    def _next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _require_grounder(self, action_name: str) -> Grounder:
        if self._grounder is None:
            raise GroundingError(
                f"Action `{action_name}` with a natural-language target requires a Grounder "
                "(e.g. MolmoPointHttpGrounder). Pass `grounder=...` or use a NormalizedPoint."
            )
        return self._grounder

    def _require_vision(self, action_name: str) -> VisionProvider:
        if self._vision is None:
            raise VisionError(
                f"Operation `{action_name}` requires a VisionProvider "
                "(e.g. PydanticAIVisionProvider('openai:gpt-4o-mini'))."
            )
        return self._vision

    async def _confirm_or_raise(
        self,
        kind: ActionKind,
        target: str | None,
        details: dict[str, Any],
    ) -> None:
        if self._confirmation_hook is None:
            return
        allowed = await self._confirmation_hook.confirm(kind, target, details)
        if not allowed:
            raise ActionDeniedError(
                f"ConfirmationHook denied action `{kind}` on target={target!r}."
            )

    async def _record_trace(
        self,
        *,
        step: int,
        kind: str,
        call_ctx: CallContext,
        action_args: dict[str, Any],
        target: str | None = None,
        point: NormalizedPoint | None = None,
        planner_point: NormalizedPoint | None = None,
        planner_grounder_delta_px: float | None = None,
        box: NormalizedBox | None = None,
        grounding_source: GroundingSource | None = None,
        succeeded: bool = True,
        latency_ms: float = 0.0,
        diff_ratio: float | None = None,
        usage: TokenUsage | None = None,
        reasoning: str | None = None,
        error: str | None = None,
        prompt_context: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        screenshot: Screenshot | None = None,
        after_screenshot: Screenshot | None = None,
        include_goal: bool = True,
    ) -> None:
        await self._tracer.record(
            TraceEvent(
                step=step,
                kind=kind,
                invocation_id=call_ctx.invocation_id,
                api=call_ctx.api,
                goal=call_ctx.goal if include_goal else None,
                action_args=action_args,
                source=call_ctx.source,
                target=target,
                point=point,
                planner_point=planner_point,
                planner_grounder_delta_px=planner_grounder_delta_px,
                box=box,
                grounding_source=grounding_source,
                succeeded=succeeded,
                latency_ms=latency_ms,
                diff_ratio=diff_ratio,
                usage=usage,
                reasoning=reasoning,
                error=error,
                prompt_context=prompt_context or {},
                metadata=metadata or {},
            ),
            screenshot=screenshot,
            after_screenshot=after_screenshot,
        )

    async def _resolve_target(
        self,
        target: str | NormalizedPoint,
        *,
        action_name: str,
        screenshot: Screenshot,
        hint: NormalizedPoint | None = None,
        hint_box: NormalizedBox | None = None,
    ) -> tuple[GroundingResult, str | None]:
        if isinstance(target, NormalizedPoint):
            return (
                GroundingResult(point=target, source="direct", latency_ms=0.0),
                None,
            )
        grounder = self._require_grounder(action_name)
        located = await locate_with_drift_guard(
            grounder,
            screenshot,
            target,
            hint=hint,
            hint_box=hint_box,
            max_drift=self._config.max_grounder_drift_ratio,
        )
        return located, target

    async def screenshot(self) -> Screenshot:
        """Capture the current primary display screenshot."""
        return await self._driver.screenshot()

    async def ground(
        self,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
        screenshot: Screenshot | None = None,
    ) -> GroundingResult:
        """Locate a UI element described in natural language without clicking it."""
        with call_scope("joe.ground", call_args={"target": target}) as call_ctx:
            step = self._next_step()
            shot = screenshot or await self._driver.screenshot()
            grounder = self._require_grounder("ground")
            result = await grounder.locate(shot, target, hint=hint)
            await self._record_trace(
                step=step,
                kind="ground",
                call_ctx=call_ctx,
                action_args={"target": target},
                target=target,
                point=result.point,
                box=result.box,
                grounding_source=result.source,
                latency_ms=result.latency_ms,
                prompt_context={
                    "grounder": describe_component(self._grounder),
                    "grounder_raw_text": result.raw_text,
                },
                screenshot=shot,
                include_goal=False,
            )
            return result

    async def invalidate_cached_if_stale(
        self,
        *,
        target: str | None,
        source: str | None,
        screen_changed: bool,
    ) -> None:
        """Invalidate a cached visual patch if a cache-sourced action caused no visual change."""
        if (
            not screen_changed
            and target is not None
            and source == "cache"
            and isinstance(self._grounder, CachingGrounder)
        ):
            await self._grounder.invalidate(target)

    async def click(
        self,
        target: str | NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        hint: NormalizedPoint | None = None,
        hint_box: NormalizedBox | None = None,
        screenshot: Screenshot | None = None,
        verify_change: bool = False,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Locate and click `target` (natural language or `NormalizedPoint`)."""
        is_dry_run = self._is_dry_run(dry_run)
        kind: ActionKind = (
            "right_click"
            if button == "right"
            else "double_click"
            if clicks == 2
            else "click"
        )
        with call_scope(
            f"joe.{kind}",
            call_args={
                "button": button,
                "clicks": clicks,
                "verify_change": verify_change,
                **({"dry_run": True} if is_dry_run else {}),
            },
        ) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step() if record_trace else 0
            before = screenshot or await self._driver.screenshot()
            ground_start = time.perf_counter()
            located, target_desc = await self._resolve_target(
                target,
                action_name=kind,
                screenshot=before,
                hint=hint,
                hint_box=hint_box,
            )
            ground_ms = (
                (time.perf_counter() - ground_start) * 1000.0
                if located.source != "direct"
                else 0.0
            )
            delta_px = (
                compute_point_delta_px(hint, located.point, before)
                if hint is not None and located.source != "direct"
                else None
            )
            await self._confirm_or_raise(
                kind,
                target_desc,
                {
                    "point": located.point.model_dump(),
                    "button": button,
                    "clicks": clicks,
                    "dry_run": is_dry_run,
                },
            )
            if not is_dry_run:
                await self._driver.click(located.point, button=button, clicks=clicks)

            after: Screenshot | None = None
            screen_changed: bool | None = None
            diff_ratio: float | None = None
            if verify_change and not is_dry_run:
                after = await self._driver.screenshot()
                diff = compare_screenshots(before, after, focus_point=located.point)
                screen_changed = diff.changed
                diff_ratio = diff.changed_ratio
                await self.invalidate_cached_if_stale(
                    target=target_desc,
                    source=located.source,
                    screen_changed=screen_changed,
                )

            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind=kind,
                    call_ctx=call_ctx,
                    action_args={"button": button, "clicks": clicks},
                    target=target_desc,
                    point=located.point,
                    planner_point=hint,
                    planner_grounder_delta_px=delta_px,
                    box=located.box,
                    grounding_source=located.source,
                    latency_ms=elapsed_ms,
                    diff_ratio=diff_ratio,
                    prompt_context={
                        "grounder": describe_component(self._grounder),
                        "grounder_raw_text": located.raw_text,
                    },
                    metadata={
                        "button": button,
                        "clicks": clicks,
                        "screen_changed": screen_changed,
                        **({"dry_run": True} if is_dry_run else {}),
                    },
                    screenshot=before,
                    after_screenshot=after,
                )
            return ActionResult(
                kind=kind,
                succeeded=True,
                target=target_desc,
                point=located.point,
                planner_point=hint,
                planner_grounder_delta_px=delta_px,
                grounding_source=located.source,
                screen_changed=screen_changed,
                latency_ms=elapsed_ms,
                ground_ms=ground_ms,
                details={
                    "button": button,
                    "clicks": clicks,
                    **({"dry_run": True} if is_dry_run else {}),
                    **({"grounder_raw_text": located.raw_text} if located.raw_text else {}),
                },
            )

    async def double_click(
        self,
        target: str | NormalizedPoint,
        *,
        hint: NormalizedPoint | None = None,
        hint_box: NormalizedBox | None = None,
        screenshot: Screenshot | None = None,
        verify_change: bool = False,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Double-click `target`."""
        return await self.click(
            target,
            button="left",
            clicks=2,
            hint=hint,
            hint_box=hint_box,
            screenshot=screenshot,
            verify_change=verify_change,
            dry_run=dry_run,
            record_trace=record_trace,
        )

    async def right_click(
        self,
        target: str | NormalizedPoint,
        *,
        hint: NormalizedPoint | None = None,
        hint_box: NormalizedBox | None = None,
        screenshot: Screenshot | None = None,
        verify_change: bool = False,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Right-click `target`."""
        return await self.click(
            target,
            button="right",
            clicks=1,
            hint=hint,
            hint_box=hint_box,
            screenshot=screenshot,
            verify_change=verify_change,
            dry_run=dry_run,
            record_trace=record_trace,
        )

    async def drag(
        self,
        start: str | NormalizedPoint,
        end: str | NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
        screenshot: Screenshot | None = None,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Drag from `start` to `end`."""
        is_dry_run = self._is_dry_run(dry_run)
        with call_scope("joe.drag", call_args={"button": button, "duration_s": duration_s}) as ctx:
            start_t = time.perf_counter()
            step = self._next_step() if record_trace else 0
            before = screenshot or await self._driver.screenshot()
            ground_start = time.perf_counter()
            start_loc, start_desc = await self._resolve_target(
                start, action_name="drag", screenshot=before
            )
            end_loc, end_desc = await self._resolve_target(
                end, action_name="drag", screenshot=before
            )
            ground_ms = (
                (time.perf_counter() - ground_start) * 1000.0
                if (start_loc.source != "direct" or end_loc.source != "direct")
                else 0.0
            )
            target_summary = f"{start_desc or start_loc.point} -> {end_desc or end_loc.point}"

            await self._confirm_or_raise(
                "drag",
                target_summary,
                {
                    "start": start_loc.point.model_dump(),
                    "end": end_loc.point.model_dump(),
                    "dry_run": is_dry_run,
                },
            )
            if not is_dry_run:
                await self._driver.drag(
                    start_loc.point,
                    end_loc.point,
                    button=button,
                    duration_s=duration_s,
                )
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind="drag",
                    call_ctx=ctx,
                    action_args={"button": button, "duration_s": duration_s},
                    target=target_summary,
                    point=end_loc.point,
                    grounding_source=start_loc.source,
                    latency_ms=elapsed_ms,
                    metadata={
                        "start": start_loc.point.model_dump(),
                        "end": end_loc.point.model_dump(),
                        **({"dry_run": True} if is_dry_run else {}),
                    },
                    screenshot=before,
                )
            return ActionResult(
                kind="drag",
                succeeded=True,
                target=target_summary,
                point=end_loc.point,
                grounding_source=start_loc.source,
                latency_ms=elapsed_ms,
                ground_ms=ground_ms,
                details={
                    "button": button,
                    "duration_s": duration_s,
                    **({"dry_run": True} if is_dry_run else {}),
                },
            )

    async def scroll(
        self,
        delta_y: int,
        *,
        target: str | NormalizedPoint | None = None,
        delta_x: int = 0,
        hint: NormalizedPoint | None = None,
        hint_box: NormalizedBox | None = None,
        screenshot: Screenshot | None = None,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Scroll vertically (`delta_y`: positive=up, negative=down) and/or horizontally."""
        is_dry_run = self._is_dry_run(dry_run)
        with call_scope("joe.scroll", call_args={"delta_y": delta_y, "delta_x": delta_x}) as ctx:
            start_t = time.perf_counter()
            step = self._next_step() if record_trace else 0
            before = screenshot or await self._driver.screenshot()
            point: NormalizedPoint | None = None
            target_desc: str | None = None
            source: GroundingSource | None = None
            ground_ms = 0.0
            delta_px: float | None = None
            if target is not None:
                ground_start = time.perf_counter()
                located, target_desc = await self._resolve_target(
                    target, action_name="scroll", screenshot=before, hint=hint, hint_box=hint_box
                )
                ground_ms = (
                    (time.perf_counter() - ground_start) * 1000.0
                    if located.source != "direct"
                    else 0.0
                )
                point = located.point
                source = located.source
                if hint is not None and located.source != "direct":
                    delta_px = compute_point_delta_px(hint, located.point, before)

            await self._confirm_or_raise(
                "scroll",
                target_desc,
                {"delta_y": delta_y, "delta_x": delta_x, "dry_run": is_dry_run},
            )
            if not is_dry_run:
                await self._driver.scroll(delta_y, point=point, delta_x=delta_x)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind="scroll",
                    call_ctx=ctx,
                    action_args={"delta_y": delta_y, "delta_x": delta_x},
                    target=target_desc,
                    point=point,
                    planner_point=hint,
                    planner_grounder_delta_px=delta_px,
                    grounding_source=source,
                    latency_ms=elapsed_ms,
                    metadata={
                        "delta_y": delta_y,
                        "delta_x": delta_x,
                        **({"dry_run": True} if is_dry_run else {}),
                    },
                    screenshot=before,
                )
            return ActionResult(
                kind="scroll",
                succeeded=True,
                target=target_desc,
                point=point,
                planner_point=hint,
                planner_grounder_delta_px=delta_px,
                grounding_source=source,
                latency_ms=elapsed_ms,
                ground_ms=ground_ms,
                details={
                    "delta_y": delta_y,
                    "delta_x": delta_x,
                    **({"dry_run": True} if is_dry_run else {}),
                },
            )

    async def type_text(
        self,
        text: str,
        *,
        target: str | NormalizedPoint | None = None,
        hint: NormalizedPoint | None = None,
        hint_box: NormalizedBox | None = None,
        screenshot: Screenshot | None = None,
        paste: bool = False,
        clear: bool = False,
        press_enter: bool = False,
        interval_s: float = 0.0,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Type Unicode text, optionally focusing `target`, clearing first, or pressing Enter."""
        is_dry_run = self._is_dry_run(dry_run)
        text_preview = text if len(text) <= 200 else f"{text[:197]}..."
        flags: dict[str, Any] = {
            "paste": paste,
            **({"clear": True} if clear else {}),
            **({"press_enter": True} if press_enter else {}),
        }
        with call_scope("joe.type_text", call_args={"text": text_preview, **flags}) as call_ctx:
            start_t = time.perf_counter()
            point: NormalizedPoint | None = None
            planner_point: NormalizedPoint | None = None
            delta_px: float | None = None
            target_desc: str | None = None
            source: GroundingSource | None = None
            ground_ms = 0.0
            grounder_raw_text: str | None = None
            if target is not None:
                click_res = await self.click(
                    target,
                    hint=hint,
                    hint_box=hint_box,
                    screenshot=screenshot,
                    dry_run=is_dry_run,
                    record_trace=record_trace,
                )
                point = click_res.point
                planner_point = click_res.planner_point
                delta_px = click_res.planner_grounder_delta_px
                target_desc = click_res.target
                source = click_res.grounding_source
                ground_ms = click_res.ground_ms
                raw_val = click_res.details.get("grounder_raw_text")
                if isinstance(raw_val, str):
                    grounder_raw_text = raw_val

            step = self._next_step() if record_trace else 0
            await self._confirm_or_raise(
                "type_text",
                target_desc,
                {
                    "text_length": len(text),
                    "paste": paste,
                    "clear": clear,
                    "press_enter": press_enter,
                    "dry_run": is_dry_run,
                },
            )
            if not is_dry_run:
                if clear:
                    await self._driver.press(["ctrl", "a"])
                    await asyncio.sleep(0.03)
                    await self._driver.press(["backspace"])
                    await asyncio.sleep(0.03)
                await self._driver.type_text(text, paste=paste, interval_s=interval_s)
                if press_enter:
                    await asyncio.sleep(0.03)
                    await self._driver.press(["enter"])
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind="type_text",
                    call_ctx=call_ctx,
                    action_args={"text": text_preview, "text_length": len(text), **flags},
                    target=target_desc,
                    point=point,
                    planner_point=planner_point,
                    planner_grounder_delta_px=delta_px,
                    grounding_source=source,
                    latency_ms=elapsed_ms,
                    metadata={
                        "text_length": len(text),
                        **flags,
                        **({"dry_run": True} if is_dry_run else {}),
                    },
                )
            return ActionResult(
                kind="type_text",
                succeeded=True,
                target=target_desc,
                point=point,
                planner_point=planner_point,
                planner_grounder_delta_px=delta_px,
                grounding_source=source,
                latency_ms=elapsed_ms,
                ground_ms=ground_ms,
                details={
                    "text": text_preview,
                    "text_length": len(text),
                    **flags,
                    **({"dry_run": True} if is_dry_run else {}),
                    **({"grounder_raw_text": grounder_raw_text} if grounder_raw_text else {}),
                },
            )

    async def press(
        self,
        keys: str | Sequence[str],
        *,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Press a single key or key chord (e.g. `'ctrl+s'` or `['ctrl', 's']`)."""
        is_dry_run = self._is_dry_run(dry_run)
        chord = parse_key_chord(keys)
        chord_str = "+".join(chord)
        with call_scope("joe.press", call_args={"keys": chord_str}) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step() if record_trace else 0
            await self._confirm_or_raise("press", chord_str, {"keys": chord, "dry_run": is_dry_run})
            if not is_dry_run:
                await self._driver.press(chord)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            meta = {"keys": chord, **({"dry_run": True} if is_dry_run else {})}
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind="press",
                    call_ctx=call_ctx,
                    action_args={"keys": chord_str},
                    target=chord_str,
                    latency_ms=elapsed_ms,
                    metadata=meta,
                )
            return ActionResult(
                kind="press",
                succeeded=True,
                target=chord_str,
                latency_ms=elapsed_ms,
                details=meta,
            )

    async def hold_key(
        self,
        key: str,
        duration_s: float = 0.5,
        *,
        dry_run: bool | None = None,
        record_trace: bool = True,
    ) -> ActionResult:
        """Press and hold a single key for `duration_s` seconds (games / long-press)."""
        is_dry_run = self._is_dry_run(dry_run)
        clean_key = key.strip()
        with call_scope(
            "joe.hold_key",
            call_args={"key": clean_key, "duration_s": duration_s},
        ) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step() if record_trace else 0
            await self._confirm_or_raise(
                "press",
                clean_key,
                {"key": clean_key, "duration_s": duration_s, "dry_run": is_dry_run},
            )
            if not is_dry_run:
                hold_fn = getattr(self._driver, "hold_key", None)
                if callable(hold_fn):
                    await hold_fn(clean_key, duration_s)
                else:
                    await self._driver.press([clean_key])
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            meta = {
                "key": clean_key,
                "duration_s": duration_s,
                **({"dry_run": True} if is_dry_run else {}),
            }
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind="press",
                    call_ctx=call_ctx,
                    action_args={"key": clean_key, "duration_s": duration_s},
                    target=clean_key,
                    latency_ms=elapsed_ms,
                    metadata=meta,
                )
            return ActionResult(
                kind="press",
                succeeded=True,
                target=clean_key,
                latency_ms=elapsed_ms,
                details=meta,
            )

    async def wait(self, seconds: float, *, record_trace: bool = True) -> ActionResult:
        """Wait for `seconds`."""
        with call_scope("joe.wait", call_args={"seconds": seconds}) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step() if record_trace else 0
            await self._driver.wait(seconds)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            if record_trace:
                await self._record_trace(
                    step=step,
                    kind="wait",
                    call_ctx=call_ctx,
                    action_args={"seconds": seconds},
                    latency_ms=elapsed_ms,
                    metadata={"seconds": seconds},
                )
            return ActionResult(
                kind="wait",
                succeeded=True,
                latency_ms=elapsed_ms,
                details={"seconds": seconds},
            )

    async def see(
        self,
        condition: str,
        *,
        screenshot: Screenshot | None = None,
    ) -> bool:
        """Return True if `condition` is visually satisfied on screen."""
        with call_scope("joe.see", call_args={"condition": condition}) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step()
            vision = self._require_vision("see")
            shot = screenshot or await self._driver.screenshot()
            satisfied, reason = await vision.see(shot, condition)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            await self._record_trace(
                step=step,
                kind="see",
                call_ctx=call_ctx,
                action_args={"condition": condition},
                target=condition,
                succeeded=satisfied,
                latency_ms=elapsed_ms,
                usage=_read_vision_usage(vision),
                reasoning=reason,
                prompt_context={"vision_model": describe_component(vision)},
                screenshot=shot,
                include_goal=False,
            )
            return satisfied

    async def extract(
        self,
        prompt: str,
        *,
        schema: type[TModel],
        screenshot: Screenshot | None = None,
    ) -> TModel:
        """Extract structured Pydantic data from the current screenshot."""
        with call_scope(
            "joe.extract", call_args={"prompt": prompt, "schema": schema.__name__}
        ) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step()
            vision = self._require_vision("extract")
            shot = screenshot or await self._driver.screenshot()
            data = await vision.extract(shot, prompt, schema)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            await self._record_trace(
                step=step,
                kind="extract",
                call_ctx=call_ctx,
                action_args={"prompt": prompt, "schema": schema.__name__},
                target=prompt,
                latency_ms=elapsed_ms,
                usage=_read_vision_usage(vision),
                prompt_context={"vision_model": describe_component(vision)},
                metadata={"schema": schema.__name__},
                screenshot=shot,
                include_goal=False,
            )
            return data

    async def expect(
        self,
        condition: str,
        *,
        screenshot: Screenshot | None = None,
    ) -> None:
        """Assert that `condition` is visually true; raise `ExpectationFailedError` otherwise."""
        with call_scope("joe.expect", call_args={"condition": condition}) as call_ctx:
            start_t = time.perf_counter()
            step = self._next_step()
            vision = self._require_vision("expect")
            shot = screenshot or await self._driver.screenshot()
            satisfied, reason = await vision.see(shot, condition)
            elapsed_ms = (time.perf_counter() - start_t) * 1000.0
            await self._record_trace(
                step=step,
                kind="expect",
                call_ctx=call_ctx,
                action_args={"condition": condition},
                target=condition,
                succeeded=satisfied,
                latency_ms=elapsed_ms,
                usage=_read_vision_usage(vision),
                reasoning=reason,
                error=None if satisfied else reason,
                prompt_context={"vision_model": describe_component(vision)},
                screenshot=shot,
                include_goal=False,
            )
            if not satisfied:
                raise ExpectationFailedError(f"Expectation failed for {condition!r}: {reason}")

    async def wait_for(
        self,
        condition: str,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float | None = None,
    ) -> None:
        """Poll `see(condition)` until satisfied or raise `ExpectationFailedError` on timeout."""
        resolved_timeout = (
            timeout_s if timeout_s is not None else self._config.default_wait_timeout_s
        )
        resolved_interval = (
            poll_interval_s if poll_interval_s is not None else self._config.default_poll_interval_s
        )
        with call_scope(
            "joe.wait_for",
            call_args={"condition": condition, "timeout_s": resolved_timeout},
        ) as call_ctx:
            vision = self._require_vision("wait_for")
            deadline = time.monotonic() + resolved_timeout
            last_reason = "condition never became true"

            while True:
                shot = await self._driver.screenshot()
                satisfied, reason = await vision.see(shot, condition)
                if satisfied:
                    await self._record_trace(
                        step=self._next_step(),
                        kind="wait_for",
                        call_ctx=call_ctx,
                        action_args={"condition": condition, "timeout_s": resolved_timeout},
                        target=condition,
                        succeeded=True,
                        reasoning=reason,
                        prompt_context={"vision_model": describe_component(vision)},
                        screenshot=shot,
                        include_goal=False,
                    )
                    return
                last_reason = reason
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await self._record_trace(
                        step=self._next_step(),
                        kind="wait_for",
                        call_ctx=call_ctx,
                        action_args={"condition": condition, "timeout_s": resolved_timeout},
                        target=condition,
                        succeeded=False,
                        reasoning=last_reason,
                        error=f"Timed out after {resolved_timeout:.1f}s",
                        prompt_context={"vision_model": describe_component(vision)},
                        screenshot=shot,
                        include_goal=False,
                    )
                    raise ExpectationFailedError(
                        f"Timed out after {resolved_timeout:.1f}s waiting for {condition!r}: "
                        f"{last_reason}"
                    )
                await asyncio.sleep(min(resolved_interval, remaining))
