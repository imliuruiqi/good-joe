"""Provider-agnostic VisionProvider powered by pydantic-ai with token usage & box output."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar, cast

from pydantic import BaseModel, Field
from pydantic_ai import Agent as PydanticAIAgent
from pydantic_ai import BinaryContent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from iris.core.errors import IrisError, VisionError
from iris.core.geometry import clamp01
from iris.core.types import (
    BatchActionKind,
    NormalizedBox,
    NormalizedPoint,
    PlannedAction,
    PlannedActionKind,
    QueuedAction,
    Screenshot,
    StepRecord,
    TokenUsage,
)

TModel = TypeVar("TModel", bound=BaseModel)


class _SeeVerdict(BaseModel):
    satisfied: bool
    reason: str


class _VerifyVerdict(BaseModel):
    succeeded: bool
    reason: str


class _Box1000(BaseModel):
    """Tight UI element bounding box in standard 0-1000 normalized coordinates."""

    ymin: int = Field(ge=0, le=1000)
    xmin: int = Field(ge=0, le=1000)
    ymax: int = Field(ge=0, le=1000)
    xmax: int = Field(ge=0, le=1000)

    def to_normalized_box(self) -> NormalizedBox:
        x1 = clamp01(min(self.xmin, self.xmax) / 1000.0)
        x2 = clamp01(max(self.xmin, self.xmax) / 1000.0)
        y1 = clamp01(min(self.ymin, self.ymax) / 1000.0)
        y2 = clamp01(max(self.ymin, self.ymax) / 1000.0)
        return NormalizedBox(x1=x1, y1=y1, x2=x2, y2=y2)


class _QueuedActionOutput(BaseModel):
    """LLM-facing schema for an optional sequential follow-up action in the same turn."""

    action: BatchActionKind
    target_description: str | None = None
    target_box: _Box1000 | None = None
    text: str | None = None
    clear: bool = False
    press_enter: bool = False
    keys: list[str] = Field(default_factory=list)
    scroll_delta_y: int = 0
    wait_seconds: float = Field(default=1.0, ge=0.0)
    expected_outcome: str | None = None


class _PlannedActionOutput(BaseModel):
    """LLM-facing schema emitted by the planner (keeps internal telemetry fields hidden)."""

    action: PlannedActionKind
    reasoning: str
    reflection: str | None = None
    target_description: str | None = None
    secondary_target_description: str | None = None
    target_box: _Box1000 | None = None
    secondary_target_box: _Box1000 | None = None
    text: str | None = None
    clear: bool = False
    press_enter: bool = False
    keys: list[str] = Field(default_factory=list)
    scroll_delta_y: int = 0
    wait_seconds: float = Field(default=1.0, ge=0.0)
    expected_outcome: str | None = None
    final_answer: str | None = None
    follow_up_actions: list[_QueuedActionOutput] = Field(default_factory=list)


_SEE_INSTRUCTIONS = (
    "You are a precise visual GUI inspector. "
    "Examine the screenshot carefully and determine whether the user's stated condition is true. "
    "Respond strictly with `satisfied` (bool) and a concise, factual `reason`."
)

_EXTRACT_INSTRUCTIONS = (
    "You are a precise visual information extractor. "
    "Read the screenshot carefully and extract the requested data strictly matching "
    "the output schema. Do not invent values not visually supported by the screenshot."
)

_PLAN_INSTRUCTIONS = (
    "You are a pure-vision GUI automation planner for desktop and mobile devices. "
    "Given the user's goal, action history, and current screenshot, decide the single "
    "best next action.\n"
    "Critical rules:\n"
    "1. Whenever your action interacts with a UI element (click, double_click, "
    "right_click, drag, scroll, or type_text into a field), you MUST set BOTH:\n"
    "   - `target_description`: a clear, visually specific description (text label, "
    "color, icon shape, and approximate screen location).\n"
    "   - `target_box`: the tight bounding box (ymin, xmin, ymax, xmax) in 0-1000 "
    "normalized coordinates (0=top/left, 1000=bottom/right).\n"
    "2. For scrolling a page, feed, or settings list (especially on mobile/Android), ALWAYS use "
    "action='scroll' (negative `scroll_delta_y` scrolls down to reveal lower content; positive "
    "scrolls up) rather than `drag`, to avoid triggering OS edge/navigation gestures.\n"
    "3. For `drag` (only when dragging a specific UI element like a slider or icon), set both "
    "`target_description`/`target_box` (start) and "
    "`secondary_target_description`/`secondary_target_box` (end).\n"
    "4. Always set `expected_outcome` describing what visible change confirms success.\n"
    "5. If the previous step failed or was not verified (no screen change), set `reflection` "
    "explaining why it did not take effect and adapt your approach instead of repeating it.\n"
    "6. If the goal is already accomplished, emit action='finish' with `final_answer`.\n"
    "7. If the goal is genuinely impossible or blocked, emit action='fail' with `reasoning`.\n"
    "8. Batching (`follow_up_actions`): When multiple consecutive actions operate on currently "
    "visible, static controls on the SAME screen without opening a new page, menu, or window "
    "(e.g., filling multiple form inputs and clicking Submit, or pressing a sequence of keypad "
    "buttons like 5, +, 5, =), you MAY include up to 4 additional actions in `follow_up_actions` "
    "to execute sequentially in one turn. NEVER batch actions that depend on a new screen, "
    "dropdown, or window loading first. For `type_text`, you can set `clear=True` to replace "
    "existing field text and `press_enter=True` to submit immediately after typing."
)

_VERIFY_INSTRUCTIONS = (
    "You are a strict GUI action verifier. "
    "You are given BEFORE and AFTER screenshots of an action plus the expected outcome. "
    "Determine whether the expected outcome actually occurred. "
    "Return `succeeded=True` only if visual evidence confirms the expected change."
)


def _extract_usage(run: Any) -> TokenUsage:
    usage_obj = getattr(run, "usage", None)
    if usage_obj is None:
        return TokenUsage()
    details = getattr(usage_obj, "details", None) or {}
    return TokenUsage(
        input_tokens=int(getattr(usage_obj, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage_obj, "output_tokens", 0) or 0),
        thoughts_tokens=int(details.get("thoughts_tokens", 0) or 0),
        image_tokens=int(details.get("image_prompt_tokens", 0) or 0),
        text_tokens=int(details.get("text_prompt_tokens", 0) or 0),
    )


def _format_history(history: Sequence[StepRecord]) -> str:
    if not history:
        return "No actions executed yet."
    lines: list[str] = []
    for step in history:
        res = step.result
        status = "OK" if res.succeeded else f"FAILED({res.error})"
        target_part = f" target={res.target!r}" if res.target else ""
        verify_part = ""
        if step.verified is not None:
            verify_part = f" verified={step.verified}"
            if step.verification_reason:
                verify_part += f" ({step.verification_reason})"
        reflect_part = (
            f" reflection={step.plan.reflection!r}"
            if step.plan is not None and step.plan.reflection
            else ""
        )
        entry = f"Step {step.step_index}: {res.kind}{target_part} -> {status}{verify_part}"
        lines.append(f"{entry}{reflect_part}")
    return "\n".join(lines)


def _resolve_model_settings(
    model: str | Model,
    model_settings: ModelSettings | None,
    thinking_budget: int | None,
) -> ModelSettings | None:
    if thinking_budget is None:
        return model_settings
    merged: dict[str, Any] = dict(model_settings) if model_settings is not None else {}
    is_google = (
        isinstance(model, str)
        and model.startswith(("google:", "google-gla:", "google-vertex:"))
    ) or type(model).__name__ == "GoogleModel"
    if is_google:
        merged.setdefault("google_thinking_config", {"thinking_budget": thinking_budget})
    elif thinking_budget == 0:
        merged.setdefault("thinking", False)
    return cast(ModelSettings, merged)


class PydanticAIVisionProvider:
    """Implements `VisionProvider` using `pydantic-ai` so any LLM provider can be plugged in.

    Examples of `model`:
    - `"google:gemini-3.8-flash"`
    - `"google:gemini-3.5-flash-lite"`
    - `"openai:gpt-4o-mini"`
    - `"anthropic:claude-haiku-4-5"`
    - Any `pydantic_ai.models.Model` instance (including OpenAI-compatible local Ollama/vLLM).
    """

    def __init__(
        self,
        model: str | Model,
        *,
        max_image_size: int = 1280,
        jpeg_quality: int = 85,
        retries: int = 2,
        thinking_budget: int | None = None,
        model_settings: ModelSettings | None = None,
    ) -> None:
        resolved_settings = _resolve_model_settings(model, model_settings, thinking_budget)
        self._model = model
        self._max_image_size = max_image_size
        self._jpeg_quality = jpeg_quality
        self._retries = retries
        self._thinking_budget = thinking_budget
        self._model_settings = resolved_settings
        self._last_usage: TokenUsage | None = None

        self._see_agent: PydanticAIAgent[None, _SeeVerdict] = PydanticAIAgent(
            model,
            output_type=_SeeVerdict,
            instructions=_SEE_INSTRUCTIONS,
            retries=retries,
            model_settings=resolved_settings,
        )
        self._plan_agent: PydanticAIAgent[None, _PlannedActionOutput] = PydanticAIAgent(
            model,
            output_type=_PlannedActionOutput,
            instructions=_PLAN_INSTRUCTIONS,
            retries=retries,
            model_settings=resolved_settings,
        )
        self._verify_agent: PydanticAIAgent[None, _VerifyVerdict] = PydanticAIAgent(
            model,
            output_type=_VerifyVerdict,
            instructions=_VERIFY_INSTRUCTIONS,
            retries=retries,
            model_settings=resolved_settings,
        )

    @property
    def last_usage(self) -> TokenUsage | None:
        """Token usage recorded by the most recent vision/planner call."""
        return self._last_usage

    def _encode(self, screenshot: Screenshot) -> BinaryContent:
        jpeg_bytes, _ = screenshot.resize_jpeg(
            max_size=self._max_image_size,
            quality=self._jpeg_quality,
        )
        return BinaryContent(data=jpeg_bytes, media_type="image/jpeg")

    async def see(self, screenshot: Screenshot, condition: str) -> tuple[bool, str]:
        try:
            run = await self._see_agent.run(
                [
                    f"Condition to verify: {condition}",
                    self._encode(screenshot),
                ]
            )
            self._last_usage = _extract_usage(run)
            return run.output.satisfied, run.output.reason
        except IrisError:
            raise
        except Exception as exc:
            raise VisionError(f"Vision `see({condition!r})` failed: {exc}") from exc

    async def extract(
        self,
        screenshot: Screenshot,
        prompt: str,
        schema: type[TModel],
    ) -> TModel:
        try:
            agent: PydanticAIAgent[None, TModel] = PydanticAIAgent(
                self._model,
                output_type=schema,
                instructions=_EXTRACT_INSTRUCTIONS,
                retries=self._retries,
                model_settings=self._model_settings,
            )
            run = await agent.run([prompt, self._encode(screenshot)])
            self._last_usage = _extract_usage(run)
            return run.output
        except IrisError:
            raise
        except Exception as exc:
            raise VisionError(f"Vision `extract({prompt!r})` failed: {exc}") from exc

    async def plan_step(
        self,
        goal: str,
        screenshot: Screenshot,
        history: Sequence[StepRecord],
        recent_screenshots: Sequence[Screenshot],
    ) -> PlannedAction:
        try:
            prompt_parts: list[str | BinaryContent] = [
                f"Goal: {goal}\n\nAction history:\n{_format_history(history)}"
            ]
            for idx, prev_shot in enumerate(recent_screenshots, start=1):
                prompt_parts.append(f"Previous recent screenshot #{idx}:")
                prompt_parts.append(self._encode(prev_shot))
            prompt_parts.append("Current screenshot:")
            prompt_parts.append(self._encode(screenshot))

            run = await self._plan_agent.run(prompt_parts)
            usage = _extract_usage(run)
            self._last_usage = usage
            out = run.output
            target_box = out.target_box.to_normalized_box() if out.target_box is not None else None
            secondary_box = (
                out.secondary_target_box.to_normalized_box()
                if out.secondary_target_box is not None
                else None
            )
            coarse_point: NormalizedPoint | None = target_box.center if target_box else None
            follow_ups = [
                QueuedAction(
                    action=sub.action,
                    target_description=sub.target_description,
                    target_box=(
                        sub.target_box.to_normalized_box() if sub.target_box is not None else None
                    ),
                    coarse_point=(
                        sub.target_box.to_normalized_box().center
                        if sub.target_box is not None
                        else None
                    ),
                    text=sub.text,
                    clear=sub.clear,
                    press_enter=sub.press_enter,
                    keys=sub.keys,
                    scroll_delta_y=sub.scroll_delta_y,
                    wait_seconds=sub.wait_seconds,
                    expected_outcome=sub.expected_outcome,
                )
                for sub in out.follow_up_actions[:4]
            ]
            return PlannedAction(
                action=out.action,
                reasoning=out.reasoning,
                reflection=out.reflection,
                target_description=out.target_description,
                secondary_target_description=out.secondary_target_description,
                target_box=target_box,
                secondary_target_box=secondary_box,
                coarse_point=coarse_point,
                text=out.text,
                clear=out.clear,
                press_enter=out.press_enter,
                keys=out.keys,
                scroll_delta_y=out.scroll_delta_y,
                wait_seconds=out.wait_seconds,
                expected_outcome=out.expected_outcome,
                final_answer=out.final_answer,
                follow_up_actions=follow_ups,
                usage=usage,
            )
        except IrisError:
            raise
        except Exception as exc:
            raise VisionError(f"Vision `plan_step` failed for goal {goal!r}: {exc}") from exc

    async def verify_step(
        self,
        expected_outcome: str,
        before: Screenshot,
        after: Screenshot,
    ) -> tuple[bool, str]:
        try:
            run = await self._verify_agent.run(
                [
                    f"Expected outcome: {expected_outcome}",
                    "BEFORE screenshot:",
                    self._encode(before),
                    "AFTER screenshot:",
                    self._encode(after),
                ]
            )
            self._last_usage = _extract_usage(run)
            return run.output.succeeded, run.output.reason
        except IrisError:
            raise
        except Exception as exc:
            raise VisionError(f"Vision `verify_step` failed: {exc}") from exc
