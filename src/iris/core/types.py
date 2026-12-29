"""Core immutable data types shared across all Iris layers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from io import BytesIO
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from iris.core.errors import ExpectationFailedError

MouseButton = Literal["left", "right", "middle"]
GroundingSource = Literal["model", "cache", "direct"]
ActionKind = Literal[
    "click",
    "double_click",
    "right_click",
    "move",
    "drag",
    "scroll",
    "type_text",
    "press",
    "wait",
    "see",
    "extract",
    "expect",
    "wait_for",
]
PlannedActionKind = Literal[
    "click",
    "double_click",
    "right_click",
    "drag",
    "scroll",
    "type_text",
    "press",
    "wait",
    "finish",
    "fail",
]
BatchActionKind = Literal[
    "click",
    "double_click",
    "right_click",
    "scroll",
    "type_text",
    "press",
    "wait",
]


class NormalizedPoint(BaseModel):
    """A point in normalized `[0.0, 1.0]` coordinates relative to the active display."""

    model_config = ConfigDict(frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class NormalizedBox(BaseModel):
    """A bounding box in normalized `[0.0, 1.0]` coordinates."""

    model_config = ConfigDict(frozen=True)

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> NormalizedBox:
        if self.x2 < self.x1:
            raise ValueError(f"x2 ({self.x2}) must be >= x1 ({self.x1})")
        if self.y2 < self.y1:
            raise ValueError(f"y2 ({self.y2}) must be >= y1 ({self.y1})")
        return self

    @property
    def center(self) -> NormalizedPoint:
        """Return the center point of the bounding box."""
        return NormalizedPoint(
            x=(self.x1 + self.x2) / 2.0,
            y=(self.y1 + self.y2) / 2.0,
        )


class PixelPoint(BaseModel):
    """An integer pixel coordinate in physical or virtual desktop space."""

    model_config = ConfigDict(frozen=True)

    x: int
    y: int


class PixelSize(BaseModel):
    """Positive integer pixel dimensions."""

    model_config = ConfigDict(frozen=True)

    width: int = Field(gt=0)
    height: int = Field(gt=0)


class DisplayInfo(BaseModel):
    """Geometry and DPI metadata for a captured display surface."""

    model_config = ConfigDict(frozen=True)

    name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    left: int = 0
    top: int = 0
    scale_factor: float = Field(default=1.0, gt=0.0)
    is_primary: bool = True

    @property
    def size(self) -> PixelSize:
        """Return the pixel dimensions of this display."""
        return PixelSize(width=self.width, height=self.height)


@dataclass(frozen=True, slots=True)
class Screenshot:
    """Captured RGB screenshot along with display geometry metadata."""

    image: Image.Image
    display: DisplayInfo
    captured_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    _rgb_cache: NDArray[np.uint8] | None = field(default=None, repr=False, compare=False)
    _jpeg_cache: dict[tuple[int, int], tuple[bytes, PixelSize]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height

    @property
    def size(self) -> PixelSize:
        return PixelSize(width=self.image.width, height=self.image.height)

    def to_pil(self) -> Image.Image:
        """Return a safe copy of the underlying RGB PIL Image."""
        return self.image.copy()

    def to_png_bytes(self) -> bytes:
        """Encode the screenshot to lossless PNG bytes (fast compress_level=1)."""
        buf = BytesIO()
        self.image.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    def to_jpeg_bytes(self, *, quality: int = 85) -> bytes:
        """Encode the screenshot to JPEG bytes for lower-bandwidth model calls."""
        rgb = self.to_rgb_array()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            return encoded.tobytes()
        buf = BytesIO()
        self.image.convert("RGB").save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def resize_jpeg(self, *, max_size: int, quality: int = 85) -> tuple[bytes, PixelSize]:
        """Resize preserving aspect ratio to fit within `max_size` and encode as JPEG.

        Uses OpenCV `INTER_AREA` + `imencode` (~14x faster than PIL LANCZOS on 4K frames)
        and caches encoded results per `(max_size, quality)` on this `Screenshot` instance.
        """
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        cache_key = (max_size, quality)
        cached = self._jpeg_cache.get(cache_key)
        if cached is not None:
            return cached
        rgb = self.to_rgb_array()
        h, w = rgb.shape[:2]
        if w > max_size or h > max_size:
            if w >= h:
                new_w, new_h = max_size, max(1, round(h * (max_size / float(w))))
            else:
                new_h, new_w = max_size, max(1, round(w * (max_size / float(h))))
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w, new_h = w, h
            resized = rgb
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            result = (encoded.tobytes(), PixelSize(width=new_w, height=new_h))
            self._jpeg_cache[cache_key] = result
            return result
        buf = BytesIO()
        Image.fromarray(resized).save(buf, format="JPEG", quality=quality)
        result = (buf.getvalue(), PixelSize(width=new_w, height=new_h))
        self._jpeg_cache[cache_key] = result
        return result

    def to_rgb_array(self) -> NDArray[np.uint8]:
        """Return a cached `(H, W, 3)` uint8 RGB NumPy array (avoids repeated 4K PIL copies)."""
        if self._rgb_cache is not None:
            return self._rgb_cache
        img = self.image if self.image.mode == "RGB" else self.image.convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        object.__setattr__(self, "_rgb_cache", arr)
        return arr

    def crop_normalized(self, box: NormalizedBox) -> Image.Image:
        """Crop a region specified in normalized coordinates."""
        left = max(0, min(self.width - 1, round(box.x1 * self.width)))
        top = max(0, min(self.height - 1, round(box.y1 * self.height)))
        right = max(left + 1, min(self.width, round(box.x2 * self.width)))
        bottom = max(top + 1, min(self.height, round(box.y2 * self.height)))
        return self.image.crop((left, top, right, bottom))

    @classmethod
    def from_pil(
        cls,
        image: Image.Image,
        display: DisplayInfo | None = None,
    ) -> Screenshot:
        """Construct a Screenshot from a PIL Image, converting to RGB."""
        rgb = image.convert("RGB")
        resolved_display = display or DisplayInfo(
            name="synthetic",
            width=rgb.width,
            height=rgb.height,
        )
        return cls(image=rgb, display=resolved_display)


class GroundingResult(BaseModel):
    """Output of a Grounder locating a target description on a screenshot."""

    model_config = ConfigDict(frozen=True)

    point: NormalizedPoint
    box: NormalizedBox | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: GroundingSource = "model"
    raw_text: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class TokenUsage(BaseModel):
    """Exact token consumption reported by a VisionProvider call."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)
    image_tokens: int = Field(default=0, ge=0)
    text_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            thoughts_tokens=self.thoughts_tokens + other.thoughts_tokens,
            image_tokens=self.image_tokens + other.image_tokens,
            text_tokens=self.text_tokens + other.text_tokens,
        )


class StepTimings(BaseModel):
    """Per-phase latency breakdown (milliseconds) for a single step."""

    model_config = ConfigDict(frozen=True)

    plan_ms: float = Field(default=0.0, ge=0.0)
    ground_ms: float = Field(default=0.0, ge=0.0)
    act_ms: float = Field(default=0.0, ge=0.0)
    verify_ms: float = Field(default=0.0, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)


class QueuedAction(BaseModel):
    """Non-recursive follow-up action executed sequentially within the same planner turn."""

    model_config = ConfigDict(frozen=True)

    action: BatchActionKind
    target_description: str | None = None
    target_box: NormalizedBox | None = None
    coarse_point: NormalizedPoint | None = None
    text: str | None = None
    clear: bool = False
    press_enter: bool = False
    keys: list[str] = Field(default_factory=list)
    scroll_delta_y: int = 0
    wait_seconds: float = Field(default=1.0, ge=0.0)
    expected_outcome: str | None = None

    def to_planned_action(self, reasoning: str) -> PlannedAction:
        """Convert this queued follow-up action into an executable `PlannedAction`."""
        return PlannedAction(
            action=self.action,
            reasoning=reasoning,
            target_description=self.target_description,
            target_box=self.target_box,
            coarse_point=self.coarse_point or (self.target_box.center if self.target_box else None),
            text=self.text,
            clear=self.clear,
            press_enter=self.press_enter,
            keys=list(self.keys),
            scroll_delta_y=self.scroll_delta_y,
            wait_seconds=self.wait_seconds,
            expected_outcome=self.expected_outcome,
        )


class PlannedAction(BaseModel):
    """Structured next-step decision emitted by a VisionProvider planner."""

    model_config = ConfigDict(frozen=True)

    action: PlannedActionKind
    reasoning: str
    reflection: str | None = None
    target_description: str | None = None
    secondary_target_description: str | None = None
    target_box: NormalizedBox | None = None
    secondary_target_box: NormalizedBox | None = None
    coarse_point: NormalizedPoint | None = None
    text: str | None = None
    clear: bool = False
    press_enter: bool = False
    keys: list[str] = Field(default_factory=list)
    scroll_delta_y: int = 0
    wait_seconds: float = Field(default=1.0, ge=0.0)
    expected_outcome: str | None = None
    final_answer: str | None = None
    follow_up_actions: list[QueuedAction] = Field(default_factory=list)
    usage: TokenUsage | None = None

    @property
    def planner_point(self) -> NormalizedPoint | None:
        """Best point estimate produced directly by the Planner LLM."""
        if self.target_box is not None:
            return self.target_box.center
        return self.coarse_point


class ActionResult(BaseModel):
    """Structured outcome of a single primitive action."""

    model_config = ConfigDict(frozen=True)

    kind: ActionKind
    succeeded: bool = True
    target: str | None = None
    point: NormalizedPoint | None = None
    planner_point: NormalizedPoint | None = None
    planner_grounder_delta_px: float | None = Field(default=None, ge=0.0)
    grounding_source: GroundingSource | None = None
    screen_changed: bool | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    ground_ms: float = Field(default=0.0, ge=0.0)
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    _expect_fn: Callable[[str], None] | None = PrivateAttr(default=None)

    def bind_expect(self, fn: Callable[[str], None]) -> ActionResult:
        """Attach a session visual-assertion callback for fluent `.expect(condition)` chaining."""
        self._expect_fn = fn
        return self

    def expect(self, condition: str) -> ActionResult:
        """Assert a visual condition immediately after this action using the bound Iris session."""
        if self._expect_fn is None:
            raise ExpectationFailedError(
                "`.expect(condition)` requires a bound Iris/Agent session. "
                "Call `agent.expect(condition)` directly on standalone ActionResult objects."
            )
        target_ctx = f" on {self.target!r}" if self.target else ""
        self._expect_fn(f"After `{self.kind}`{target_ctx}: {condition}")
        return self

    def expect_succeeded(self, message: str | None = None) -> ActionResult:
        """Assert that this action succeeded; raise `ExpectationFailedError` otherwise."""
        if not self.succeeded:
            detail = message or f"Action `{self.kind}` on {self.target!r} failed: {self.error}"
            raise ExpectationFailedError(detail)
        return self

    def expect_changed(self, message: str | None = None) -> ActionResult:
        """Assert that this action caused a visible screen change."""
        if self.screen_changed is not True:
            detail = (
                message
                or f"Expected screen change after `{self.kind}` on {self.target!r}, "
                f"got screen_changed={self.screen_changed!r}."
            )
            raise ExpectationFailedError(detail)
        return self


class StepRecord(BaseModel):
    """Historical record of one step executed by a stateful Agent."""

    model_config = ConfigDict(frozen=True)

    step_index: int = Field(ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    plan: PlannedAction | None = None
    result: ActionResult
    verified: bool | None = None
    verification_reason: str | None = None
    usage: TokenUsage | None = None
    timings: StepTimings | None = None


class TaskResult(BaseModel):
    """Aggregate result of an autonomous `act()` run."""

    model_config = ConfigDict(frozen=True)

    goal: str
    succeeded: bool
    summary: str
    steps: list[StepRecord] = Field(default_factory=list)
    output: Any = None
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    _expect_fn: Callable[[str], None] | None = PrivateAttr(default=None)

    def bind_expect(self, fn: Callable[[str], None]) -> TaskResult:
        """Attach a session visual-assertion callback for fluent `.expect(condition)` chaining."""
        self._expect_fn = fn
        return self

    def expect(self, condition: str) -> TaskResult:
        """Assert a visual condition immediately after this `act()` task using the bound session."""
        self.expect_succeeded()
        if self._expect_fn is None:
            raise ExpectationFailedError(
                "`.expect(condition)` requires a bound Iris/Agent session. "
                "Call `agent.expect(condition)` directly on standalone TaskResult objects."
            )
        self._expect_fn(f"After completing goal {self.goal!r} ({self.summary}): {condition}")
        return self

    def expect_succeeded(self, message: str | None = None) -> TaskResult:
        """Assert that this `act()` task succeeded; raise `ExpectationFailedError` otherwise."""
        if not self.succeeded:
            detail = message or f"Task {self.goal!r} failed: {self.summary}"
            raise ExpectationFailedError(detail)
        return self


class ExperienceStep(BaseModel):
    """Compact semantic action distilled from a verified `act()` step for future reuse."""

    model_config = ConfigDict(frozen=True)

    action: PlannedActionKind
    target_description: str | None = None
    keys: list[str] = Field(default_factory=list)
    scroll_delta_y: int = 0
    expected_outcome: str | None = None


class ExperienceRecord(BaseModel):
    """Persisted trajectory of a successfully completed autonomous goal."""

    model_config = ConfigDict(frozen=True)

    goal: str
    driver_name: str = "unknown"
    steps: list[ExperienceStep] = Field(default_factory=list)
    summary: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    success_count: int = Field(default=1, ge=1)


class SourceLine(BaseModel):
    """Single source-code line captured around a user Iris API callsite."""

    model_config = ConfigDict(frozen=True)

    line: int = Field(ge=1)
    text: str
    current: bool = False


class SourceLocation(BaseModel):
    """User code callsite that triggered an Iris API invocation."""

    model_config = ConfigDict(frozen=True)

    file: str
    line: int = Field(ge=1)
    function: str = "<module>"
    snippet: list[SourceLine] = Field(default_factory=list)


class BatchInfo(BaseModel):
    """Metadata linking actions emitted together by a single Planner turn."""

    model_config = ConfigDict(frozen=True)

    id: str
    index: int = Field(ge=0)
    size: int = Field(ge=2)
    planned_actions: list[str] = Field(default_factory=list)


class TraceEvent(BaseModel):
    """Structured observability record written by a Tracer."""

    model_config = ConfigDict(frozen=True)

    step: int = Field(ge=0)
    kind: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    invocation_id: str | None = None
    api: str | None = None
    goal: str | None = None
    action_args: dict[str, Any] = Field(default_factory=dict)
    source: SourceLocation | None = None
    batch: BatchInfo | None = None
    target: str | None = None
    point: NormalizedPoint | None = None
    planner_point: NormalizedPoint | None = None
    planner_grounder_delta_px: float | None = Field(default=None, ge=0.0)
    box: NormalizedBox | None = None
    grounding_source: GroundingSource | None = None
    succeeded: bool = True
    latency_ms: float = Field(default=0.0, ge=0.0)
    timings: StepTimings | None = None
    usage: TokenUsage | None = None
    diff_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning: str | None = None
    reflection: str | None = None
    expected_outcome: str | None = None
    verified: bool | None = None
    verification_reason: str | None = None
    error: str | None = None
    prompt_context: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


MachineState = Literal["running", "off", "saved", "paused", "starting", "stopping", "unknown"]


class MachineSnapshot(BaseModel):
    """Metadata describing a point-in-time VM or sandbox checkpoint/snapshot."""

    model_config = ConfigDict(frozen=True)

    name: str
    machine_name: str
    created_at: str | None = None


class MachineInfo(BaseModel):
    """Metadata and runtime status of a managed virtual machine or sandbox."""

    model_config = ConfigDict(frozen=True)

    name: str
    provider: str
    state: MachineState = "unknown"
    ip_address: str | None = None
    cpu_count: int | None = Field(default=None, ge=1)
    memory_mb: int | None = Field(default=None, ge=1)
    snapshots: tuple[str, ...] = ()
