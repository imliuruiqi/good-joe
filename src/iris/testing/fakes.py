"""Deterministic in-memory fakes for headless CI unit testing of user Iris scripts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from PIL import Image
from pydantic import BaseModel

from iris.core.config import IrisConfig
from iris.core.types import (
    DisplayInfo,
    GroundingResult,
    MouseButton,
    NormalizedPoint,
    PixelPoint,
    PlannedAction,
    Screenshot,
    StepRecord,
)
from iris.engine.sync import Agent
from iris.trace.noop import NoOpTracer

TModel = TypeVar("TModel", bound=BaseModel)


def make_test_screenshot(
    size: tuple[int, int] = (1280, 720),
    color: tuple[int, int, int] = (32, 36, 44),
) -> Screenshot:
    """Create a synthetic solid-color `Screenshot` for fast offline unit tests."""
    img = Image.new("RGB", size, color=color)
    return Screenshot.from_pil(
        img,
        display=DisplayInfo(name="fake-display", width=size[0], height=size[1]),
    )


class FakeDriver:
    """In-memory `Driver` implementation recording every input call for assertions."""

    supports_cursor_takeover: bool = False

    def __init__(
        self,
        screenshots: Sequence[Screenshot] | None = None,
    ) -> None:
        self._shots: list[Screenshot] = list(screenshots or [make_test_screenshot()])
        self._shot_idx = 0
        self.events: list[tuple[str, dict[str, Any]]] = []

    def display_info(self) -> DisplayInfo:
        return self._shots[0].display

    async def screenshot(self) -> Screenshot:
        idx = min(self._shot_idx, len(self._shots) - 1)
        self._shot_idx += 1
        return self._shots[idx]

    async def move(self, point: NormalizedPoint, *, duration_s: float = 0.0) -> None:
        self.events.append(("move", {"point": point, "duration_s": duration_s}))

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        self.events.append(
            (
                "click",
                {"point": point, "button": button, "clicks": clicks, "interval_s": interval_s},
            )
        )

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        self.events.append(
            ("drag", {"start": start, "end": end, "button": button, "duration_s": duration_s})
        )

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        self.events.append(("scroll", {"delta_y": delta_y, "delta_x": delta_x, "point": point}))

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        self.events.append(("type_text", {"text": text, "paste": paste, "interval_s": interval_s}))

    async def press(self, keys: Sequence[str]) -> None:
        self.events.append(("press", {"keys": list(keys)}))

    async def hold_key(self, key: str, duration_s: float = 0.5) -> None:
        self.events.append(("hold_key", {"key": key, "duration_s": duration_s}))

    async def wait(self, seconds: float) -> None:
        self.events.append(("wait", {"seconds": seconds}))

    async def cursor_position(self) -> PixelPoint:
        return PixelPoint(x=640, y=360)


class FakeGrounder:
    """In-memory `Grounder` returning deterministic normalized coordinates."""

    def __init__(
        self,
        points: dict[str, NormalizedPoint] | None = None,
        *,
        default_point: NormalizedPoint | None = None,
    ) -> None:
        self._points = {k.lower(): v for k, v in (points or {}).items()}
        self._default = default_point or NormalizedPoint(x=0.5, y=0.5)
        self.queries: list[str] = []

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        _ = (screenshot, hint)
        self.queries.append(target)
        pt = self._points.get(target.lower(), self._default)
        return GroundingResult(point=pt, source="model", confidence=1.0, latency_ms=1.0)


class FakeVisionProvider:
    """In-memory `VisionProvider` for deterministic offline tests of vision & planning calls."""

    def __init__(
        self,
        *,
        see: Sequence[bool] | None = None,
        plans: Sequence[PlannedAction] | None = None,
        extract: Sequence[dict[str, Any] | BaseModel] | None = None,
        verify: Sequence[bool] | None = None,
    ) -> None:
        self._see = list(see) if see is not None else [True]
        self._plans = list(plans or [PlannedAction(action="finish", reasoning="Done")])
        self._extract = list(extract or [])
        self._verify = list(verify) if verify is not None else [True]
        self._see_idx = 0
        self._plan_idx = 0
        self._extract_idx = 0
        self._verify_idx = 0
        self.see_conditions: list[str] = []

    async def see(self, screenshot: Screenshot, condition: str) -> tuple[bool, str]:
        _ = screenshot
        self.see_conditions.append(condition)
        idx = min(self._see_idx, len(self._see) - 1)
        self._see_idx += 1
        ok = self._see[idx]
        return ok, "fake_see_ok" if ok else "fake_see_false"

    async def extract(
        self,
        screenshot: Screenshot,
        prompt: str,
        schema: type[TModel],
    ) -> TModel:
        _ = (screenshot, prompt)
        if not self._extract:
            raise ValueError("FakeVisionProvider has no scripted `extract` values.")
        idx = min(self._extract_idx, len(self._extract) - 1)
        self._extract_idx += 1
        item = self._extract[idx]
        if isinstance(item, schema):
            return item
        if isinstance(item, BaseModel):
            return schema.model_validate(item.model_dump())
        return schema.model_validate(item)

    async def plan_step(
        self,
        goal: str,
        screenshot: Screenshot,
        history: Sequence[StepRecord],
        recent_screenshots: Sequence[Screenshot],
    ) -> PlannedAction:
        _ = (goal, screenshot, history, recent_screenshots)
        idx = min(self._plan_idx, len(self._plans) - 1)
        self._plan_idx += 1
        return self._plans[idx]

    async def verify_step(
        self,
        expected_outcome: str,
        before: Screenshot,
        after: Screenshot,
    ) -> tuple[bool, str]:
        _ = (expected_outcome, before, after)
        idx = min(self._verify_idx, len(self._verify) - 1)
        self._verify_idx += 1
        ok = self._verify[idx]
        return ok, "fake_verified" if ok else "fake_verify_failed"


def fake_agent(
    *,
    screenshots: Sequence[Screenshot] | None = None,
    points: dict[str, NormalizedPoint] | None = None,
    see: Sequence[bool] | None = None,
    plans: Sequence[PlannedAction] | None = None,
    extract: Sequence[dict[str, Any] | BaseModel] | None = None,
    trace_dir: Path | None = None,
    run_name: str | None = None,
) -> Agent:
    """Create a headless, zero-GPU, zero-API-key `Agent` for fast CI testing of user scripts."""
    driver = FakeDriver(screenshots=screenshots)
    grounder = FakeGrounder(points=points)
    vision = FakeVisionProvider(see=see, plans=plans, extract=extract)
    return Agent(
        driver=driver,
        grounder=grounder,
        vision=vision,
        tracer=trace_dir if trace_dir is not None else NoOpTracer(),
        trace_run_name=run_name,
        config=IrisConfig(),
    )
