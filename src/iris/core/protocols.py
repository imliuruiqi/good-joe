"""Protocol interfaces decoupling Iris from concrete OS drivers and AI models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from iris.core.types import (
    ActionKind,
    DisplayInfo,
    ExperienceRecord,
    GroundingResult,
    MachineInfo,
    MachineSnapshot,
    MouseButton,
    NormalizedPoint,
    PixelPoint,
    PlannedAction,
    Screenshot,
    StepRecord,
    TraceEvent,
)

TModel = TypeVar("TModel", bound=BaseModel)


@runtime_checkable
class Driver(Protocol):
    """Cross-platform OS automation driver operating in normalized primary-display space."""

    def display_info(self) -> DisplayInfo:
        """Return geometry and DPI metadata for the active target display."""
        ...

    async def screenshot(self) -> Screenshot:
        """Capture a screenshot of the active target display."""
        ...

    async def cursor_position(self) -> PixelPoint:
        """Return the current cursor position in physical desktop pixel coordinates."""
        ...

    async def move(self, point: NormalizedPoint) -> None:
        """Move the mouse cursor to a normalized coordinate."""
        ...

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        """Click at a normalized coordinate."""
        ...

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        """Drag from `start` to `end` in normalized coordinates."""
        ...

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        """Scroll vertically (`delta_y`, positive = up, negative = down) and/or horizontally."""
        ...

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        """Type Unicode text into the currently focused control."""
        ...

    async def press(self, keys: Sequence[str]) -> None:
        """Press a single key or simultaneous key chord (e.g. `['ctrl', 'c']`)."""
        ...

    async def wait(self, seconds: float) -> None:
        """Pause asynchronously for `seconds`."""
        ...


@runtime_checkable
class Grounder(Protocol):
    """Locates a natural-language UI target on a screenshot."""

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        """Return the normalized location of `target` within `screenshot`."""
        ...


@runtime_checkable
class ActionCache(Protocol):
    """Visual cache accelerating repeated target lookups without invoking a model."""

    async def lookup(
        self,
        screenshot: Screenshot,
        key: str,
    ) -> GroundingResult | None:
        """Return a cached grounding result if visual similarity passes threshold."""
        ...

    async def store(
        self,
        screenshot: Screenshot,
        key: str,
        point: NormalizedPoint,
    ) -> None:
        """Save a verified coordinate and its surrounding visual patch."""
        ...

    async def invalidate(self, key: str) -> None:
        """Remove a cached entry."""
        ...


@runtime_checkable
class ExperienceStore(Protocol):
    """Semantic experience memory storing verified multi-step trajectories for high-level reuse."""

    async def retrieve(
        self,
        goal: str,
        *,
        limit: int = 2,
        driver_name: str | None = None,
    ) -> list[ExperienceRecord]:
        """Return the most relevant past successful trajectories for `goal`."""
        ...

    async def store(self, record: ExperienceRecord) -> None:
        """Persist a verified successful task trajectory."""
        ...

    async def clear(self) -> None:
        """Remove all stored experience records."""
        ...


@runtime_checkable
class VisionProvider(Protocol):
    """High-level VLM provider for visual assertions, extraction, planning, and verification."""

    async def see(self, screenshot: Screenshot, condition: str) -> tuple[bool, str]:
        """Evaluate whether `condition` is visually true on `screenshot`."""
        ...

    async def extract(
        self,
        screenshot: Screenshot,
        prompt: str,
        schema: type[TModel],
    ) -> TModel:
        """Extract structured data conforming to `schema` from `screenshot`."""
        ...

    async def plan_step(
        self,
        goal: str,
        screenshot: Screenshot,
        history: Sequence[StepRecord],
        recent_screenshots: Sequence[Screenshot],
    ) -> PlannedAction:
        """Choose the next semantic action toward `goal`."""
        ...

    async def verify_step(
        self,
        expected_outcome: str,
        before: Screenshot,
        after: Screenshot,
    ) -> tuple[bool, str]:
        """Verify whether `expected_outcome` occurred between `before` and `after`."""
        ...


@runtime_checkable
class Tracer(Protocol):
    """Observability sink for step events and annotated visual traces."""

    async def record(
        self,
        event: TraceEvent,
        *,
        screenshot: Screenshot | None = None,
        after_screenshot: Screenshot | None = None,
    ) -> None:
        """Record an event and optional before/after screenshots."""
        ...


@runtime_checkable
class ConfirmationHook(Protocol):
    """Optional safety gate invoked before mutating actions."""

    async def confirm(
        self,
        kind: ActionKind,
        target: str | None,
        details: dict[str, Any],
    ) -> bool:
        """Return True to allow execution, or False to abort with `ActionDeniedError`."""
        ...


@runtime_checkable
class MachineProvider(Protocol):
    """Agentless control plane managing isolated VM or sandbox machine lifecycles."""

    @property
    def provider_name(self) -> str:
        """Short identifier for this virtualization provider (e.g. 'hyperv', 'virtualbox')."""
        ...

    async def list_machines(self) -> list[MachineInfo]:
        """List all managed virtual machines or sandboxes."""
        ...

    async def inspect(self, name: str) -> MachineInfo:
        """Return current state, IP address, and snapshots for `name`."""
        ...

    async def start(
        self,
        name: str,
        *,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> MachineInfo:
        """Power on `name` and optionally wait until an IPv4 address is reported."""
        ...

    async def stop(self, name: str, *, force: bool = False) -> None:
        """Shut down `name` gracefully (or hard power-off when `force=True`)."""
        ...

    async def restart(
        self,
        name: str,
        *,
        force: bool = False,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> MachineInfo:
        """Reboot `name` and optionally wait until an IPv4 address is reachable."""
        ...

    async def get_ip(self, name: str, *, timeout_s: float = 60.0) -> str:
        """Return an IPv4 address for running machine `name`, waiting up to `timeout_s`."""
        ...

    async def create_snapshot(self, name: str, snapshot_name: str) -> MachineSnapshot:
        """Capture a named point-in-time checkpoint/snapshot of `name`."""
        ...

    async def restore_snapshot(self, name: str, snapshot_name: str) -> MachineInfo:
        """Revert `name` to a previously captured `snapshot_name`."""
        ...

    async def delete_snapshot(self, name: str, snapshot_name: str) -> None:
        """Remove `snapshot_name` from `name`."""
        ...
