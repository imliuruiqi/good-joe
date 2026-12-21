"""Sliding-window conversation and visual action memory for stateful Iris agents."""

from __future__ import annotations

from collections import deque

from iris.core.types import Screenshot, StepRecord


class SlidingWindowMemory:
    """Retains full structured action history while bounding stored screenshots.

    Keeping all text `StepRecord` entries gives the planner full awareness of prior
    attempts and failures, while capping screenshots at `max_recent_screenshots` keeps
    multimodal token cost and latency bounded on long multi-step tasks.
    """

    def __init__(self, *, max_recent_screenshots: int = 0) -> None:
        if max_recent_screenshots < 0:
            raise ValueError(
                f"max_recent_screenshots must be >= 0, got {max_recent_screenshots}"
            )
        self._max_recent_screenshots = max_recent_screenshots
        self._steps: list[StepRecord] = []
        self._recent_screenshots: deque[Screenshot] = deque(maxlen=max_recent_screenshots)

    @property
    def max_recent_screenshots(self) -> int:
        return self._max_recent_screenshots

    @property
    def steps(self) -> tuple[StepRecord, ...]:
        """Immutable snapshot of all recorded steps in chronological order."""
        return tuple(self._steps)

    @property
    def recent_screenshots(self) -> tuple[Screenshot, ...]:
        """Bounded window of the most recent screenshots."""
        return tuple(self._recent_screenshots)

    @property
    def next_step_index(self) -> int:
        return len(self._steps) + 1

    def record(
        self,
        step: StepRecord,
        *,
        screenshot: Screenshot | None = None,
    ) -> None:
        """Append a step record and optionally push its screenshot into the sliding window."""
        self._steps.append(step)
        if screenshot is not None and self._max_recent_screenshots > 0:
            self._recent_screenshots.append(screenshot)

    def clear(self) -> None:
        """Reset all stored step records and recent screenshots."""
        self._steps.clear()
        self._recent_screenshots.clear()
