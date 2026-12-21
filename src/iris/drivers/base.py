"""Shared driver helpers such as fail-safe corner evaluation."""

from __future__ import annotations

from iris.core.config import FailSafeConfig
from iris.core.errors import FailSafeTriggeredError
from iris.core.types import DisplayInfo, PixelPoint


def assert_not_in_fail_safe_corner(
    cursor: PixelPoint,
    display: DisplayInfo,
    config: FailSafeConfig,
) -> None:
    """Raise `FailSafeTriggeredError` if cursor is inside the primary display top-left corner."""
    if not config.enabled:
        return

    margin = config.corner_margin_px
    in_x = display.left <= cursor.x < display.left + margin
    in_y = display.top <= cursor.y < display.top + margin
    if in_x and in_y:
        raise FailSafeTriggeredError(
            f"Fail-safe triggered: cursor at ({cursor.x}, {cursor.y}) "
            f"entered top-left corner margin ({margin}px) of display '{display.name}'."
        )
