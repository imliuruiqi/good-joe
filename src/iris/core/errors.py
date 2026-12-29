"""Domain exception hierarchy for Iris."""

from __future__ import annotations


class IrisError(Exception):
    """Base exception for all Iris framework errors."""


class DriverError(IrisError):
    """Base exception for OS driver failures (capture, input, display)."""


class FailSafeTriggeredError(DriverError):
    """Raised when the cursor enters the fail-safe corner during automation."""


class HumanInterruptError(DriverError):
    """Raised when a human interrupts automation (e.g., pressing Esc or moving the mouse)."""


class ElevatedWindowError(DriverError):
    """Raised when targeting a higher-privilege window (e.g., Windows UAC/Admin)."""


class UnsupportedPlatformError(DriverError):
    """Raised when no driver is available for the current operating system."""


class GroundingError(IrisError):
    """Raised when a grounding model cannot locate the requested UI element."""


class VisionError(IrisError):
    """Raised when a vision/planner model call fails or returns invalid output."""


class ExpectationFailedError(IrisError):
    """Raised when an `expect()` or `wait_for()` assertion does not succeed."""


class ActionDeniedError(IrisError):
    """Raised when a confirmation hook denies execution of an action."""


class MaxStepsExceededError(IrisError):
    """Raised when `act()` reaches `max_steps` without finishing the task."""


class MachineError(IrisError):
    """Raised when a virtual machine or sandbox lifecycle operation fails."""
