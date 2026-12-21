"""OS driver implementations and platform factory."""

from __future__ import annotations

import sys

from iris.core.config import DriverConfig
from iris.core.errors import UnsupportedPlatformError
from iris.core.protocols import Driver
from iris.drivers.base import assert_not_in_fail_safe_corner
from iris.drivers.windows import WindowsDriver, resolve_virtual_key


def create_default_driver(config: DriverConfig | None = None) -> Driver:
    """Create the default OS driver for the current platform."""
    if sys.platform == "win32":
        return WindowsDriver(config=config)
    raise UnsupportedPlatformError(
        f"No built-in Driver implementation for platform {sys.platform!r} yet."
    )


__all__ = [
    "WindowsDriver",
    "assert_not_in_fail_safe_corner",
    "create_default_driver",
    "resolve_virtual_key",
]
