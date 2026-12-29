"""OS and mobile driver implementations and platform factory."""

from __future__ import annotations

import sys

from iris.core.config import DriverConfig, DriverKind, RdpConfig, RemoteDriverConfig
from iris.core.errors import UnsupportedPlatformError
from iris.core.protocols import Driver
from iris.drivers.android import (
    AdbDevice,
    AndroidDriver,
    adb_connect,
    escape_adb_input_text,
    is_adb_tcp_serial,
    list_adb_devices,
    parse_adb_devices,
    parse_wm_density,
    parse_wm_size,
    resolve_android_keycode,
)
from iris.drivers.base import assert_not_in_fail_safe_corner
from iris.drivers.linux import (
    LinuxDriver,
    LinuxSessionKind,
    detect_linux_session,
    parse_xdotool_mouse_location,
    parse_xrandr_dimensions,
    resolve_linux_keysym,
)
from iris.drivers.process import (
    close_process,
    focus_window,
    get_window_rect,
    is_process_running,
    launch_app,
)
from iris.drivers.rdp import RDPDriver, resolve_rdp_key
from iris.drivers.remote import RemoteWorkerDriver
from iris.drivers.windows import WindowsDriver, resolve_virtual_key


def create_default_driver(config: DriverConfig | None = None) -> Driver:
    """Create the default OS driver for the current platform."""
    platform: str = sys.platform
    if platform == "win32":
        return WindowsDriver(config=config)
    if platform.startswith("linux"):
        return LinuxDriver(config=config)
    raise UnsupportedPlatformError(
        f"No built-in Driver implementation for platform {platform!r} yet."
    )


def create_driver(
    kind: DriverKind = "auto",
    *,
    config: DriverConfig | None = None,
    adb_serial: str | None = None,
    adb_path: str = "adb",
    adb_server_port: int | None = None,
    rdp: RdpConfig | None = None,
    remote: RemoteDriverConfig | None = None,
) -> Driver:
    """Create a concrete `Driver` for Windows, Linux, Android, RDP, or remote worker."""
    if kind == "auto":
        return create_default_driver(config=config)
    if kind == "windows":
        return WindowsDriver(config=config)
    if kind == "linux":
        return LinuxDriver(config=config)
    if kind == "android":
        return AndroidDriver(
            serial=adb_serial,
            adb_path=adb_path,
            server_port=adb_server_port,
            config=config,
        )
    if kind == "rdp":
        return RDPDriver(rdp=rdp or RdpConfig(), config=config)
    if kind == "remote":
        return RemoteWorkerDriver(remote=remote or RemoteDriverConfig(), config=config)
    raise UnsupportedPlatformError(f"Unsupported driver kind: {kind!r}")


__all__ = [
    "AdbDevice",
    "AndroidDriver",
    "LinuxDriver",
    "LinuxSessionKind",
    "RDPDriver",
    "RemoteWorkerDriver",
    "WindowsDriver",
    "adb_connect",
    "assert_not_in_fail_safe_corner",
    "close_process",
    "create_default_driver",
    "create_driver",
    "detect_linux_session",
    "escape_adb_input_text",
    "focus_window",
    "get_window_rect",
    "is_adb_tcp_serial",
    "is_process_running",
    "launch_app",
    "list_adb_devices",
    "parse_adb_devices",
    "parse_wm_density",
    "parse_wm_size",
    "parse_xdotool_mouse_location",
    "parse_xrandr_dimensions",
    "resolve_android_keycode",
    "resolve_linux_keysym",
    "resolve_rdp_key",
    "resolve_virtual_key",
]
