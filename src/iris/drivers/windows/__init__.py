"""Windows primary-display driver package (DXGI/GDI capture, Win32 SendInput, overlay)."""

from iris.drivers.windows.capture import (
    DxgiCapturer,
    DxgiUnavailableError,
    GdiMssCapturer,
    WindowsScreenCapturer,
)
from iris.drivers.windows.driver import WindowsDriver, resolve_virtual_key
from iris.drivers.windows.overlay import flash_click_highlight

__all__ = [
    "DxgiCapturer",
    "DxgiUnavailableError",
    "GdiMssCapturer",
    "WindowsDriver",
    "WindowsScreenCapturer",
    "flash_click_highlight",
    "resolve_virtual_key",
]
