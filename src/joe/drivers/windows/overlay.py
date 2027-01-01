"""Optional translucent Win32 click-highlight overlay (zero external dependencies)."""

from __future__ import annotations

import contextlib
import ctypes
import sys
import time
from ctypes import wintypes

_WS_POPUP = 0x80000000
_WS_VISIBLE = 0x10000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000

_LWA_COLORKEY = 0x00000001
_LWA_ALPHA = 0x00000002
_PS_SOLID = 0
_NULL_BRUSH = 5


def flash_click_highlight(
    x: int,
    y: int,
    *,
    radius_px: int = 24,
    duration_ms: int = 220,
) -> None:
    """Briefly display a click-through translucent red ring around `(x, y)` on Windows.

    Fails silently on non-Windows platforms or if Win32 window creation is unavailable.
    """
    if sys.platform != "win32":
        return

    with contextlib.suppress(Exception):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

        size = radius_px * 2 + 12
        left = int(x - size // 2)
        top = int(y - size // 2)

        hinstance = kernel32.GetModuleHandleW(None)
        ex_style = (
            _WS_EX_TOPMOST
            | _WS_EX_TRANSPARENT
            | _WS_EX_TOOLWINDOW
            | _WS_EX_LAYERED
            | _WS_EX_NOACTIVATE
        )
        hwnd = user32.CreateWindowExW(
            ex_style,
            "STATIC",
            "",
            _WS_POPUP | _WS_VISIBLE,
            left,
            top,
            size,
            size,
            None,
            None,
            hinstance,
            None,
        )
        if not hwnd:
            return

        try:
            # Make pure black transparent and keep the red ring at ~82% opacity.
            user32.SetLayeredWindowAttributes(hwnd, 0x00000000, 210, _LWA_COLORKEY | _LWA_ALPHA)
            hdc = user32.GetDC(hwnd)
            if hdc:
                try:
                    black_brush = gdi32.CreateSolidBrush(0x00000000)
                    rect = wintypes.RECT(0, 0, size, size)
                    user32.FillRect(hdc, ctypes.byref(rect), black_brush)
                    gdi32.DeleteObject(black_brush)

                    # COLORREF is 0x00BBGGRR -> bright crimson red (#E53935)
                    pen = gdi32.CreatePen(_PS_SOLID, 4, 0x003539E5)
                    old_pen = gdi32.SelectObject(hdc, pen)
                    old_brush = gdi32.SelectObject(hdc, gdi32.GetStockObject(_NULL_BRUSH))
                    margin = 4
                    gdi32.Ellipse(hdc, margin, margin, size - margin, size - margin)
                    gdi32.SelectObject(hdc, old_brush)
                    gdi32.SelectObject(hdc, old_pen)
                    gdi32.DeleteObject(pen)
                finally:
                    user32.ReleaseDC(hwnd, hdc)
            time.sleep(max(0.05, duration_ms / 1000.0))
        finally:
            user32.DestroyWindow(hwnd)
