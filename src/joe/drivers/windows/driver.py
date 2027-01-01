"""Windows primary-display automation driver using Win32 SendInput and mss."""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import sys
import time
from collections.abc import Sequence
from ctypes import wintypes
from typing import Any

from PIL import Image

from joe.core.config import DriverConfig
from joe.core.errors import DriverError, ElevatedWindowError, UnsupportedPlatformError
from joe.core.geometry import normalized_to_display_pixel, pixel_to_win32_absolute
from joe.core.types import DisplayInfo, MouseButton, NormalizedPoint, PixelPoint, Screenshot
from joe.drivers.base import assert_not_in_fail_safe_corner
from joe.drivers.windows.capture import WindowsScreenCapturer
from joe.drivers.windows.overlay import flash_click_highlight
from joe.drivers.windows.win32_types import (
    CF_UNICODETEXT,
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    ERROR_ACCESS_DENIED,
    EXTENDED_VKS,
    GMEM_MOVEABLE,
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    KEY_NAME_TO_VK,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    MDT_EFFECTIVE_DPI,
    MONITOR_DEFAULTTOPRIMARY,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_HWHEEL,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_VIRTUALDESK,
    MOUSEEVENTF_WHEEL,
    PROCESS_QUERY_LIMITED_INFORMATION,
    SM_CXVIRTUALSCREEN,
    SM_CYVIRTUALSCREEN,
    SM_XVIRTUALSCREEN,
    SM_YVIRTUALSCREEN,
    TOKEN_ELEVATION_CLASS,
    TOKEN_QUERY,
    WHEEL_DELTA,
    InputUnion,
    KeybdInput,
    MouseInput,
    TokenElevation,
    Win32Input,
    resolve_button_flags,
    resolve_virtual_key,
)


class WindowsDriver:
    """Windows implementation of `Driver` targeting the primary monitor.

    Features:
    - Per-Monitor DPI Awareness v2 so screenshots and mouse inputs share physical pixel coordinates.
    - Pure Win32 `SendInput` (absolute virtual-desktop coordinates + Unicode key injection).
    - Optional clipboard paste fallback for long strings or non-Unicode-aware controls.
    - Fail-safe corner guard and UAC/elevated window detection.
    """

    _config: DriverConfig
    _user32: Any
    _kernel32: Any
    _advapi32: Any
    _shcore: Any
    _self_elevated: bool
    _capturer: WindowsScreenCapturer

    def __init__(self, config: DriverConfig | None = None) -> None:
        if sys.platform != "win32":
            raise UnsupportedPlatformError(
                f"WindowsDriver requires Windows (win32), current platform is {sys.platform!r}."
            )
        self._config = config or DriverConfig()
        windll: Any = getattr(ctypes, "windll", None)
        if windll is None:
            raise UnsupportedPlatformError("ctypes.windll is unavailable on this platform.")
        self._user32: Any = windll.user32
        self._kernel32: Any = windll.kernel32
        self._advapi32: Any = windll.advapi32
        self._shcore: Any = getattr(windll, "shcore", None)
        self._configure_win32_prototypes()
        self._enable_dpi_awareness()
        self._self_elevated: bool = self._is_current_process_elevated()
        self._capturer = WindowsScreenCapturer(backend=self._config.capture_backend)

    @property
    def capture_backend(self) -> str:
        """Return the active screen capture backend (`dxgi` or `gdi`)."""
        return self._capturer.active_backend

    def close(self) -> None:
        """Release underlying DXGI/GDI capture resources."""
        self._capturer.close()

    def __enter__(self) -> WindowsDriver:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _configure_win32_prototypes(self) -> None:
        self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(Win32Input), ctypes.c_int]
        self._user32.SendInput.restype = wintypes.UINT
        self._user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        self._user32.GetCursorPos.restype = wintypes.BOOL
        self._user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        self._user32.GetSystemMetrics.restype = ctypes.c_int
        self._user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self._user32.WindowFromPoint.restype = wintypes.HWND
        self._user32.GetWindowThreadProcessId.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.OpenClipboard.argtypes = [wintypes.HWND]
        self._user32.OpenClipboard.restype = wintypes.BOOL
        self._user32.CloseClipboard.argtypes = []
        self._user32.CloseClipboard.restype = wintypes.BOOL
        self._user32.EmptyClipboard.argtypes = []
        self._user32.EmptyClipboard.restype = wintypes.BOOL
        self._user32.GetClipboardData.argtypes = [wintypes.UINT]
        self._user32.GetClipboardData.restype = wintypes.HANDLE
        self._user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        self._user32.SetClipboardData.restype = wintypes.HANDLE

        self._kernel32.GetCurrentProcess.argtypes = []
        self._kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        self._kernel32.GetCurrentProcessId.argtypes = []
        self._kernel32.GetCurrentProcessId.restype = wintypes.DWORD
        self._kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel32.CloseHandle.restype = wintypes.BOOL
        self._kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        self._kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        self._kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalLock.restype = ctypes.c_void_p
        self._kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalUnlock.restype = wintypes.BOOL
        self._kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        self._kernel32.GlobalFree.restype = wintypes.HGLOBAL

        self._advapi32.OpenProcessToken.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.HANDLE),
        ]
        self._advapi32.OpenProcessToken.restype = wintypes.BOOL
        self._advapi32.GetTokenInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self._advapi32.GetTokenInformation.restype = wintypes.BOOL

    def _enable_dpi_awareness(self) -> None:
        try:
            self._user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            self._user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
            self._user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
        except AttributeError:
            if self._shcore is not None:
                with contextlib.suppress(OSError):
                    self._shcore.SetProcessDpiAwareness(2)

    def _query_primary_scale_factor(self) -> float:
        with contextlib.suppress(AttributeError, OSError):
            if self._shcore is not None:
                hmon = self._user32.MonitorFromPoint(wintypes.POINT(0, 0), MONITOR_DEFAULTTOPRIMARY)
                dpi_x = wintypes.UINT(0)
                dpi_y = wintypes.UINT(0)
                hr = self._shcore.GetDpiForMonitor(
                    wintypes.HMONITOR(hmon),
                    MDT_EFFECTIVE_DPI,
                    ctypes.byref(dpi_x),
                    ctypes.byref(dpi_y),
                )
                if hr == 0 and dpi_x.value > 0:
                    return float(dpi_x.value) / 96.0

        with contextlib.suppress(AttributeError, OSError):
            sys_dpi = int(self._user32.GetDpiForSystem())
            if sys_dpi > 0:
                return float(sys_dpi) / 96.0
        return 1.0

    def _is_process_handle_elevated(self, process_handle: Any) -> bool | None:
        token = wintypes.HANDLE()
        if not self._advapi32.OpenProcessToken(process_handle, TOKEN_QUERY, ctypes.byref(token)):
            return None
        try:
            elevation = TokenElevation()
            ret_len = wintypes.DWORD(0)
            ok = self._advapi32.GetTokenInformation(
                token,
                TOKEN_ELEVATION_CLASS,
                ctypes.byref(elevation),
                ctypes.sizeof(elevation),
                ctypes.byref(ret_len),
            )
            return bool(elevation.TokenIsElevated) if ok else None
        finally:
            self._kernel32.CloseHandle(token)

    def _is_current_process_elevated(self) -> bool:
        return bool(self._is_process_handle_elevated(self._kernel32.GetCurrentProcess()))

    def _check_target_window_elevation(self, point: PixelPoint) -> None:
        if not self._config.check_elevated_window or self._self_elevated:
            return

        hwnd = self._user32.WindowFromPoint(wintypes.POINT(point.x, point.y))
        if not hwnd:
            return

        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0 or pid.value == int(self._kernel32.GetCurrentProcessId()):
            return

        proc = self._kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not proc:
            assert sys.platform == "win32"
            if ctypes.get_last_error() == ERROR_ACCESS_DENIED:
                raise ElevatedWindowError(
                    f"Target window at ({point.x}, {point.y}) belongs to protected/elevated "
                    f"process PID {pid.value}. Run Joe with matching privileges to interact."
                )
            return

        try:
            if self._is_process_handle_elevated(proc) is True:
                raise ElevatedWindowError(
                    f"Target window at ({point.x}, {point.y}) (PID {pid.value}) is elevated "
                    "(Administrator/UAC). Standard-privilege processes cannot inject input into it."
                )
        finally:
            self._kernel32.CloseHandle(proc)

    def _get_cursor_pos_sync(self) -> PixelPoint:
        pt = wintypes.POINT()
        if not self._user32.GetCursorPos(ctypes.byref(pt)):
            raise DriverError("Win32 GetCursorPos failed.")
        return PixelPoint(x=int(pt.x), y=int(pt.y))

    def _virtual_screen_bounds(self) -> tuple[int, int, int, int]:
        return (
            int(self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)),
            int(self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)),
        )

    def _send_inputs(self, inputs: list[Win32Input]) -> None:
        if not inputs:
            return
        buf = (Win32Input * len(inputs))(*inputs)
        sent = int(self._user32.SendInput(len(inputs), buf, ctypes.sizeof(Win32Input)))
        if sent != len(inputs):
            raise DriverError(
                f"Win32 SendInput injected {sent}/{len(inputs)} events "
                "(input may have been blocked by UIPI/UAC)."
            )

    def _make_mouse_move(self, pixel: PixelPoint) -> Win32Input:
        vx, vy, vw, vh = self._virtual_screen_bounds()
        abs_x, abs_y = pixel_to_win32_absolute(
            pixel,
            virtual_left=vx,
            virtual_top=vy,
            virtual_width=vw,
            virtual_height=vh,
        )
        return Win32Input(
            type=INPUT_MOUSE,
            union=InputUnion(
                mi=MouseInput(
                    dx=abs_x,
                    dy=abs_y,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )

    def _make_mouse_event(self, flags: int, mouse_data: int = 0) -> Win32Input:
        return Win32Input(
            type=INPUT_MOUSE,
            union=InputUnion(
                mi=MouseInput(
                    dx=0,
                    dy=0,
                    mouseData=mouse_data & 0xFFFFFFFF,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )

    def _make_vk_event(self, vk: int, *, key_up: bool = False) -> Win32Input:
        flags = (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0) | (
            KEYEVENTF_KEYUP if key_up else 0
        )
        return Win32Input(
            type=INPUT_KEYBOARD,
            union=InputUnion(ki=KeybdInput(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)),
        )

    def _make_unicode_event(self, code_unit: int, *, key_up: bool = False) -> Win32Input:
        flags = KEYEVENTF_UNICODE | (KEYEVENTF_KEYUP if key_up else 0)
        return Win32Input(
            type=INPUT_KEYBOARD,
            union=InputUnion(
                ki=KeybdInput(wVk=0, wScan=code_unit, dwFlags=flags, time=0, dwExtraInfo=0)
            ),
        )

    def is_escape_pressed(self) -> bool:
        """Return True if the global Escape key is currently pressed."""
        return bool(int(self._user32.GetAsyncKeyState(0x1B)) & 0x8000)

    def _guard_fail_safe(self) -> None:
        assert_not_in_fail_safe_corner(
            self._get_cursor_pos_sync(),
            self.display_info(),
            self._config.fail_safe,
        )

    async def _post_action_pause(self) -> None:
        if self._config.post_action_delay_s > 0:
            await asyncio.sleep(self._config.post_action_delay_s)

    def _get_clipboard_text(self) -> str | None:
        if not self._user32.OpenClipboard(None):
            return None
        try:
            handle = self._user32.GetClipboardData(CF_UNICODETEXT)
            if not handle:
                return None
            ptr = self._kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                return ctypes.wstring_at(ptr)
            finally:
                self._kernel32.GlobalUnlock(handle)
        finally:
            self._user32.CloseClipboard()

    def _set_clipboard_text(self, text: str) -> None:
        encoded = text.encode("utf-16-le") + b"\x00\x00"
        for _ in range(5):
            if self._user32.OpenClipboard(None):
                break
            time.sleep(0.02)
        else:
            raise DriverError("Failed to open Windows clipboard.")

        hmem = self._kernel32.GlobalAlloc(GMEM_MOVEABLE, len(encoded))
        if not hmem:
            self._user32.CloseClipboard()
            raise DriverError("GlobalAlloc failed while setting clipboard text.")

        ptr = self._kernel32.GlobalLock(hmem)
        if not ptr:
            self._kernel32.GlobalFree(hmem)
            self._user32.CloseClipboard()
            raise DriverError("GlobalLock failed while setting clipboard text.")

        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            self._kernel32.GlobalUnlock(hmem)

        try:
            self._user32.EmptyClipboard()
            if not self._user32.SetClipboardData(CF_UNICODETEXT, hmem):
                self._kernel32.GlobalFree(hmem)
                raise DriverError("SetClipboardData failed.")
        finally:
            self._user32.CloseClipboard()

    # -----------------------------------------------------------------------
    # Driver Protocol Implementation
    # -----------------------------------------------------------------------

    def display_info(self) -> DisplayInfo:
        """Return primary monitor geometry and effective DPI scale factor."""
        mon = self._capturer.primary_monitor()
        return DisplayInfo(
            name="primary",
            width=mon["width"],
            height=mon["height"],
            left=mon["left"],
            top=mon["top"],
            scale_factor=self._query_primary_scale_factor(),
            is_primary=True,
        )

    def _capture_sync(self) -> Screenshot:
        rgb, mon = self._capturer.capture_rgb()
        image = Image.fromarray(rgb, mode="RGB")
        display = DisplayInfo(
            name="primary",
            width=mon["width"],
            height=mon["height"],
            left=mon["left"],
            top=mon["top"],
            scale_factor=self._query_primary_scale_factor(),
            is_primary=True,
        )
        return Screenshot(image=image, display=display, _rgb_cache=rgb)

    async def screenshot(self) -> Screenshot:
        return await asyncio.to_thread(self._capture_sync)

    async def cursor_position(self) -> PixelPoint:
        return await asyncio.to_thread(self._get_cursor_pos_sync)

    def _move_sync(self, point: NormalizedPoint) -> None:
        self._guard_fail_safe()
        pixel = normalized_to_display_pixel(point, self.display_info())
        self._send_inputs([self._make_mouse_move(pixel)])

    async def move(self, point: NormalizedPoint) -> None:
        await asyncio.to_thread(self._move_sync, point)

    def _click_sync(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton,
        clicks: int,
        interval_s: float,
    ) -> None:
        if clicks < 1:
            raise DriverError(f"clicks must be >= 1, got {clicks}")
        self._guard_fail_safe()
        pixel = normalized_to_display_pixel(point, self.display_info())
        self._check_target_window_elevation(pixel)
        if self._config.highlight_clicks:
            flash_click_highlight(
                pixel.x,
                pixel.y,
                duration_ms=self._config.highlight_duration_ms,
            )

        down_flag, up_flag = resolve_button_flags(button)
        self._send_inputs([self._make_mouse_move(pixel)])
        for idx in range(clicks):
            self._send_inputs([self._make_mouse_event(down_flag), self._make_mouse_event(up_flag)])
            if idx < clicks - 1 and interval_s > 0:
                time.sleep(interval_s)

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        await asyncio.to_thread(
            self._click_sync, point, button=button, clicks=clicks, interval_s=interval_s
        )
        await self._post_action_pause()

    def _drag_sync(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton,
        duration_s: float,
    ) -> None:
        self._guard_fail_safe()
        display = self.display_info()
        start_px = normalized_to_display_pixel(start, display)
        end_px = normalized_to_display_pixel(end, display)
        self._check_target_window_elevation(start_px)

        down_flag, up_flag = resolve_button_flags(button)
        steps = max(4, int(duration_s / 0.015))
        step_sleep = duration_s / steps if duration_s > 0 else 0.0

        self._send_inputs([self._make_mouse_move(start_px), self._make_mouse_event(down_flag)])
        try:
            for i in range(1, steps + 1):
                self._guard_fail_safe()
                t = i / float(steps)
                cur = PixelPoint(
                    x=round(start_px.x + (end_px.x - start_px.x) * t),
                    y=round(start_px.y + (end_px.y - start_px.y) * t),
                )
                self._send_inputs([self._make_mouse_move(cur)])
                if step_sleep > 0:
                    time.sleep(step_sleep)
        finally:
            self._send_inputs([self._make_mouse_event(up_flag)])

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        await asyncio.to_thread(
            self._drag_sync, start, end, button=button, duration_s=duration_s
        )
        await self._post_action_pause()

    def _scroll_sync(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None,
        delta_x: int,
    ) -> None:
        self._guard_fail_safe()
        events: list[Win32Input] = []
        if point is not None:
            pixel = normalized_to_display_pixel(point, self.display_info())
            self._check_target_window_elevation(pixel)
            events.append(self._make_mouse_move(pixel))
        if delta_y != 0:
            events.append(self._make_mouse_event(MOUSEEVENTF_WHEEL, delta_y * WHEEL_DELTA))
        if delta_x != 0:
            events.append(self._make_mouse_event(MOUSEEVENTF_HWHEEL, delta_x * WHEEL_DELTA))
        self._send_inputs(events)

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        await asyncio.to_thread(self._scroll_sync, delta_y, point=point, delta_x=delta_x)
        await self._post_action_pause()

    def _press_sync(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        self._guard_fail_safe()
        vks = [resolve_virtual_key(k) for k in keys]
        events = [self._make_vk_event(vk, key_up=False) for vk in vks]
        events.extend(self._make_vk_event(vk, key_up=True) for vk in reversed(vks))
        self._send_inputs(events)

    def _type_text_sync(self, text: str, *, paste: bool, interval_s: float) -> None:
        if not text:
            return
        self._guard_fail_safe()
        if paste:
            previous = self._get_clipboard_text()
            self._set_clipboard_text(text)
            try:
                self._press_sync(["ctrl", "v"])
                time.sleep(0.05)
            finally:
                if previous is not None:
                    with contextlib.suppress(DriverError):
                        self._set_clipboard_text(previous)
            return

        for ch in text:
            self._guard_fail_safe()
            if ch == "\r":
                continue
            if ch in ("\n", "\t"):
                vk = KEY_NAME_TO_VK["enter" if ch == "\n" else "tab"]
                self._send_inputs(
                    [self._make_vk_event(vk, key_up=False), self._make_vk_event(vk, key_up=True)]
                )
            else:
                utf16_bytes = ch.encode("utf-16-le")
                units = [
                    int.from_bytes(utf16_bytes[i : i + 2], "little")
                    for i in range(0, len(utf16_bytes), 2)
                ]
                self._send_inputs(
                    [self._make_unicode_event(u, key_up=False) for u in units]
                    + [self._make_unicode_event(u, key_up=True) for u in units]
                )

            if interval_s > 0:
                time.sleep(interval_s)

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        await asyncio.to_thread(self._type_text_sync, text, paste=paste, interval_s=interval_s)
        await self._post_action_pause()

    async def press(self, keys: Sequence[str]) -> None:
        await asyncio.to_thread(self._press_sync, keys)
        await self._post_action_pause()

    def _hold_key_sync(self, key: str, duration_s: float) -> None:
        self._guard_fail_safe()
        vk = resolve_virtual_key(key)
        self._send_inputs([self._make_vk_event(vk, key_up=False)])
        try:
            if duration_s > 0:
                time.sleep(duration_s)
        finally:
            self._send_inputs([self._make_vk_event(vk, key_up=True)])

    async def hold_key(self, key: str, duration_s: float = 0.5) -> None:
        """Press and hold a single key for `duration_s` seconds (useful for games/scrolling)."""
        await asyncio.to_thread(self._hold_key_sync, key, max(0.0, duration_s))
        await self._post_action_pause()

    async def wait(self, seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)


__all__ = ["WindowsDriver", "resolve_virtual_key"]
