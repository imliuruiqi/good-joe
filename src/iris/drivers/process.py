"""Cross-platform application, process, and window lifecycle helpers for QA & game testing."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from iris.core.errors import DriverError

_SW_RESTORE = 9


def launch_app(target: str, *, args: Sequence[str] = ()) -> dict[str, Any]:
    """Launch an executable, desktop shortcut (`.lnk`/`.url`), or URI scheme (`steam://...`)."""
    cleaned = target.strip()
    if not cleaned:
        raise DriverError("`launch_app()` requires a non-empty target path, command, or URI.")

    lower = cleaned.lower()
    is_shell_target = (
        lower.endswith((".lnk", ".url"))
        or "://" in cleaned
        or (
            sys.platform == "win32"
            and not args
            and Path(cleaned).is_file()
            and lower.endswith(".appref-ms")
        )
    )

    if sys.platform == "win32" and is_shell_target and not args:
        try:
            os.startfile(cleaned)
        except OSError as exc:
            raise DriverError(f"Failed to launch {cleaned!r} via Windows shell: {exc}") from exc
        return {"launched": cleaned, "method": "shell", "pid": None}

    try:
        proc = subprocess.Popen([cleaned, *args])
    except OSError as exc:
        raise DriverError(f"Failed to spawn process {cleaned!r}: {exc}") from exc
    return {"launched": cleaned, "method": "process", "pid": proc.pid}


def is_process_running(process_name: str) -> bool:
    """Return True if a process matching `process_name` (e.g. `'Overcooked2.exe'`) is running."""
    name = process_name.strip()
    if not name:
        return False

    if os.name == "nt":
        proc = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return name.lower() in proc.stdout.lower()

    proc = subprocess.run(["pgrep", "-f", name], capture_output=True, text=True, check=False)
    return proc.returncode == 0


def close_process(process_name: str, *, force: bool = False) -> bool:
    """Close processes matching `process_name`; returns True if closed or not running."""
    name = process_name.strip()
    if not name:
        raise DriverError("`close_process()` requires a non-empty process_name.")
    if not is_process_running(name):
        return True

    if os.name == "nt":
        cmd = ["taskkill", *(["/F"] if force else []), "/IM", name]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc.returncode == 0

    sig = "-9" if force else "-15"
    proc = subprocess.run(["pkill", sig, "-f", name], capture_output=True, text=True, check=False)
    return proc.returncode == 0


class _WinRect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def _find_visible_window(title_substring: str) -> tuple[int, str] | None:
    needle = title_substring.strip().lower()
    if not needle or sys.platform != "win32":
        return None

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    matched: list[tuple[int, str]] = []
    enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        if needle in title.lower():
            matched.append((hwnd, title))
            return False
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return matched[0] if matched else None


def get_window_rect(title_substring: str) -> tuple[int, int, int, int] | None:
    """Return `(left, top, right, bottom)` screen pixel rect for the first matching window."""
    found = _find_visible_window(title_substring)
    if found is None or sys.platform != "win32":
        return None
    hwnd, _ = found
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    rect = _WinRect()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    if rect.right <= rect.left or rect.bottom <= rect.top:
        return None
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def focus_window(title_substring: str) -> str | None:
    """Bring the first visible window whose title contains `title_substring` to the foreground.

    Returns the matched window title, or `None` if no matching window is found.
    """
    found = _find_visible_window(title_substring)
    if found is None or sys.platform != "win32":
        return None
    hwnd, title = found
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, _SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
    return title
