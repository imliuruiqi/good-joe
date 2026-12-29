"""Linux desktop GUI automation driver (X11 via mss+xdotool+xclip, Wayland via grim+ydotool)."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from PIL import Image

from iris.core.config import DriverConfig
from iris.core.errors import DriverError
from iris.core.geometry import clamp01, normalized_to_pixel
from iris.core.types import DisplayInfo, MouseButton, NormalizedPoint, PixelPoint, Screenshot

LinuxSessionKind = Literal["x11", "wayland"]

_XDOTOOL_BUTTON_MAP: dict[MouseButton, str] = {
    "left": "1",
    "middle": "2",
    "right": "3",
}

_YDOTOOL_BUTTON_MAP: dict[MouseButton, tuple[str, str]] = {
    "left": ("0x40", "0x80"),
    "right": ("0x41", "0x81"),
    "middle": ("0x42", "0x82"),
}

_X11_KEYSYMS: dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "space",
    "backspace": "BackSpace",
    "bs": "BackSpace",
    "back_space": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "insert": "Insert",
    "ins": "Insert",
    "home": "Home",
    "end": "End",
    "pageup": "Page_Up",
    "page_up": "Page_Up",
    "pgup": "Page_Up",
    "pagedown": "Page_Down",
    "page_down": "Page_Down",
    "pgdn": "Page_Down",
    "up": "Up",
    "arrow_up": "Up",
    "down": "Down",
    "arrow_down": "Down",
    "left": "Left",
    "arrow_left": "Left",
    "right": "Right",
    "arrow_right": "Right",
    "ctrl": "Control_L",
    "control": "Control_L",
    "lctrl": "Control_L",
    "rctrl": "Control_R",
    "alt": "Alt_L",
    "lalt": "Alt_L",
    "ralt": "Alt_R",
    "shift": "Shift_L",
    "lshift": "Shift_L",
    "rshift": "Shift_R",
    "win": "Super_L",
    "super": "Super_L",
    "meta": "Super_L",
    "cmd": "Super_L",
    "command": "Super_L",
    "lwin": "Super_L",
    "rwin": "Super_R",
    "capslock": "Caps_Lock",
    "caps_lock": "Caps_Lock",
    "numlock": "Num_Lock",
    "num_lock": "Num_Lock",
    "printscreen": "Print",
    "print_screen": "Print",
    "prtsc": "Print",
    "pause": "Pause",
    "menu": "Menu",
    "-": "minus",
    "minus": "minus",
    "=": "equal",
    "equals": "equal",
    " ": "space",
}

for _n in range(1, 13):
    _X11_KEYSYMS[f"f{_n}"] = f"F{_n}"

_MOUSE_LOC_RE = re.compile(r"X=(\d+).*Y=(\d+)", re.DOTALL)
_XRANDR_CURRENT_RE = re.compile(r"current\s+(\d+)\s*x\s*(\d+)")


def detect_linux_session(env: dict[str, str] | None = None) -> LinuxSessionKind:
    """Detect whether the active Linux desktop session is X11 or Wayland."""
    mapping = env if env is not None else dict(os.environ)
    session_type = mapping.get("XDG_SESSION_TYPE", "").strip().lower()
    if session_type == "wayland":
        return "wayland"
    if session_type == "x11":
        return "x11"
    if mapping.get("WAYLAND_DISPLAY") and not mapping.get("DISPLAY"):
        return "wayland"
    return "x11"


def resolve_linux_keysym(key: str) -> str:
    """Normalize an Iris key name into an X11 keysym accepted by `xdotool`."""
    cleaned = key.strip()
    if not cleaned:
        raise DriverError("Empty key name cannot be sent on Linux.")
    lower = cleaned.lower()
    if lower in _X11_KEYSYMS:
        return _X11_KEYSYMS[lower]
    if len(cleaned) == 1:
        return cleaned.lower() if cleaned.isascii() and cleaned.isalpha() else cleaned
    return cleaned


def parse_xdotool_mouse_location(output: str) -> PixelPoint:
    """Parse `xdotool getmouselocation --shell` output into a `PixelPoint`."""
    match = _MOUSE_LOC_RE.search(output)
    if not match:
        raise DriverError(f"Failed to parse xdotool mouse location: {output!r}")
    return PixelPoint(x=int(match.group(1)), y=int(match.group(2)))


def parse_xrandr_dimensions(output: str) -> tuple[int, int] | None:
    """Parse primary desktop dimensions from `xrandr --current` output."""
    match = _XRANDR_CURRENT_RE.search(output)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


class LinuxDriver:
    """Cross-desktop Linux GUI driver (X11 via mss+xdotool+xclip, Wayland via grim+ydotool)."""

    def __init__(
        self,
        *,
        config: DriverConfig | None = None,
        display_env: str | None = None,
        session_kind: LinuxSessionKind | None = None,
    ) -> None:
        self._config = config or DriverConfig()
        self._display_env = display_env
        self._session_kind: LinuxSessionKind = session_kind or detect_linux_session()
        self._cached_display: DisplayInfo | None = None

    @property
    def session_kind(self) -> LinuxSessionKind:
        """Return detected Linux display server type (`x11` or `wayland`)."""
        return self._session_kind

    @property
    def capture_backend(self) -> str:
        """Return active screen capture backend label."""
        return "grim" if self._session_kind == "wayland" else "mss"

    def _cmd_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self._display_env:
            env["DISPLAY"] = self._display_env
        return env

    def _require_tool(self, name: str, install_hint: str) -> str:
        found = shutil.which(name)
        if not found:
            raise DriverError(
                f"Required Linux GUI tool `{name}` not found on PATH. "
                f"Install it with: {install_hint}"
            )
        return found

    def _run_cmd_sync(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout_s: float = 15.0,
    ) -> str:
        proc = subprocess.run(
            args,
            input=input_bytes,
            capture_output=True,
            timeout=timeout_s,
            env=self._cmd_env(),
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            out = proc.stdout.decode("utf-8", errors="replace").strip()
            raise DriverError(
                f"Linux command `{args[0]}` failed ({proc.returncode}): {err or out}"
            )
        return proc.stdout.decode("utf-8", errors="replace")

    async def _run_cmd(
        self,
        args: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout_s: float = 15.0,
    ) -> str:
        return await asyncio.to_thread(
            self._run_cmd_sync, args, input_bytes=input_bytes, timeout_s=timeout_s
        )

    def display_info(self) -> DisplayInfo:
        """Return primary display geometry for the active Linux session."""
        if self._cached_display is not None:
            return self._cached_display
        if self._session_kind == "x11":
            try:
                import mss

                with mss.mss() as sct:
                    mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                    info = DisplayInfo(
                        name=f"linux-x11:{self._display_env or os.environ.get('DISPLAY', ':0')}",
                        width=int(mon["width"]),
                        height=int(mon["height"]),
                        left=int(mon.get("left", 0)),
                        top=int(mon.get("top", 0)),
                        scale_factor=1.0,
                        is_primary=True,
                    )
                    self._cached_display = info
                    return info
            except Exception:
                pass
        if shutil.which("xrandr"):
            try:
                out = self._run_cmd_sync(["xrandr", "--current"], timeout_s=5.0)
                dims = parse_xrandr_dimensions(out)
                if dims is not None:
                    info = DisplayInfo(
                        name=f"linux-{self._session_kind}",
                        width=dims[0],
                        height=dims[1],
                        scale_factor=1.0,
                        is_primary=True,
                    )
                    self._cached_display = info
                    return info
            except Exception:
                pass
        return DisplayInfo(
            name=f"linux-{self._session_kind}",
            width=1920,
            height=1080,
            scale_factor=1.0,
            is_primary=True,
        )

    def _capture_x11_sync(self) -> Screenshot:
        try:
            import mss

            with mss.mss() as sct:
                mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                raw = sct.grab(mon)
                img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                info = DisplayInfo(
                    name=f"linux-x11:{self._display_env or os.environ.get('DISPLAY', ':0')}",
                    width=img.width,
                    height=img.height,
                    left=int(mon.get("left", 0)),
                    top=int(mon.get("top", 0)),
                    scale_factor=1.0,
                    is_primary=True,
                )
                self._cached_display = info
                return Screenshot(image=img, display=info)
        except Exception as mss_exc:
            scrot = shutil.which("scrot")
            if not scrot:
                raise DriverError(
                    f"X11 screenshot via mss failed ({mss_exc}) and `scrot` is not installed."
                ) from mss_exc
            return self._capture_via_file_tool([scrot, "-z", "-o"])

    def _capture_via_file_tool(self, cmd_prefix: list[str]) -> Screenshot:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            self._run_cmd_sync([*cmd_prefix, str(tmp_path)])
            with Image.open(tmp_path) as raw:
                rgb = raw.convert("RGB")
        finally:
            tmp_path.unlink(missing_ok=True)
        info = DisplayInfo(
            name=f"linux-{self._session_kind}",
            width=rgb.width,
            height=rgb.height,
            scale_factor=1.0,
            is_primary=True,
        )
        self._cached_display = info
        return Screenshot(image=rgb, display=info)

    async def screenshot(self) -> Screenshot:
        """Capture a screenshot of the active Linux desktop."""
        if self._session_kind == "wayland":
            grim = self._require_tool("grim", "sudo apt install grim")
            return await asyncio.to_thread(self._capture_via_file_tool, [grim])
        return await asyncio.to_thread(self._capture_x11_sync)

    async def cursor_position(self) -> PixelPoint:
        """Return current cursor position in physical pixels."""
        if self._session_kind == "wayland":
            return PixelPoint(x=0, y=0)
        xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
        out = await self._run_cmd([xdotool, "getmouselocation", "--shell"])
        return parse_xdotool_mouse_location(out)

    def _to_pixel(self, point: NormalizedPoint) -> PixelPoint:
        return normalized_to_pixel(point, self.display_info().size)

    async def _post_action_pause(self) -> None:
        if self._config.post_action_delay_s > 0:
            await asyncio.sleep(self._config.post_action_delay_s)

    async def move(self, point: NormalizedPoint) -> None:
        """Move the mouse cursor to a normalized coordinate."""
        pixel = self._to_pixel(point)
        if self._session_kind == "wayland":
            ydotool = self._require_tool("ydotool", "sudo apt install ydotool")
            await self._run_cmd(
                [ydotool, "mousemove", "--absolute", "-x", str(pixel.x), "-y", str(pixel.y)]
            )
            return
        xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
        await self._run_cmd([xdotool, "mousemove", "--sync", str(pixel.x), str(pixel.y)])

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        """Click at a normalized coordinate."""
        if clicks < 1:
            raise DriverError(f"clicks must be >= 1, got {clicks}")
        pixel = self._to_pixel(point)
        if self._session_kind == "wayland":
            ydotool = self._require_tool("ydotool", "sudo apt install ydotool")
            down_code, up_code = _YDOTOOL_BUTTON_MAP[button]
            await self.move(point)
            for idx in range(clicks):
                await self._run_cmd([ydotool, "click", down_code, up_code])
                if idx + 1 < clicks and interval_s > 0:
                    await asyncio.sleep(interval_s)
        else:
            xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
            btn = _XDOTOOL_BUTTON_MAP[button]
            delay_ms = max(1, round(interval_s * 1000))
            await self._run_cmd(
                [
                    xdotool,
                    "mousemove",
                    "--sync",
                    str(pixel.x),
                    str(pixel.y),
                    "click",
                    "--repeat",
                    str(clicks),
                    "--delay",
                    str(delay_ms),
                    btn,
                ]
            )
        await self._post_action_pause()

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        """Drag smoothly from `start` to `end` in normalized coordinates."""
        p_start = self._to_pixel(start)
        p_end = self._to_pixel(end)
        steps = max(4, min(25, int(duration_s / 0.015))) if duration_s > 0 else 1
        step_sleep = duration_s / steps if duration_s > 0 else 0.0

        xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
        btn = _XDOTOOL_BUTTON_MAP[button]
        await self._run_cmd([xdotool, "mousemove", "--sync", str(p_start.x), str(p_start.y)])
        await self._run_cmd([xdotool, "mousedown", btn])
        try:
            for step in range(1, steps + 1):
                t = step / steps
                cur = self._to_pixel(
                    NormalizedPoint(
                        x=clamp01(start.x + (end.x - start.x) * t),
                        y=clamp01(start.y + (end.y - start.y) * t),
                    )
                )
                await self._run_cmd([xdotool, "mousemove", str(cur.x), str(cur.y)])
                if step_sleep > 0:
                    await asyncio.sleep(step_sleep)
            await self._run_cmd([xdotool, "mousemove", "--sync", str(p_end.x), str(p_end.y)])
        finally:
            await self._run_cmd([xdotool, "mouseup", btn])
        await self._post_action_pause()

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        """Scroll vertically (X11 buttons 4/5) and/or horizontally (buttons 6/7)."""
        if delta_y == 0 and delta_x == 0:
            return
        if point is not None:
            await self.move(point)
        xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
        if delta_y != 0:
            btn_y = "4" if delta_y > 0 else "5"
            await self._run_cmd([xdotool, "click", "--repeat", str(abs(delta_y)), btn_y])
        if delta_x != 0:
            btn_x = "7" if delta_x > 0 else "6"
            await self._run_cmd([xdotool, "click", "--repeat", str(abs(delta_x)), btn_x])
        await self._post_action_pause()

    def _run_clipboard_sync(self, args: list[str], data: bytes) -> None:
        """Write to X11/Wayland clipboard without inheriting stdout/stderr pipes.

        `xclip` and `wl-copy` fork a background selection-owner process; passing
        `capture_output=True` would keep the pipes open and hang until timeout.
        """
        proc = subprocess.run(
            args,
            input=data,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            env=self._cmd_env(),
            check=False,
        )
        if proc.returncode != 0:
            raise DriverError(f"Clipboard tool `{args[0]}` exited with code {proc.returncode}.")

    async def _set_clipboard(self, text: str) -> bool:
        data = text.encode("utf-8")
        if self._session_kind == "wayland":
            wl_copy = shutil.which("wl-copy")
            if wl_copy:
                await asyncio.to_thread(self._run_clipboard_sync, [wl_copy], data)
                return True
            return False
        xclip = shutil.which("xclip")
        if xclip:
            await asyncio.to_thread(
                self._run_clipboard_sync, [xclip, "-selection", "clipboard", "-in"], data
            )
            return True
        xsel = shutil.which("xsel")
        if xsel:
            await asyncio.to_thread(
                self._run_clipboard_sync, [xsel, "--clipboard", "--input"], data
            )
            return True
        return False

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        """Type Unicode (including Chinese/CJK) text using xclip paste or xdotool/wtype."""
        if not text:
            return
        needs_paste = paste or not text.isascii()
        if needs_paste and await self._set_clipboard(text):
            await self.press(["ctrl", "v"])
            return
        if self._session_kind == "wayland":
            wtype = self._require_tool("wtype", "sudo apt install wtype")
            await self._run_cmd([wtype, "--", text])
        else:
            xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
            delay_ms = max(1, round(interval_s * 1000)) if interval_s > 0 else 12
            await self._run_cmd(
                [xdotool, "type", "--clearmodifiers", "--delay", str(delay_ms), "--", text]
            )
        await self._post_action_pause()

    async def press(self, keys: Sequence[str]) -> None:
        """Press a single key or key chord (e.g. `['ctrl', 's']`)."""
        if not keys:
            return
        syms = [resolve_linux_keysym(k) for k in keys]
        xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
        await self._run_cmd([xdotool, "key", "--clearmodifiers", "+".join(syms)])
        await self._post_action_pause()

    async def hold_key(self, key: str, duration_s: float) -> None:
        """Hold a key down for `duration_s` seconds and then release it."""
        if duration_s < 0:
            raise DriverError(f"duration_s must be >= 0, got {duration_s}")
        sym = resolve_linux_keysym(key)
        xdotool = self._require_tool("xdotool", "sudo apt install xdotool")
        await self._run_cmd([xdotool, "keydown", sym])
        try:
            if duration_s > 0:
                await asyncio.sleep(duration_s)
        finally:
            await self._run_cmd([xdotool, "keyup", sym])
        await self._post_action_pause()

    async def wait(self, seconds: float) -> None:
        """Pause asynchronously for `seconds`."""
        await asyncio.sleep(max(0.0, seconds))
