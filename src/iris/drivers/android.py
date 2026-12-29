"""Android GUI automation driver powered by ADB (zero extra Python dependencies)."""

from __future__ import annotations

import asyncio
import base64
import re
import shutil
import subprocess
from collections.abc import Sequence
from io import BytesIO

from PIL import Image
from pydantic import BaseModel, ConfigDict

from iris.core.config import DriverConfig
from iris.core.errors import DriverError
from iris.core.geometry import clamp01, normalized_to_pixel
from iris.core.types import DisplayInfo, MouseButton, NormalizedPoint, PixelPoint, Screenshot

_WM_SIZE_RE = re.compile(r"(Physical|Override)\s+size:\s*(\d+)x(\d+)", re.IGNORECASE)
_WM_DENSITY_RE = re.compile(r"(Physical|Override)\s+density:\s*(\d+)", re.IGNORECASE)
_TCP_SERIAL_RE = re.compile(r"^[A-Za-z0-9._-]+:\d{1,5}$")
_SHELL_SPECIAL_CHARS = set('&|;<>()$`\\"\'*?[]~#!{}')

_ANDROID_KEYCODES: dict[str, str] = {
    "home": "KEYCODE_HOME",
    "back": "KEYCODE_BACK",
    "recent": "KEYCODE_APP_SWITCH",
    "recents": "KEYCODE_APP_SWITCH",
    "app_switch": "KEYCODE_APP_SWITCH",
    "overview": "KEYCODE_APP_SWITCH",
    "power": "KEYCODE_POWER",
    "volume_up": "KEYCODE_VOLUME_UP",
    "vol_up": "KEYCODE_VOLUME_UP",
    "volume_down": "KEYCODE_VOLUME_DOWN",
    "vol_down": "KEYCODE_VOLUME_DOWN",
    "mute": "KEYCODE_VOLUME_MUTE",
    "enter": "KEYCODE_ENTER",
    "return": "KEYCODE_ENTER",
    "tab": "KEYCODE_TAB",
    "space": "KEYCODE_SPACE",
    "backspace": "KEYCODE_DEL",
    "del": "KEYCODE_DEL",
    "delete": "KEYCODE_FORWARD_DEL",
    "esc": "KEYCODE_ESCAPE",
    "escape": "KEYCODE_ESCAPE",
    "up": "KEYCODE_DPAD_UP",
    "down": "KEYCODE_DPAD_DOWN",
    "left": "KEYCODE_DPAD_LEFT",
    "right": "KEYCODE_DPAD_RIGHT",
    "page_up": "KEYCODE_PAGE_UP",
    "pageup": "KEYCODE_PAGE_UP",
    "page_down": "KEYCODE_PAGE_DOWN",
    "pagedown": "KEYCODE_PAGE_DOWN",
    "menu": "KEYCODE_MENU",
    "search": "KEYCODE_SEARCH",
    "camera": "KEYCODE_CAMERA",
    "ctrl": "KEYCODE_CTRL_LEFT",
    "control": "KEYCODE_CTRL_LEFT",
    "alt": "KEYCODE_ALT_LEFT",
    "shift": "KEYCODE_SHIFT_LEFT",
    "meta": "KEYCODE_META_LEFT",
    "win": "KEYCODE_META_LEFT",
    "paste": "KEYCODE_PASTE",
    "copy": "KEYCODE_COPY",
    "cut": "KEYCODE_CUT",
}


class AdbDevice(BaseModel):
    """Metadata for a connected Android device reported by `adb devices -l`."""

    model_config = ConfigDict(frozen=True)

    serial: str
    state: str
    model: str | None = None
    device: str | None = None
    transport_id: str | None = None


def parse_adb_devices(output: str) -> list[AdbDevice]:
    """Parse stdout from `adb devices -l` into structured `AdbDevice` entries."""
    devices: list[AdbDevice] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("List of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        extras: dict[str, str] = {}
        for token in parts[2:]:
            if ":" in token:
                k, v = token.split(":", 1)
                extras[k] = v
        devices.append(
            AdbDevice(
                serial=serial,
                state=state,
                model=extras.get("model"),
                device=extras.get("device"),
                transport_id=extras.get("transport_id"),
            )
        )
    return devices


def parse_wm_size(output: str) -> tuple[int, int]:
    """Parse `adb shell wm size` output, preferring Override size over Physical size."""
    physical: tuple[int, int] | None = None
    override: tuple[int, int] | None = None
    for match in _WM_SIZE_RE.finditer(output):
        kind = match.group(1).lower()
        dims = (int(match.group(2)), int(match.group(3)))
        if kind == "override":
            override = dims
        else:
            physical = dims
    resolved = override or physical
    if resolved is None:
        raise DriverError(f"Could not parse Android screen size from `wm size` output: {output!r}")
    return resolved


def parse_wm_density(output: str) -> int:
    """Parse `adb shell wm density` output, preferring Override density (default 160)."""
    physical: int | None = None
    override: int | None = None
    for match in _WM_DENSITY_RE.finditer(output):
        kind = match.group(1).lower()
        val = int(match.group(2))
        if kind == "override":
            override = val
        else:
            physical = val
    return override or physical or 160


def escape_adb_input_text(text: str) -> str:
    """Escape ASCII text for `adb shell input text <arg>`."""
    out: list[str] = []
    for ch in text:
        if ch == " ":
            out.append("%s")
        elif ch in _SHELL_SPECIAL_CHARS:
            out.append(f"\\{ch}")
        else:
            out.append(ch)
    return "".join(out)


def resolve_android_keycode(key: str) -> str:
    """Resolve an Iris key name (or Android KEYCODE_* / numeric code) to an Android keycode."""
    cleaned = key.strip()
    if not cleaned:
        raise DriverError("Empty key name cannot be sent via ADB.")
    upper = cleaned.upper()
    if upper.startswith("KEYCODE_"):
        return upper
    lower = cleaned.lower()
    if lower in _ANDROID_KEYCODES:
        return _ANDROID_KEYCODES[lower]
    if len(cleaned) == 1:
        if "a" <= lower <= "z":
            return f"KEYCODE_{upper}"
        if "0" <= cleaned <= "9":
            return f"KEYCODE_{cleaned}"
    if cleaned.isdigit():
        return cleaned
    raise DriverError(
        f"Unsupported Android key {key!r}. Use standard names (back, home, recent, enter, ...) "
        "or an explicit Android KEYCODE_* constant."
    )


def list_adb_devices(
    adb_path: str = "adb",
    *,
    server_port: int | None = None,
) -> list[AdbDevice]:
    """Synchronously list connected ADB devices."""
    resolved_adb = shutil.which(adb_path) or adb_path
    cmd = [resolved_adb, *(["-P", str(server_port)] if server_port else []), "devices", "-l"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except FileNotFoundError as exc:
        raise DriverError(
            f"ADB executable {adb_path!r} not found. Install Android Platform Tools "
            "or set IRIS_ADB_PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise DriverError(
            "Timed out running `adb devices -l` (check if port 5037 is occupied; "
            "set IRIS_ADB_SERVER_PORT / ANDROID_ADB_SERVER_PORT=5038 to use an alternate port)."
        ) from exc

    if proc.returncode != 0:
        err = proc.stderr.strip()
        raise DriverError(f"`adb devices -l` failed (exit {proc.returncode}): {err}")
    return parse_adb_devices(proc.stdout)


def is_adb_tcp_serial(serial: str) -> bool:
    """Return True when `serial` is a remote TCP endpoint like `192.168.1.50:5555`."""
    return bool(_TCP_SERIAL_RE.match(serial.strip()))


def adb_connect(
    endpoint: str,
    *,
    adb_path: str = "adb",
    server_port: int | None = None,
    timeout_s: float = 10.0,
) -> str:
    """Connect ADB to a remote TCP Android endpoint (e.g. redroid, Cuttlefish, STF, Sonic)."""
    resolved = shutil.which(adb_path) or adb_path
    cmd = [resolved]
    if server_port is not None:
        cmd.extend(["-P", str(server_port)])
    cmd.extend(["connect", endpoint])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise DriverError(f"ADB executable {adb_path!r} not found.") from exc
    except subprocess.TimeoutExpired as exc:
        raise DriverError(f"Timed out running `adb connect {endpoint}`.") from exc

    combined = (proc.stdout + "\n" + proc.stderr).strip()
    lower = combined.lower()
    if proc.returncode != 0 or ("unable to connect" in lower or "cannot connect" in lower):
        raise DriverError(f"`adb connect {endpoint}` failed: {combined}")
    return combined


class AndroidDriver:
    """Pure-vision Android automation driver using Android Debug Bridge (`adb`).

    Implements the Iris `Driver` Protocol in `[0.0, 1.0]` normalized screen coordinates:
    - `screenshot()` via `adb exec-out screencap -p`
    - `click()` via `adb shell input tap` (and `button='right'` -> long press via `input swipe`)
    - `drag()` / `scroll()` via `adb shell input swipe`
    - `type_text()` via `adb shell input text` (ASCII) or ADBKeyboard `ADB_INPUT_B64` (Unicode/CJK)
    - `press()` via `adb shell input keyevent` / `keycombination`
    """

    supports_cursor_takeover: bool = False

    def __init__(
        self,
        *,
        serial: str | None = None,
        adb_path: str = "adb",
        server_port: int | None = None,
        config: DriverConfig | None = None,
        command_timeout_s: float = 15.0,
        long_press_ms: int = 600,
        auto_connect_tcp: bool = True,
    ) -> None:
        self._adb_path = shutil.which(adb_path) or adb_path
        self._serial = serial
        self._server_port = server_port
        self._config = config or DriverConfig()
        self._command_timeout_s = command_timeout_s
        self._long_press_ms = long_press_ms
        self._auto_connect_tcp = auto_connect_tcp
        self._tcp_connected = False
        self._cached_display: DisplayInfo | None = None
        self._last_touch = PixelPoint(x=0, y=0)

    @property
    def serial(self) -> str:
        """Return the active device serial, auto-connecting remote TCP endpoints when needed."""
        if self._serial is None:
            self._serial = self._resolve_default_serial()
        elif self._auto_connect_tcp and not self._tcp_connected and is_adb_tcp_serial(self._serial):
            adb_connect(
                self._serial,
                adb_path=self._adb_path,
                server_port=self._server_port,
                timeout_s=min(10.0, self._command_timeout_s),
            )
            self._tcp_connected = True
        return self._serial

    def _resolve_default_serial(self) -> str:
        devices = list_adb_devices(self._adb_path, server_port=self._server_port)
        online = [d for d in devices if d.state == "device"]
        if not online:
            if devices:
                states = ", ".join(f"{d.serial}({d.state})" for d in devices)
                raise DriverError(
                    f"No online Android device found (detected: {states}). "
                    "Accept the USB debugging prompt on the device."
                )
            raise DriverError(
                "No Android devices connected via ADB. Connect a device with USB debugging "
                "enabled or start an Android emulator."
            )
        if len(online) > 1:
            serials = ", ".join(d.serial for d in online)
            raise DriverError(
                f"Multiple Android devices connected ({serials}). "
                "Specify `serial=...` / `--adb-serial` / `IRIS_ADB_SERIAL`."
            )
        return online[0].serial

    def _base_cmd(self) -> list[str]:
        port_args = ["-P", str(self._server_port)] if self._server_port else []
        return [self._adb_path, *port_args, "-s", self.serial]

    def _run_adb_sync(self, *args: str) -> bytes:
        cmd = [*self._base_cmd(), *args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=self._command_timeout_s,
                check=False,
            )
        except FileNotFoundError as exc:
            raise DriverError(
                f"ADB executable {self._adb_path!r} not found. Install Android Platform Tools."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise DriverError(
                f"ADB command timed out after {self._command_timeout_s}s: {cmd}"
            ) from exc

        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="replace").strip()
            raise DriverError(f"ADB command failed (exit {proc.returncode}): {stderr or cmd}")
        return proc.stdout

    async def _run_adb(self, *args: str) -> bytes:
        cmd = [*self._base_cmd(), *args]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise DriverError(
                f"ADB executable {self._adb_path!r} not found. Install Android Platform Tools."
            ) from exc

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=self._command_timeout_s
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise DriverError(
                f"ADB command timed out after {self._command_timeout_s}s: {cmd}"
            ) from exc

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            raise DriverError(f"ADB command failed (exit {proc.returncode}): {err_msg or cmd}")
        return stdout

    async def _post_action_pause(self) -> None:
        if self._config.post_action_delay_s > 0:
            await asyncio.sleep(self._config.post_action_delay_s)

    def _to_pixel(self, point: NormalizedPoint) -> PixelPoint:
        info = self.display_info()
        return normalized_to_pixel(point, info.size)

    # -----------------------------------------------------------------------
    # Driver Protocol Implementation
    # -----------------------------------------------------------------------

    def display_info(self) -> DisplayInfo:
        """Query (and cache) Android display resolution and DPI scale factor."""
        if self._cached_display is not None:
            return self._cached_display
        size_out = self._run_adb_sync("shell", "wm", "size").decode("utf-8", errors="replace")
        density_out = self._run_adb_sync("shell", "wm", "density").decode("utf-8", errors="replace")
        width, height = parse_wm_size(size_out)
        density = parse_wm_density(density_out)
        self._cached_display = DisplayInfo(
            name=f"android:{self.serial}",
            width=width,
            height=height,
            left=0,
            top=0,
            scale_factor=round(density / 160.0, 3),
            is_primary=True,
        )
        return self._cached_display

    async def screenshot(self) -> Screenshot:
        """Capture a lossless PNG screenshot via `adb exec-out screencap -p`."""
        raw = await self._run_adb("exec-out", "screencap", "-p")
        if not raw:
            raise DriverError(f"ADB screencap returned empty output for device {self.serial!r}.")
        try:
            image = Image.open(BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise DriverError(
                f"Failed to decode PNG from `adb exec-out screencap -p`: {exc}"
            ) from exc

        base_display = self._cached_display or self.display_info()
        if image.width != base_display.width or image.height != base_display.height:
            # Handle device rotation (portrait <-> landscape) dynamically.
            base_display = base_display.model_copy(
                update={"width": image.width, "height": image.height}
            )
            self._cached_display = base_display
        return Screenshot(image=image, display=base_display)

    async def cursor_position(self) -> PixelPoint:
        """Return the last touched pixel coordinate (Android has no persistent mouse cursor)."""
        return self._last_touch

    async def move(self, point: NormalizedPoint) -> None:
        """Update the virtual touch position without injecting a touch event."""
        self._last_touch = self._to_pixel(point)

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        """Tap at `point` (or long-press when `button='right'`)."""
        if clicks < 1:
            raise DriverError(f"clicks must be >= 1, got {clicks}")
        px = self._to_pixel(point)
        self._last_touch = px

        if button == "right":
            await self._run_adb(
                "shell",
                "input",
                "swipe",
                str(px.x),
                str(px.y),
                str(px.x),
                str(px.y),
                str(self._long_press_ms),
            )
        else:
            for idx in range(clicks):
                await self._run_adb("shell", "input", "tap", str(px.x), str(px.y))
                if idx < clicks - 1 and interval_s > 0:
                    await asyncio.sleep(interval_s)
        await self._post_action_pause()

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        """Swipe from `start` to `end` over `duration_s` seconds."""
        del button  # Touch devices only have a single touch gesture
        p1 = self._to_pixel(start)
        p2 = self._to_pixel(end)
        self._last_touch = p2
        duration_ms = max(50, round(duration_s * 1000.0))
        await self._run_adb(
            "shell",
            "input",
            "swipe",
            str(p1.x),
            str(p1.y),
            str(p2.x),
            str(p2.y),
            str(duration_ms),
        )
        await self._post_action_pause()

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        """Scroll by translating notches into a touch swipe centered at `point` (default center).

        Matches desktop semantics: `delta_y < 0` scrolls down (finger swipes up);
        `delta_y > 0` scrolls up (finger swipes down).
        """
        if delta_y == 0 and delta_x == 0:
            return
        center = point or NormalizedPoint(x=0.5, y=0.5)
        span_y = min(0.45, 0.12 * abs(delta_y)) if delta_y != 0 else 0.0
        span_x = min(0.45, 0.12 * abs(delta_x)) if delta_x != 0 else 0.0

        # Finger moves opposite to scroll direction (swipe up to scroll down)
        dir_y = 1.0 if delta_y > 0 else -1.0 if delta_y < 0 else 0.0
        dir_x = 1.0 if delta_x > 0 else -1.0 if delta_x < 0 else 0.0

        start = NormalizedPoint(
            x=clamp01(max(0.05, min(0.95, center.x - dir_x * (span_x / 2.0)))),
            y=clamp01(max(0.05, min(0.95, center.y - dir_y * (span_y / 2.0)))),
        )
        end = NormalizedPoint(
            x=clamp01(max(0.05, min(0.95, center.x + dir_x * (span_x / 2.0)))),
            y=clamp01(max(0.05, min(0.95, center.y + dir_y * (span_y / 2.0)))),
        )
        await self.drag(start, end, duration_s=0.3)

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        """Type text via `input text` (ASCII) or ADBKeyboard `ADB_INPUT_B64` (Unicode/paste)."""
        del interval_s
        if not text:
            return

        if paste or not text.isascii():
            b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
            out = await self._run_adb(
                "shell",
                "am",
                "broadcast",
                "-a",
                "ADB_INPUT_B64",
                "--es",
                "msg",
                b64,
            )
            decoded = out.decode("utf-8", errors="replace")
            if "Broadcast completed" not in decoded:
                raise DriverError(
                    "Unicode/paste text input on Android requires ADBKeyboard "
                    "(https://github.com/senzhk/ADBKeyBoard) installed and selected as the active "
                    f"IME. Broadcast output: {decoded.strip()!r}"
                )
            await self._post_action_pause()
            return

        lines = text.split("\n")
        for idx, segment in enumerate(lines):
            if segment:
                escaped = escape_adb_input_text(segment)
                await self._run_adb("shell", "input", "text", escaped)
            if idx < len(lines) - 1:
                await self._run_adb("shell", "input", "keyevent", "KEYCODE_ENTER")
        await self._post_action_pause()

    async def press(self, keys: Sequence[str]) -> None:
        """Send a single Android keyevent or keycombination chord."""
        if not keys:
            raise DriverError("`press()` requires at least one key.")
        codes = [resolve_android_keycode(k) for k in keys]
        if len(codes) == 1:
            await self._run_adb("shell", "input", "keyevent", codes[0])
        else:
            await self._run_adb("shell", "input", "keycombination", *codes)
        await self._post_action_pause()

    async def hold_key(self, key: str, duration_s: float = 0.5) -> None:
        """Send an Android long-press keyevent."""
        del duration_s
        code = resolve_android_keycode(key)
        await self._run_adb("shell", "input", "keyevent", "--longpress", code)
        await self._post_action_pause()

    async def wait(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))

    # -----------------------------------------------------------------------
    # Android-specific convenience helpers
    # -----------------------------------------------------------------------

    async def open_app(self, package_name: str) -> None:
        """Launch an installed Android app by package name."""
        await self._run_adb(
            "shell",
            "monkey",
            "-p",
            package_name,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        )
        await self._post_action_pause()

    async def go_home(self) -> None:
        """Press the Android Home button."""
        await self.press(["home"])

    async def go_back(self) -> None:
        """Press the Android Back button."""
        await self.press(["back"])

    async def current_activity(self) -> str | None:
        """Return the current resumed foreground activity string, if available."""
        out = await self._run_adb("shell", "dumpsys", "activity", "activities")
        text = out.decode("utf-8", errors="replace")
        for line in text.splitlines():
            if "mResumedActivity" in line or "topResumedActivity" in line:
                return line.strip()
        return None
