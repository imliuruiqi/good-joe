"""Agentless Windows Remote Desktop Protocol (RDP) automation driver."""

from __future__ import annotations

import asyncio
import importlib
from collections.abc import Sequence
from typing import Any, Protocol

from PIL import Image

from iris.core.config import DriverConfig, RdpConfig
from iris.core.errors import DriverError
from iris.core.geometry import clamp01, normalized_to_pixel
from iris.core.types import DisplayInfo, MouseButton, NormalizedPoint, PixelPoint, Screenshot

_WHEEL_DELTA = 120

_BUTTON_MAP: dict[MouseButton, int] = {
    "left": 1,
    "right": 2,
    "middle": 3,
}

_KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "control": "ctrl",
    "lcontrol": "lctrl",
    "rcontrol": "rctrl",
    "escape": "esc",
    "super": "win",
    "meta": "win",
    "cmd": "win",
    "command": "win",
    "windows": "win",
    "lsuper": "lwin",
    "rsuper": "rwin",
    "del": "delete",
    "bs": "backspace",
    "back_space": "backspace",
    "page_up": "pageup",
    "pgup": "pageup",
    "page_down": "pagedown",
    "pgdn": "pagedown",
    "arrow_up": "up",
    "arrow_down": "down",
    "arrow_left": "left",
    "arrow_right": "right",
    "caps_lock": "capslock",
    "num_lock": "numlock",
    "scroll_lock": "scrolllock",
    "print_screen": "printscreen",
    "prtsc": "printscreen",
    "-": "minus",
    "=": "equals",
    " ": "space",
}


class _RdpClientProtocol(Protocol):
    @property
    def is_connected(self) -> bool: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def pointer_position(self) -> tuple[int, int]: ...

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def screenshot(self) -> Image.Image: ...
    async def mouse_move(self, x: int, y: int) -> None: ...
    async def mouse_click(
        self,
        x: int,
        y: int,
        button: int = 1,
        double_click: bool = False,
    ) -> None: ...
    async def mouse_button_down(self, x: int, y: int, button: int | str = 1) -> None: ...
    async def mouse_button_up(self, x: int, y: int, button: int | str = 1) -> None: ...
    async def mouse_wheel(self, x: int, y: int, delta: int) -> None: ...
    async def send_key(self, key: str | int, mode: str = "press") -> None: ...
    async def send_text(self, text: str, chars_per_second: float = 10.0) -> None: ...


def resolve_rdp_key(key: str) -> str:
    """Normalize an Iris key name into the canonical name expected by `simple-rdp`."""
    cleaned = key.strip()
    if not cleaned:
        raise DriverError("Empty key name cannot be sent over RDP.")
    lower = cleaned.lower()
    if lower in _KEY_ALIASES:
        return _KEY_ALIASES[lower]
    if len(cleaned) == 1:
        return lower if cleaned.isascii() and cleaned.isalpha() else cleaned
    return lower


def _disable_ffmpeg_streaming(client: Any) -> None:
    """Disable `simple-rdp`'s mandatory background ffmpeg recorder (avoids ffmpeg dep)."""
    display = getattr(client, "_display", None)
    if display is None:
        return

    async def _noop_streaming() -> None:
        return None

    display.start_streaming = _noop_streaming


def _create_simple_rdp_client(cfg: RdpConfig) -> _RdpClientProtocol:
    """Lazily import and construct `simple_rdp.RDPClient`."""
    if not cfg.host:
        raise DriverError(
            "RDP host is required. Set `IRIS_RDP__HOST`, pass `--rdp-host`, "
            "or pass `RdpConfig(host=...)`."
        )
    if not cfg.username or cfg.password is None:
        raise DriverError(
            "RDP username and password are required for Windows NLA authentication. "
            "Set `IRIS_RDP__USERNAME` and `IRIS_RDP__PASSWORD`."
        )
    try:
        mod = importlib.import_module("simple_rdp")
    except ImportError as exc:
        raise DriverError(
            "Optional RDP dependency `simple-rdp` is not installed. "
            "Install it with `uv sync --extra rdp` or `pip install 'iris[rdp]'`."
        ) from exc

    client: Any = mod.RDPClient(
        host=cfg.host,
        port=cfg.port,
        username=cfg.username,
        password=cfg.password,
        domain=cfg.domain,
        width=cfg.width,
        height=cfg.height,
        show_wallpaper=cfg.show_wallpaper,
        use_fast_path_input=cfg.use_fast_path_input,
    )
    _disable_ffmpeg_streaming(client)
    return client  # type: ignore[no-any-return]


class RDPDriver:
    """Agentless Windows desktop driver powered by native RDP (TLS + NLA + UTF-16LE Unicode).

    Connects directly to any Windows machine or VM with Remote Desktop enabled (port 3389)
    without installing any agent, worker, or Python runtime inside the target machine.
    """

    def __init__(
        self,
        rdp: RdpConfig,
        *,
        config: DriverConfig | None = None,
        client: _RdpClientProtocol | None = None,
    ) -> None:
        self._rdp = rdp
        self._config = config or DriverConfig()
        self._client: _RdpClientProtocol | None = client
        self._injected_client = client is not None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connect_lock: asyncio.Lock | None = None
        self._last_cursor = PixelPoint(x=0, y=0)

    @property
    def rdp_config(self) -> RdpConfig:
        """Return the immutable RDP connection settings."""
        return self._rdp

    @property
    def is_connected(self) -> bool:
        """Return whether an active RDP session is currently established."""
        return self._client is not None and bool(self._client.is_connected)

    async def __aenter__(self) -> RDPDriver:
        await self._ensure_connected()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def display_info(self) -> DisplayInfo:
        """Return remote desktop display geometry."""
        width = self._client.width if self._client is not None else self._rdp.width
        height = self._client.height if self._client is not None else self._rdp.height
        return DisplayInfo(
            name=f"rdp:{self._rdp.host or 'unknown'}:{self._rdp.port}",
            width=int(width),
            height=int(height),
            scale_factor=1.0,
            is_primary=True,
        )

    async def _ensure_connected(self) -> _RdpClientProtocol:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if not self._injected_client:
                self._client = None
            self._loop = loop
            self._connect_lock = asyncio.Lock()
        assert self._connect_lock is not None
        async with self._connect_lock:
            if self._client is None:
                self._client = _create_simple_rdp_client(self._rdp)
            if not self._client.is_connected:
                try:
                    await self._client.connect()
                except Exception as exc:
                    raise DriverError(
                        f"Failed to connect to RDP {self._rdp.host}:{self._rdp.port}: {exc}"
                    ) from exc
                if self._rdp.initial_frame_wait_s > 0:
                    await asyncio.sleep(self._rdp.initial_frame_wait_s)
            return self._client

    async def close(self) -> None:
        """Disconnect cleanly from the remote RDP session."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if not self._injected_client:
                self._client = None
            self._loop = None
            self._connect_lock = None
            return
        if self._connect_lock is None:
            return
        async with self._connect_lock:
            if self._client is not None and self._client.is_connected:
                try:
                    await self._client.disconnect()
                finally:
                    if not self._injected_client:
                        self._client = None

    def _to_pixel(self, point: NormalizedPoint) -> PixelPoint:
        return normalized_to_pixel(point, self.display_info().size)

    async def _post_action_pause(self) -> None:
        if self._config.post_action_delay_s > 0:
            await asyncio.sleep(self._config.post_action_delay_s)

    async def screenshot(self) -> Screenshot:
        """Capture a true-color screenshot of the remote Windows RDP desktop."""
        client = await self._ensure_connected()
        try:
            image = await client.screenshot()
        except Exception as exc:
            raise DriverError(f"RDP screenshot capture failed: {exc}") from exc
        rgb = image.convert("RGB")
        display = DisplayInfo(
            name=f"rdp:{self._rdp.host or 'unknown'}:{self._rdp.port}",
            width=rgb.width,
            height=rgb.height,
            scale_factor=1.0,
            is_primary=True,
        )
        return Screenshot(image=rgb, display=display)

    async def cursor_position(self) -> PixelPoint:
        """Return the last known remote cursor position in desktop pixels."""
        if self._client is not None and self._client.is_connected:
            pos = self._client.pointer_position
            return PixelPoint(x=int(pos[0]), y=int(pos[1]))
        return self._last_cursor

    async def move(self, point: NormalizedPoint) -> None:
        """Move the remote mouse cursor to a normalized coordinate."""
        client = await self._ensure_connected()
        pixel = self._to_pixel(point)
        await client.mouse_move(pixel.x, pixel.y)
        self._last_cursor = pixel

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        """Click at a normalized coordinate on the remote desktop."""
        if clicks < 1:
            raise DriverError(f"clicks must be >= 1, got {clicks}")
        client = await self._ensure_connected()
        pixel = self._to_pixel(point)
        btn = _BUTTON_MAP[button]
        if clicks == 2:
            await client.mouse_click(pixel.x, pixel.y, button=btn, double_click=True)
        else:
            for idx in range(clicks):
                await client.mouse_click(pixel.x, pixel.y, button=btn, double_click=False)
                if idx + 1 < clicks and interval_s > 0:
                    await asyncio.sleep(interval_s)
        self._last_cursor = pixel
        await self._post_action_pause()

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        """Press, smoothly drag across intermediate steps, and release on the remote desktop."""
        client = await self._ensure_connected()
        btn = _BUTTON_MAP[button]
        p_start = self._to_pixel(start)
        p_end = self._to_pixel(end)
        steps = max(4, min(30, int(duration_s / 0.015))) if duration_s > 0 else 1
        step_sleep = duration_s / steps if duration_s > 0 else 0.0

        await client.mouse_move(p_start.x, p_start.y)
        await client.mouse_button_down(p_start.x, p_start.y, button=btn)
        try:
            for step in range(1, steps + 1):
                t = step / steps
                cur = self._to_pixel(
                    NormalizedPoint(
                        x=clamp01(start.x + (end.x - start.x) * t),
                        y=clamp01(start.y + (end.y - start.y) * t),
                    )
                )
                await client.mouse_move(cur.x, cur.y)
                if step_sleep > 0:
                    await asyncio.sleep(step_sleep)
        finally:
            await client.mouse_button_up(p_end.x, p_end.y, button=btn)
        self._last_cursor = p_end
        await self._post_action_pause()

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        """Scroll vertically at `point` (or current cursor) over RDP."""
        del delta_x  # MS-RDPBCGR standard mouse_wheel covers vertical scroll.
        if delta_y == 0:
            return
        client = await self._ensure_connected()
        if point is not None:
            pixel = self._to_pixel(point)
            await client.mouse_move(pixel.x, pixel.y)
            self._last_cursor = pixel
        else:
            pixel = await self.cursor_position()
        await client.mouse_wheel(pixel.x, pixel.y, delta_y * _WHEEL_DELTA)
        await self._post_action_pause()

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        """Type Unicode (including Chinese/CJK) text natively via RDP UTF-16LE events."""
        del paste  # RDP native INPUT_EVENT_UNICODE handles full Unicode without clipboard.
        if not text:
            return
        client = await self._ensure_connected()
        cps = (1.0 / interval_s) if interval_s > 0 else self._rdp.chars_per_second
        await client.send_text(text, chars_per_second=cps)
        await self._post_action_pause()

    async def press(self, keys: Sequence[str]) -> None:
        """Press a single key or simultaneous key chord (e.g. `['win', 'r']`, `['ctrl', 'c']`)."""
        if not keys:
            return
        client = await self._ensure_connected()
        resolved = [resolve_rdp_key(k) for k in keys]
        if len(resolved) == 1:
            await client.send_key(resolved[0], mode="press")
        else:
            modifiers = resolved[:-1]
            target_key = resolved[-1]
            held: list[str] = []
            try:
                for mod in modifiers:
                    await client.send_key(mod, mode="hold")
                    held.append(mod)
                await client.send_key(target_key, mode="press")
            finally:
                for mod in reversed(held):
                    await client.send_key(mod, mode="release")
        await self._post_action_pause()

    async def hold_key(self, key: str, duration_s: float) -> None:
        """Hold a key down for `duration_s` seconds and then release it."""
        if duration_s < 0:
            raise DriverError(f"duration_s must be >= 0, got {duration_s}")
        client = await self._ensure_connected()
        resolved = resolve_rdp_key(key)
        await client.send_key(resolved, mode="hold")
        try:
            if duration_s > 0:
                await asyncio.sleep(duration_s)
        finally:
            await client.send_key(resolved, mode="release")
        await self._post_action_pause()

    async def wait(self, seconds: float) -> None:
        """Pause asynchronously for `seconds`."""
        await asyncio.sleep(max(0.0, seconds))
