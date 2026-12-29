"""Unit tests for the cross-desktop LinuxDriver (`src/iris/drivers/linux.py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pytest_mock import MockerFixture

from iris.core.config import DriverConfig
from iris.core.errors import DriverError
from iris.core.protocols import Driver
from iris.core.types import DisplayInfo, NormalizedPoint, PixelPoint
from iris.drivers import (
    LinuxDriver,
    create_driver,
    detect_linux_session,
    parse_xdotool_mouse_location,
    parse_xrandr_dimensions,
    resolve_linux_keysym,
)


def test_linux_helpers_and_protocol() -> None:
    assert isinstance(create_driver("linux"), LinuxDriver)
    assert isinstance(create_driver("linux"), Driver)

    assert detect_linux_session({"XDG_SESSION_TYPE": "wayland"}) == "wayland"
    assert (
        detect_linux_session({"XDG_SESSION_TYPE": "x11", "WAYLAND_DISPLAY": "wayland-0"}) == "x11"
    )
    assert detect_linux_session({"WAYLAND_DISPLAY": "wayland-0"}) == "wayland"
    assert detect_linux_session({"DISPLAY": ":0"}) == "x11"

    assert resolve_linux_keysym("enter") == "Return"
    assert resolve_linux_keysym("ctrl") == "Control_L"
    assert resolve_linux_keysym("win") == "Super_L"
    assert resolve_linux_keysym("f12") == "F12"
    assert resolve_linux_keysym("A") == "a"
    with pytest.raises(DriverError, match="Empty key"):
        resolve_linux_keysym("   ")

    assert parse_xdotool_mouse_location("X=640\nY=480\nSCREEN=0\n") == PixelPoint(x=640, y=480)
    with pytest.raises(DriverError, match="Failed to parse"):
        parse_xdotool_mouse_location("invalid")

    sample_xrandr = "Screen 0: minimum 320 x 200, current 1920 x 1080, maximum 8192 x 8192"
    assert parse_xrandr_dimensions(sample_xrandr) == (1920, 1080)
    assert parse_xrandr_dimensions("no match") is None


@pytest.mark.asyncio
async def test_linux_driver_x11_actions_and_chinese_paste(mocker: MockerFixture) -> None:
    drv = LinuxDriver(config=DriverConfig(post_action_delay_s=0.0), session_kind="x11")
    drv._cached_display = DisplayInfo(name="linux-x11::0", width=1000, height=500)

    mocker.patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}")
    calls: list[tuple[list[str], bytes | None]] = []

    async def _fake_run(
        args: list[str], *, input_bytes: bytes | None = None, timeout_s: float = 15.0
    ) -> str:
        del timeout_s
        calls.append((args, input_bytes))
        if "getmouselocation" in args:
            return "X=123\nY=456\n"
        return ""

    mocker.patch.object(drv, "_run_cmd", side_effect=_fake_run)
    clip_calls: list[tuple[list[str], bytes]] = []
    mocker.patch.object(
        drv, "_run_clipboard_sync", side_effect=lambda args, data: clip_calls.append((args, data))
    )

    pos = await drv.cursor_position()
    assert pos == PixelPoint(x=123, y=456)

    await drv.move(NormalizedPoint(x=0.5, y=0.5))
    assert calls[-1][0] == ["/usr/bin/xdotool", "mousemove", "--sync", "500", "250"]

    await drv.click(NormalizedPoint(x=0.2, y=0.4), button="right", clicks=2, interval_s=0.05)
    assert calls[-1][0][:4] == ["/usr/bin/xdotool", "mousemove", "--sync", "200"]
    assert "3" in calls[-1][0] and "--repeat" in calls[-1][0]

    await drv.drag(NormalizedPoint(x=0.1, y=0.1), NormalizedPoint(x=0.9, y=0.9), duration_s=0.0)
    assert any("mousedown" in c[0] for c in calls)
    assert calls[-1][0] == ["/usr/bin/xdotool", "mouseup", "1"]

    await drv.scroll(-3, point=NormalizedPoint(x=0.5, y=0.5), delta_x=2)
    assert ["/usr/bin/xdotool", "click", "--repeat", "3", "5"] in [c[0] for c in calls]
    assert ["/usr/bin/xdotool", "click", "--repeat", "2", "7"] in [c[0] for c in calls]

    # Pure ASCII uses xdotool type
    await drv.type_text("hello")
    assert calls[-1][0][:2] == ["/usr/bin/xdotool", "type"]
    assert calls[-1][0][-1] == "hello"

    # Chinese/CJK automatically routes through xclip + ctrl+v
    await drv.type_text("中文测试")
    assert clip_calls[-1] == (
        ["/usr/bin/xclip", "-selection", "clipboard", "-in"],
        "中文测试".encode(),
    )
    assert calls[-1][0] == ["/usr/bin/xdotool", "key", "--clearmodifiers", "Control_L+v"]

    await drv.press(["ctrl", "shift", "s"])
    assert calls[-1][0] == ["/usr/bin/xdotool", "key", "--clearmodifiers", "Control_L+Shift_L+s"]

    await drv.hold_key("w", 0.0)
    assert calls[-2][0] == ["/usr/bin/xdotool", "keydown", "w"]
    assert calls[-1][0] == ["/usr/bin/xdotool", "keyup", "w"]


@pytest.mark.asyncio
async def test_linux_driver_wayland_screenshot_and_click(mocker: MockerFixture) -> None:
    drv = LinuxDriver(config=DriverConfig(post_action_delay_s=0.0), session_kind="wayland")
    assert drv.capture_backend == "grim"
    drv._cached_display = DisplayInfo(name="linux-wayland", width=1280, height=720)
    mocker.patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}")

    def _fake_sync(
        args: list[str], *, input_bytes: bytes | None = None, timeout_s: float = 15.0
    ) -> str:
        del input_bytes, timeout_s
        if args[0] == "/usr/bin/grim":
            Image.new("RGB", (1280, 720), (10, 20, 30)).save(Path(args[-1]))
        return ""

    mocker.patch.object(drv, "_run_cmd_sync", side_effect=_fake_sync)
    shot = await drv.screenshot()
    assert shot.width == 1280 and shot.height == 720

    recorded: list[list[str]] = []

    async def _fake_async(
        args: list[str], *, input_bytes: bytes | None = None, timeout_s: float = 15.0
    ) -> str:
        del input_bytes, timeout_s
        recorded.append(args)
        return ""

    mocker.patch.object(drv, "_run_cmd", side_effect=_fake_async)
    await drv.click(NormalizedPoint(x=0.5, y=0.5))
    assert any(cmd[0] == "/usr/bin/ydotool" and "mousemove" in cmd for cmd in recorded)
    assert any(cmd == ["/usr/bin/ydotool", "click", "0x40", "0x80"] for cmd in recorded)


def test_create_default_driver_selects_linux(mocker: MockerFixture) -> None:
    from iris.drivers import create_default_driver

    mocker.patch("iris.drivers.sys.platform", "linux")
    drv: Any = create_default_driver()
    assert isinstance(drv, LinuxDriver)
