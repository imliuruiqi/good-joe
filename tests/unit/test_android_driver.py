"""Unit tests for AndroidDriver (ADB parsing, input translation, rotation, and errors)."""

from __future__ import annotations

import base64
from io import BytesIO
from unittest.mock import MagicMock

import pytest
from PIL import Image
from pytest_mock import MockerFixture

from iris.core.config import DriverConfig
from iris.core.errors import DriverError
from iris.core.protocols import Driver
from iris.core.types import NormalizedPoint, PixelPoint
from iris.drivers import (
    AndroidDriver,
    create_driver,
    escape_adb_input_text,
    parse_adb_devices,
    parse_wm_density,
    parse_wm_size,
    resolve_android_keycode,
)


def _make_png_bytes(width: int = 1080, height: int = 2400) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(30, 60, 90)).save(buf, format="PNG")
    return buf.getvalue()


def test_parse_adb_devices() -> None:
    sample = (
        "List of devices attached\n"
        "* daemon started successfully\n"
        "emulator-5554          device product:sdk_gphone64 "
        "model:Pixel_8 device:emu64x transport_id:1\n"
        "R58M123456A            unauthorized transport_id:2\n"
    )
    devices = parse_adb_devices(sample)
    assert len(devices) == 2
    assert devices[0].serial == "emulator-5554"
    assert devices[0].state == "device"
    assert devices[0].model == "Pixel_8"
    assert devices[0].device == "emu64x"
    assert devices[0].transport_id == "1"
    assert devices[1].serial == "R58M123456A"
    assert devices[1].state == "unauthorized"


def test_parse_wm_size_and_density_prefer_override() -> None:
    assert parse_wm_size("Physical size: 1080x2400\n") == (1080, 2400)
    assert parse_wm_size("Physical size: 1440x3200\nOverride size: 1080x2400\n") == (1080, 2400)
    with pytest.raises(DriverError):
        parse_wm_size("unexpected output")

    assert parse_wm_density("Physical density: 440\n") == 440
    assert parse_wm_density("Physical density: 560\nOverride density: 420\n") == 420
    assert parse_wm_density("no density") == 160


def test_escape_adb_input_text_and_keycodes() -> None:
    assert escape_adb_input_text("hello world") == "hello%sworld"
    assert escape_adb_input_text("a&b|c$1") == "a\\&b\\|c\\$1"

    assert resolve_android_keycode("back") == "KEYCODE_BACK"
    assert resolve_android_keycode("home") == "KEYCODE_HOME"
    assert resolve_android_keycode("recent") == "KEYCODE_APP_SWITCH"
    assert resolve_android_keycode("enter") == "KEYCODE_ENTER"
    assert resolve_android_keycode("a") == "KEYCODE_A"
    assert resolve_android_keycode("5") == "KEYCODE_5"
    assert resolve_android_keycode("KEYCODE_VOLUME_UP") == "KEYCODE_VOLUME_UP"
    assert resolve_android_keycode("66") == "66"
    with pytest.raises(DriverError):
        resolve_android_keycode("not_a_real_key")


def test_create_driver_android_implements_protocol() -> None:
    drv = create_driver("android", adb_serial="emulator-5554")
    assert isinstance(drv, AndroidDriver)
    assert isinstance(drv, Driver)
    assert drv.supports_cursor_takeover is False


def test_android_driver_auto_serial_errors(mocker: MockerFixture) -> None:
    mocker.patch("iris.drivers.android.list_adb_devices", return_value=[])
    drv = AndroidDriver()
    with pytest.raises(DriverError, match="No Android devices connected"):
        _ = drv.serial

    mock_devices = parse_adb_devices(
        "List of devices attached\nemulator-5554 device\nemulator-5556 device\n"
    )
    mocker.patch("iris.drivers.android.list_adb_devices", return_value=mock_devices)
    drv_multi = AndroidDriver()
    with pytest.raises(DriverError, match="Multiple Android devices"):
        _ = drv_multi.serial


@pytest.mark.asyncio
async def test_android_driver_display_screenshot_and_rotation(mocker: MockerFixture) -> None:
    drv = AndroidDriver(
        serial="emulator-5554",
        config=DriverConfig(post_action_delay_s=0.0),
    )

    def _fake_sync(*args: str) -> bytes:
        if args == ("shell", "wm", "size"):
            return b"Physical size: 1080x2400\n"
        if args == ("shell", "wm", "density"):
            return b"Physical density: 440\n"
        raise AssertionError(f"Unexpected sync adb args: {args}")

    mocker.patch.object(drv, "_run_adb_sync", side_effect=_fake_sync)
    info = drv.display_info()
    assert info.name == "android:emulator-5554"
    assert info.width == 1080
    assert info.height == 2400
    assert info.scale_factor == 2.75

    # Simulate device rotated to landscape (2400x1080) on screenshot
    mocker.patch.object(
        drv,
        "_run_adb",
        new=mocker.AsyncMock(return_value=_make_png_bytes(2400, 1080)),
    )
    shot = await drv.screenshot()
    assert shot.width == 2400
    assert shot.height == 1080
    assert drv.display_info().width == 2400
    assert drv.display_info().height == 1080


@pytest.mark.asyncio
async def test_android_driver_click_drag_scroll_type_press(mocker: MockerFixture) -> None:
    drv = AndroidDriver(
        serial="emulator-5554",
        config=DriverConfig(post_action_delay_s=0.0),
    )
    mocker.patch.object(
        drv,
        "_run_adb_sync",
        side_effect=[b"Physical size: 1000x2000\n", b"Physical density: 320\n"],
    )
    run_mock: MagicMock = mocker.AsyncMock(return_value=b"Broadcast completed: result=0\n")
    mocker.patch.object(drv, "_run_adb", new=run_mock)

    # Single tap
    await drv.click(NormalizedPoint(x=0.5, y=0.25))
    run_mock.assert_any_await("shell", "input", "tap", "500", "500")
    assert await drv.cursor_position() == PixelPoint(x=500, y=500)

    # Right click -> long press via swipe
    await drv.click(NormalizedPoint(x=0.2, y=0.5), button="right")
    run_mock.assert_any_await("shell", "input", "swipe", "200", "1000", "200", "1000", "600")

    # Drag -> swipe (normalized_to_pixel maps onto [0, width-1] / [0, height-1])
    await drv.drag(NormalizedPoint(x=0.1, y=0.2), NormalizedPoint(x=0.9, y=0.8), duration_s=0.4)
    run_mock.assert_any_await("shell", "input", "swipe", "100", "400", "899", "1599", "400")

    # Scroll down (delta_y < 0) -> finger swipes UP (end_y < start_y)
    run_mock.reset_mock()
    await drv.scroll(-3)
    swipe_args = run_mock.await_args.args
    assert swipe_args[:3] == ("shell", "input", "swipe")
    start_y, end_y = int(swipe_args[4]), int(swipe_args[6])
    assert end_y < start_y

    # ASCII type_text with newline
    run_mock.reset_mock()
    await drv.type_text("hello iris\nworld")
    assert run_mock.await_args_list[0].args == ("shell", "input", "text", "hello%siris")
    assert run_mock.await_args_list[1].args == ("shell", "input", "keyevent", "KEYCODE_ENTER")
    assert run_mock.await_args_list[2].args == ("shell", "input", "text", "world")

    # Unicode / Chinese type_text -> ADBKeyboard ADB_INPUT_B64 broadcast
    run_mock.reset_mock()
    await drv.type_text("你好Iris")
    expected_b64 = base64.b64encode("你好Iris".encode()).decode("ascii")
    run_mock.assert_awaited_once_with(
        "shell", "am", "broadcast", "-a", "ADB_INPUT_B64", "--es", "msg", expected_b64
    )

    # Single key & key chord
    run_mock.reset_mock()
    await drv.press(["back"])
    run_mock.assert_awaited_once_with("shell", "input", "keyevent", "KEYCODE_BACK")

    run_mock.reset_mock()
    await drv.press(["ctrl", "a"])
    run_mock.assert_awaited_once_with(
        "shell", "input", "keycombination", "KEYCODE_CTRL_LEFT", "KEYCODE_A"
    )
