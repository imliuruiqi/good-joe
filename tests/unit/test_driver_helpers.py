"""Unit tests for driver safety helpers and Windows key mapping."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from pytest_mock import MockerFixture

from joe.core.config import FailSafeConfig
from joe.core.errors import DriverError, FailSafeTriggeredError, UnsupportedPlatformError
from joe.core.protocols import Driver
from joe.core.types import DisplayInfo, PixelPoint
from joe.drivers.base import assert_not_in_fail_safe_corner
from joe.drivers.windows import WindowsDriver, resolve_virtual_key
from joe.drivers.windows.capture import (
    DxgiUnavailableError,
    GdiMssCapturer,
    WindowsScreenCapturer,
)


def test_fail_safe_triggers_in_top_left_corner() -> None:
    display = DisplayInfo(name="primary", width=1920, height=1080, left=0, top=0)
    cfg = FailSafeConfig(enabled=True, corner_margin_px=8)

    with pytest.raises(FailSafeTriggeredError):
        assert_not_in_fail_safe_corner(PixelPoint(x=0, y=0), display, cfg)
    with pytest.raises(FailSafeTriggeredError):
        assert_not_in_fail_safe_corner(PixelPoint(x=7, y=7), display, cfg)

    # Just outside the corner margin is allowed
    assert_not_in_fail_safe_corner(PixelPoint(x=8, y=0), display, cfg)
    assert_not_in_fail_safe_corner(PixelPoint(x=0, y=8), display, cfg)
    assert_not_in_fail_safe_corner(PixelPoint(x=500, y=500), display, cfg)


def test_fail_safe_disabled_allows_corner() -> None:
    display = DisplayInfo(name="primary", width=1920, height=1080)
    cfg = FailSafeConfig(enabled=False, corner_margin_px=8)
    assert_not_in_fail_safe_corner(PixelPoint(x=0, y=0), display, cfg)


def test_resolve_virtual_key() -> None:
    assert resolve_virtual_key("ctrl") == 0x11
    assert resolve_virtual_key("Enter") == 0x0D
    assert resolve_virtual_key("a") == 0x41
    assert resolve_virtual_key("F12") == 0x7B

    with pytest.raises(DriverError):
        resolve_virtual_key("nonexistent_key_xyz")


def test_windows_driver_satisfies_protocol() -> None:
    if sys.platform == "win32":
        driver = WindowsDriver()
        assert isinstance(driver, Driver)
    else:
        with pytest.raises(UnsupportedPlatformError):
            WindowsDriver()


def test_windows_screen_capturer_auto_falls_back_to_gdi(mocker: MockerFixture) -> None:
    mocker.patch(
        "joe.drivers.windows.capture.DxgiCapturer",
        side_effect=DxgiUnavailableError("no gpu"),
    )
    fake_rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    fake_geo = {"left": 0, "top": 0, "width": 200, "height": 100}
    mocker.patch(
        "joe.drivers.windows.capture.GdiMssCapturer.grab_rgb",
        return_value=(fake_rgb, fake_geo),
    )

    cap = WindowsScreenCapturer(backend="auto")
    img, geo = cap.capture_image()
    assert img.size == (200, 100)
    assert geo["width"] == 200
    assert cap.active_backend == "gdi"

    strict_cap = WindowsScreenCapturer(backend="dxgi")
    with pytest.raises(DxgiUnavailableError):
        strict_cap.capture_image()


def test_gdi_mss_capturer_wraps_bitblt_error_as_driver_error(mocker: MockerFixture) -> None:
    fake_sct = mocker.MagicMock()
    fake_sct.monitors = [
        {"left": 0, "top": 0, "width": 1024, "height": 768},
        {"left": 0, "top": 0, "width": 1024, "height": 768},
    ]
    fake_sct.grab.side_effect = RuntimeError("BitBlt failed")
    mocker.patch("joe.drivers.windows.capture.mss.MSS", return_value=fake_sct)

    capturer = GdiMssCapturer()
    with pytest.raises(DriverError, match="interactive desktop session"):
        capturer.grab_rgb()
