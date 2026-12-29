"""Unit tests for the agentless RDPDriver (`src/iris/drivers/rdp.py`)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from iris.core.config import DriverConfig, IrisConfig, RdpConfig
from iris.core.errors import DriverError
from iris.core.protocols import Driver
from iris.core.types import NormalizedPoint
from iris.drivers import create_driver
from iris.drivers.rdp import RDPDriver, _disable_ffmpeg_streaming, resolve_rdp_key


class _FakeDisplay:
    def __init__(self) -> None:
        self.called = False

    async def start_streaming(self) -> None:
        self.called = True
        raise FileNotFoundError("ffmpeg missing")


class _FakeRdpClient:
    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self._display = _FakeDisplay()
        self.width = width
        self.height = height
        self.is_connected = False
        self.pointer_position = (0, 0)
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.fail_on_key: str | None = None

    async def connect(self) -> None:
        self.is_connected = True
        self.calls.append(("connect", (), {}))

    async def disconnect(self) -> None:
        self.is_connected = False
        self.calls.append(("disconnect", (), {}))

    async def screenshot(self) -> Image.Image:
        self.calls.append(("screenshot", (), {}))
        return Image.new("RGBA", (self.width, self.height), (12, 34, 56, 255))

    async def mouse_move(self, x: int, y: int) -> None:
        self.pointer_position = (x, y)
        self.calls.append(("mouse_move", (x, y), {}))

    async def mouse_click(
        self, x: int, y: int, button: int = 1, double_click: bool = False
    ) -> None:
        self.pointer_position = (x, y)
        self.calls.append(
            ("mouse_click", (x, y), {"button": button, "double_click": double_click})
        )

    async def mouse_button_down(self, x: int, y: int, button: int | str = 1) -> None:
        self.pointer_position = (x, y)
        self.calls.append(("mouse_button_down", (x, y), {"button": button}))

    async def mouse_button_up(self, x: int, y: int, button: int | str = 1) -> None:
        self.pointer_position = (x, y)
        self.calls.append(("mouse_button_up", (x, y), {"button": button}))

    async def mouse_wheel(self, x: int, y: int, delta: int) -> None:
        self.calls.append(("mouse_wheel", (x, y, delta), {}))

    async def send_key(self, key: str | int, mode: str = "press") -> None:
        if self.fail_on_key is not None and key == self.fail_on_key:
            raise RuntimeError("boom")
        self.calls.append(("send_key", (key,), {"mode": mode}))

    async def send_text(self, text: str, chars_per_second: float = 10.0) -> None:
        self.calls.append(("send_text", (text,), {"chars_per_second": chars_per_second}))


def test_resolve_rdp_key_aliases() -> None:
    assert resolve_rdp_key("Return") == "enter"
    assert resolve_rdp_key("control") == "ctrl"
    assert resolve_rdp_key("Super") == "win"
    assert resolve_rdp_key("Escape") == "esc"
    assert resolve_rdp_key("page_down") == "pagedown"
    assert resolve_rdp_key("A") == "a"
    assert resolve_rdp_key("中") == "中"
    with pytest.raises(DriverError, match="Empty key"):
        resolve_rdp_key("   ")


def test_rdp_config_hides_password_and_overrides() -> None:
    cfg = IrisConfig().with_overrides(
        driver_kind="rdp",
        rdp_host="10.0.0.5",
        rdp_port=3390,
        rdp_username="iris",
        rdp_password="super-secret-value",
    )
    assert cfg.driver_kind == "rdp"
    assert cfg.rdp.host == "10.0.0.5"
    assert cfg.rdp.port == 3390
    assert cfg.rdp.username == "iris"
    assert cfg.rdp.password == "super-secret-value"
    assert "super-secret-value" not in repr(cfg.rdp)

    drv = create_driver("rdp", rdp=cfg.rdp)
    assert isinstance(drv, RDPDriver)
    assert isinstance(drv, Driver)


@pytest.mark.asyncio
async def test_disable_ffmpeg_streaming_replaces_method() -> None:
    client = _FakeRdpClient()
    _disable_ffmpeg_streaming(client)
    await client._display.start_streaming()
    assert client._display.called is False


@pytest.mark.asyncio
async def test_rdp_driver_actions_and_chinese_text() -> None:
    fake = _FakeRdpClient(width=1000, height=500)
    rdp_cfg = RdpConfig(
        host="127.0.0.1",
        username="iris",
        password="pw",
        width=1000,
        height=500,
        initial_frame_wait_s=0.0,
        chars_per_second=40.0,
    )
    drv = RDPDriver(
        rdp_cfg,
        config=DriverConfig(post_action_delay_s=0.0),
        client=fake,
    )

    shot = await drv.screenshot()
    assert shot.width == 1000
    assert shot.height == 500
    assert shot.image.mode == "RGB"
    assert drv.is_connected

    await drv.click(NormalizedPoint(x=0.5, y=0.5), button="right", clicks=2)
    click_calls = [c for c in fake.calls if c[0] == "mouse_click"]
    assert click_calls[-1] == ("mouse_click", (500, 250), {"button": 2, "double_click": True})

    await drv.drag(
        NormalizedPoint(x=0.1, y=0.2),
        NormalizedPoint(x=0.5, y=0.6),
        duration_s=0.0,
    )
    assert any(c[0] == "mouse_button_down" for c in fake.calls)
    assert any(c[0] == "mouse_button_up" and c[1] == (500, 299) for c in fake.calls)

    await drv.scroll(-3, point=NormalizedPoint(x=0.2, y=0.4))
    assert ("mouse_wheel", (200, 200, -360), {}) in fake.calls

    await drv.type_text("中文测试 123")
    assert ("send_text", ("中文测试 123",), {"chars_per_second": 40.0}) in fake.calls

    await drv.press(["win", "r"])
    key_calls = [(c[1][0], c[2]["mode"]) for c in fake.calls if c[0] == "send_key"]
    assert key_calls == [("win", "hold"), ("r", "press"), ("win", "release")]

    await drv.hold_key("shift", 0.0)
    assert ("send_key", ("shift",), {"mode": "hold"}) in fake.calls
    assert ("send_key", ("shift",), {"mode": "release"}) in fake.calls

    await drv.close()
    assert not drv.is_connected


@pytest.mark.asyncio
async def test_rdp_driver_releases_modifiers_on_chord_failure() -> None:
    fake = _FakeRdpClient()
    fake.fail_on_key = "r"
    drv = RDPDriver(
        RdpConfig(host="127.0.0.1", username="iris", password="pw", initial_frame_wait_s=0.0),
        config=DriverConfig(post_action_delay_s=0.0),
        client=fake,
    )
    with pytest.raises(RuntimeError, match="boom"):
        await drv.press(["ctrl", "shift", "r"])

    key_calls = [(c[1][0], c[2]["mode"]) for c in fake.calls if c[0] == "send_key"]
    assert key_calls == [
        ("ctrl", "hold"),
        ("shift", "hold"),
        ("shift", "release"),
        ("ctrl", "release"),
    ]


@pytest.mark.asyncio
async def test_rdp_driver_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    drv = RDPDriver(RdpConfig())
    with pytest.raises(DriverError, match="RDP host is required"):
        await drv.screenshot()

    fake = _FakeRdpClient()
    fake.connect = AsyncMock(side_effect=ConnectionError("refused"))  # type: ignore[method-assign]
    drv2 = RDPDriver(
        RdpConfig(host="127.0.0.1", username="u", password="p", initial_frame_wait_s=0.0),
        client=fake,
    )
    with pytest.raises(DriverError, match="Failed to connect to RDP"):
        await drv2.screenshot()


def test_sync_iris_closes_async_rdp_driver_cleanly() -> None:
    from iris.engine.sync import Iris

    fake = _FakeRdpClient(width=800, height=600)
    drv = RDPDriver(
        RdpConfig(host="127.0.0.1", username="iris", password="pw", initial_frame_wait_s=0.0),
        config=DriverConfig(post_action_delay_s=0.0),
        client=fake,
    )
    with Iris(driver=drv) as client:
        shot = client.screenshot()
        assert shot.width == 800
        assert shot.height == 600
        client.press("enter")
    assert ("send_key", ("enter",), {"mode": "press"}) in fake.calls
