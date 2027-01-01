"""Unit tests for `joe worker` Starlette ASGI server and `RemoteWorkerDriver`."""

from __future__ import annotations

from unittest.mock import AsyncMock

import httpx
import pytest
from typer.testing import CliRunner

from joe.cli._options import resolve_session_kwargs
from joe.cli.app import app as cli_app
from joe.core.config import JoeConfig, RemoteDriverConfig
from joe.core.errors import DriverError
from joe.core.protocols import Driver
from joe.core.types import NormalizedPoint, PixelPoint
from joe.drivers import RemoteWorkerDriver, create_driver
from joe.worker import create_worker_app
from tests.unit.conftest import DriverFactory, make_screenshot


def test_remote_config_and_factory() -> None:
    cfg = JoeConfig().with_overrides(
        driver_kind="remote",
        remote_url="http://192.168.1.50:8765",
        remote_token="top-secret-token",
    )
    assert cfg.driver_kind == "remote"
    assert cfg.remote.url == "http://192.168.1.50:8765"
    assert cfg.remote.token == "top-secret-token"
    assert "top-secret-token" not in repr(cfg.remote)

    drv = create_driver("remote", remote=cfg.remote)
    assert isinstance(drv, RemoteWorkerDriver)
    assert isinstance(drv, Driver)

    kwargs = resolve_session_kwargs(
        remote_url="http://10.0.0.9:8765",
        remote_token="abc",
    )
    assert kwargs["config"].driver_kind == "remote"
    assert kwargs["config"].remote.url == "http://10.0.0.9:8765"
    assert kwargs["config"].remote.token == "abc"


@pytest.mark.asyncio
async def test_remote_worker_end_to_end_over_asgi(make_driver: DriverFactory) -> None:
    backend = make_driver([make_screenshot(size=(1600, 900))])
    backend.cursor_position = AsyncMock(return_value=PixelPoint(x=320, y=240))
    backend.hold_key = AsyncMock(return_value=None)

    asgi_app = create_worker_app(backend, token="secret-123")
    transport = httpx.ASGITransport(app=asgi_app)

    # Unauthorized client must get 401 -> DriverError
    unauth = RemoteWorkerDriver(
        RemoteDriverConfig(url="http://worker.local", token="wrong"),
        transport=transport,
    )
    async with unauth:
        with pytest.raises(DriverError, match="HTTP 401"):
            await unauth.health_check()

    # Authorized client succeeds across all Driver methods
    remote_drv = RemoteWorkerDriver(
        RemoteDriverConfig(
            url="http://worker.local",
            token="secret-123",
            max_image_size=800,
            jpeg_quality=85,
        ),
        transport=transport,
    )
    async with remote_drv:
        health = await remote_drv.health_check()
        assert health["status"] == "ok"
        assert remote_drv.display_info().width == 1600
        assert remote_drv.display_info().height == 900

        shot = await remote_drv.screenshot()
        assert shot.width == 800  # resized by worker
        assert shot.display.width == 1600  # native display width preserved in header

        pos = await remote_drv.cursor_position()
        assert pos == PixelPoint(x=320, y=240)

        await remote_drv.move(NormalizedPoint(x=0.25, y=0.75))
        backend.move.assert_awaited_once_with(NormalizedPoint(x=0.25, y=0.75))

        await remote_drv.click(NormalizedPoint(x=0.5, y=0.5), button="right", clicks=2)
        backend.click.assert_awaited_once_with(
            NormalizedPoint(x=0.5, y=0.5), button="right", clicks=2, interval_s=0.05
        )

        await remote_drv.drag(
            NormalizedPoint(x=0.1, y=0.2),
            NormalizedPoint(x=0.8, y=0.9),
            duration_s=0.3,
        )
        backend.drag.assert_awaited_once()

        await remote_drv.scroll(-4, point=NormalizedPoint(x=0.5, y=0.5), delta_x=1)
        backend.scroll.assert_awaited_once_with(
            -4, point=NormalizedPoint(x=0.5, y=0.5), delta_x=1
        )

        await remote_drv.type_text("中文远程输入测试", paste=True)
        backend.type_text.assert_awaited_once_with("中文远程输入测试", paste=True, interval_s=0.0)

        await remote_drv.press(["ctrl", "s"])
        backend.press.assert_awaited_once_with(["ctrl", "s"])

        await remote_drv.hold_key("w", 0.5)
        backend.hold_key.assert_awaited_once_with("w", 0.5)


@pytest.mark.asyncio
async def test_remote_worker_lossless_png_and_error_propagation(
    make_driver: DriverFactory,
) -> None:
    backend = make_driver([make_screenshot(size=(640, 360))])
    asgi_app = create_worker_app(backend)
    transport = httpx.ASGITransport(app=asgi_app)

    drv = RemoteWorkerDriver(
        RemoteDriverConfig(url="http://worker.local", lossless=True),
        transport=transport,
    )
    async with drv:
        shot = await drv.screenshot()
        assert shot.width == 640
        assert shot.height == 360

        backend.click = AsyncMock(side_effect=DriverError("target elevated"))
        with pytest.raises(DriverError, match="target elevated"):
            await drv.click(NormalizedPoint(x=0.5, y=0.5))


def test_worker_cli_help_and_missing_url_error() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["worker", "--help"])
    assert res.exit_code == 0, res.output
    assert "--port" in res.output
    assert "--token" in res.output

    drv = RemoteWorkerDriver(RemoteDriverConfig())
    with pytest.raises(DriverError, match="Remote worker URL is required"):
        drv.display_info()


def test_worker_imports_without_ai_or_mcp_deps() -> None:
    import subprocess
    import sys

    code = (
        "import importlib.abc, sys\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        top = name.split('.')[0]\n"
        "        if top in {'pydantic_ai', 'mcp'}:\n"
        "            raise ModuleNotFoundError(f'Blocked optional dep: {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import joe\n"
        "assert 'uvicorn' not in sys.modules and 'starlette' not in sys.modules\n"
        "from joe.drivers.linux import LinuxDriver\n"
        "from joe.worker import create_worker_app\n"
        "from joe.cli.app import app\n"
        "assert joe.__version__ and LinuxDriver and create_worker_app and app\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Lazy re-exports on top-level `joe` still resolve cleanly when full deps are installed.
    import joe

    assert joe.PydanticAIVisionProvider is not None
    assert callable(joe.create_mcp_server)
    assert callable(joe.run_mcp_server)
    assert callable(joe.create_worker_app)
    assert callable(joe.run_worker_server)
