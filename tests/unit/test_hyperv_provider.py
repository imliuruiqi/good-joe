"""Unit tests for HyperVMachineProvider, CLI `iris machine`, and MCP machine tools."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture
from typer.testing import CliRunner

from iris.cli.app import app
from iris.core.errors import MachineError
from iris.core.protocols import MachineProvider
from iris.core.types import MachineInfo, MachineSnapshot
from iris.engine.primitives import AsyncPrimitives
from iris.machines import (
    HyperVMachineProvider,
    HyperVPermissionStatus,
    create_machine_provider,
    decode_rgb565_thumbnail,
    escape_ps_single_quoted,
    extract_ipv4,
    map_hyperv_state,
    parse_vm_records,
)
from iris.mcp_server import create_mcp_server
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


def test_hyperv_parsers_and_helpers() -> None:
    assert isinstance(create_machine_provider("hyperv"), MachineProvider)
    assert escape_ps_single_quoted("o'neil") == "o''neil"
    assert map_hyperv_state("Running") == "running"
    assert map_hyperv_state(3) == "off"
    assert map_hyperv_state("Saved") == "saved"
    assert map_hyperv_state("weird") == "unknown"

    assert extract_ipv4(["fe80::1", "127.0.0.1", "169.254.1.2", "172.25.78.214"]) == "172.25.78.214"
    assert extract_ipv4(["fe80::1", "169.254.1.2"]) == "169.254.1.2"
    assert extract_ipv4([]) is None

    single = json.dumps(
        {
            "Name": "iris-win11-poc",
            "State": "Running",
            "ProcessorCount": 4,
            "MemoryAssigned": 6 * 1024 * 1024 * 1024,
            "IPAddresses": ["172.25.78.214", "fe80::1"],
            "Snapshots": ["clean-base"],
        }
    )
    records = parse_vm_records(single)
    assert len(records) == 1
    assert records[0].name == "iris-win11-poc"
    assert records[0].state == "running"
    assert records[0].ip_address == "172.25.78.214"
    assert records[0].memory_mb == 6144
    assert records[0].snapshots == ("clean-base",)


def test_decode_rgb565_thumbnail() -> None:
    # 2x2 pixels: pure red (0xF800), pure green (0x07E0), pure blue (0x001F), white (0xFFFF)
    raw = struct.pack("<4H", 0xF800, 0x07E0, 0x001F, 0xFFFF)
    img = decode_rgb565_thumbnail(raw, width=2, height=2)
    assert img.size == (2, 2)
    assert img.getpixel((0, 0)) == (255, 0, 0)
    assert img.getpixel((1, 0)) == (0, 255, 0)
    assert img.getpixel((0, 1)) == (0, 0, 255)
    assert img.getpixel((1, 1)) == (255, 255, 255)

    with pytest.raises(MachineError, match="Truncated"):
        decode_rgb565_thumbnail(b"\x00\x00", width=2, height=2)


@pytest.mark.asyncio
async def test_hyperv_provider_lifecycle_methods(mocker: MockerFixture, tmp_path: Path) -> None:
    provider = HyperVMachineProvider(powershell_path="pwsh")
    vm_json = json.dumps(
        {
            "Name": "win-test",
            "State": "Running",
            "ProcessorCount": 4,
            "MemoryAssigned": 4 * 1024 * 1024 * 1024,
            "IPAddresses": ["172.25.10.2"],
            "Snapshots": ["clean"],
        }
    )

    async def _fake_ps(script: str, *, timeout_s: float = 120.0) -> str:
        del timeout_s
        if "Get-VMSwitch" in script:
            return json.dumps(
                {"mod": True, "admin": False, "hv_admin": True, "switches": ["Default Switch"]}
            )
        if "Checkpoint-VM" in script:
            return json.dumps({"Name": "clean", "Created": "2026-12-29T12:00:00+08:00"})
        if "ConvertTo-Json" in script:
            return vm_json
        return ""

    mock_ps = mocker.patch.object(provider, "_run_ps", side_effect=_fake_ps)

    perm = await provider.check_permissions()
    assert perm.ready is True
    assert perm.is_hyperv_admin is True
    assert perm.switches == ("Default Switch",)

    vms = await provider.list_machines()
    assert len(vms) == 1 and vms[0].ip_address == "172.25.10.2"

    started = await provider.start("win-test", wait_for_ip=True)
    assert started.state == "running"

    snap = await provider.create_snapshot("win-test", "clean")
    assert snap.name == "clean" and snap.machine_name == "win-test"

    restored = await provider.restore_snapshot("win-test", "clean")
    assert restored.name == "win-test"

    await provider.stop("win-test", force=True)
    await provider.delete_snapshot("win-test", "clean")
    await provider.delete("win-test", remove_disks=True)

    base_vhdx = tmp_path / "base.vhdx"
    base_vhdx.write_bytes(b"fake")
    cloned = await provider.clone_differencing(
        "win-clone", base_vhdx=base_vhdx, dest_dir=tmp_path / "vms"
    )
    assert cloned.name == "win-test"
    assert mock_ps.call_count >= 9


def test_machine_cli_subcommands(mocker: MockerFixture) -> None:
    fake = mocker.MagicMock(spec=HyperVMachineProvider)
    fake.check_permissions = AsyncMock(
        return_value=HyperVPermissionStatus(
            powershell_path="pwsh",
            hyperv_module_installed=True,
            is_hyperv_admin=True,
            switches=("Default Switch",),
            ready=True,
        )
    )
    fake.list_machines = AsyncMock(
        return_value=[
            MachineInfo(
                name="iris-win11-poc",
                provider="hyperv",
                state="running",
                ip_address="172.25.78.214",
                snapshots=("clean-base",),
            )
        ]
    )
    fake.restore_snapshot = AsyncMock(
        return_value=MachineInfo(
            name="iris-win11-poc",
            provider="hyperv",
            state="running",
            ip_address="172.25.78.214",
            snapshots=("clean-base",),
        )
    )
    mocker.patch("iris.cli.machines._provider", return_value=fake)

    runner = CliRunner()
    res_doc = runner.invoke(app, ["machine", "doctor", "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    assert json.loads(res_doc.output)["ready"] is True

    res_list = runner.invoke(app, ["machine", "list", "--json"])
    assert res_list.exit_code == 0, res_list.output
    assert json.loads(res_list.output)["machines"][0]["name"] == "iris-win11-poc"

    res_restore = runner.invoke(
        app, ["machine", "restore", "iris-win11-poc", "clean-base", "--json"]
    )
    assert res_restore.exit_code == 0, res_restore.output
    assert json.loads(res_restore.output)["state"] == "running"

    # Verify human-friendly Rich TTY rendering when should_use_json is False
    mocker.patch("iris.cli.machines.should_use_json", return_value=False)
    res_tty = runner.invoke(app, ["machine", "list"])
    assert res_tty.exit_code == 0, res_tty.output
    assert "iris-win11-poc" in res_tty.output
    assert "172.25.78.214" in res_tty.output
    assert not res_tty.output.lstrip().startswith("{")


@pytest.mark.asyncio
async def test_mcp_machine_tools_end_to_end(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
    mocker: MockerFixture,
) -> None:
    provider = mocker.MagicMock()
    provider.provider_name = "hyperv"
    vm = MachineInfo(
        name="iris-win11-poc",
        provider="hyperv",
        state="running",
        ip_address="172.25.78.214",
        snapshots=("clean-base",),
    )
    provider.list_machines = AsyncMock(return_value=[vm])
    provider.start = AsyncMock(return_value=vm)
    provider.stop = AsyncMock(return_value=None)
    provider.restart = AsyncMock(return_value=vm)
    provider.create_snapshot = AsyncMock(
        return_value=MachineSnapshot(name="snap1", machine_name="iris-win11-poc")
    )
    provider.restore_snapshot = AsyncMock(return_value=vm)

    primitives = AsyncPrimitives(
        driver=make_driver([make_screenshot()]),
        grounder=make_grounder(),
        vision=make_vision(),
    )
    server = create_mcp_server(primitives=primitives, machine_provider=provider)
    tool_names = {t.name for t in await server.list_tools()}
    assert {
        "iris_machine_list",
        "iris_machine_start",
        "iris_machine_stop",
        "iris_machine_restart",
        "iris_machine_snapshot",
        "iris_machine_restore",
    }.issubset(tool_names)

    res: Any = await server.call_tool("iris_machine_list", {})
    payload = res.structured_content or json.loads(res.content[0].text)
    assert payload["provider"] == "hyperv"
    assert payload["machines"][0]["ip_address"] == "172.25.78.214"

    await server.call_tool(
        "iris_machine_restore", {"name": "iris-win11-poc", "snapshot_name": "clean-base"}
    )
    provider.restore_snapshot.assert_awaited_once_with("iris-win11-poc", "clean-base")
