"""Unit tests for VirtualBoxMachineProvider and auto provider selection."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture
from typer.testing import CliRunner

from iris.cli.app import app
from iris.core.protocols import MachineProvider
from iris.core.types import MachineInfo
from iris.machines import (
    HyperVMachineProvider,
    VirtualBoxMachineProvider,
    VirtualBoxPermissionStatus,
    create_machine_provider,
    map_vbox_state,
    parse_vbox_guest_ip,
    parse_vbox_list_vms,
    parse_vbox_snapshots,
    parse_vbox_vminfo,
)


def test_virtualbox_parsers() -> None:
    assert isinstance(create_machine_provider("virtualbox"), MachineProvider)
    assert map_vbox_state("running") == "running"
    assert map_vbox_state("poweroff") == "off"
    assert map_vbox_state("aborted") == "off"
    assert map_vbox_state("saved") == "saved"
    assert map_vbox_state("paused") == "paused"
    assert map_vbox_state("mystery") == "unknown"

    vms = parse_vbox_list_vms(
        '"win11-home-qa" {11111111-2222-3333-4444-555555555555}\n'
        '"ubuntu-dev" {aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}\n'
    )
    assert vms == [
        ("win11-home-qa", "11111111-2222-3333-4444-555555555555"),
        ("ubuntu-dev", "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
    ]

    info = parse_vbox_vminfo(
        'name="win11-home-qa"\nVMState="running"\ncpus=4\nmemory=6144\n'
    )
    assert info == {
        "name": "win11-home-qa",
        "VMState": "running",
        "cpus": "4",
        "memory": "6144",
    }

    snaps = parse_vbox_snapshots(
        'SnapshotName="clean-base"\n'
        'SnapshotUUID="uuid-1"\n'
        'SnapshotName-1="after-login"\n'
    )
    assert snaps == ("clean-base", "after-login")

    assert parse_vbox_guest_ip("Value: 192.168.56.101\n") == "192.168.56.101"
    assert parse_vbox_guest_ip("No value set!\n") is None


def test_auto_provider_falls_back_to_virtualbox_on_windows_home(mocker: MockerFixture) -> None:
    mocker.patch("iris.machines._is_hyperv_available", return_value=False)
    mocker.patch("iris.machines.find_vboxmanage", return_value="C:\\VBox\\VBoxManage.exe")
    drv = create_machine_provider("auto")
    assert isinstance(drv, VirtualBoxMachineProvider)

    mocker.patch("iris.machines._is_hyperv_available", return_value=True)
    drv2 = create_machine_provider("auto")
    assert isinstance(drv2, HyperVMachineProvider)


@pytest.mark.asyncio
async def test_virtualbox_provider_lifecycle_methods(mocker: MockerFixture) -> None:
    provider = VirtualBoxMachineProvider(vboxmanage_path="VBoxManage")
    state = {"vm_state": "poweroff"}

    async def _fake_vbox(
        args: list[str], *, timeout_s: float = 120.0, allow_fail: bool = False
    ) -> tuple[int, str, str]:
        del timeout_s, allow_fail
        cmd = args[0]
        if cmd == "--version":
            return 0, "7.1.4r165100", ""
        if cmd == "list":
            return 0, '"win11-home" {1234-5678}', ""
        if cmd == "showvminfo":
            return 0, f'name="win11-home"\nVMState="{state["vm_state"]}"\ncpus=4\nmemory=4096\n', ""
        if cmd == "guestproperty":
            if state["vm_state"] == "running" and "/Net/0/" in args[3]:
                return 0, "Value: 192.168.56.102", ""
            return 0, "No value set!", ""
        if cmd == "startvm":
            state["vm_state"] = "running"
            return 0, "", ""
        if cmd == "controlvm":
            if args[2] in ("poweroff", "acpipowerbutton"):
                state["vm_state"] = "poweroff"
            return 0, "", ""
        if cmd == "snapshot":
            if args[2] == "list":
                return 0, 'SnapshotName="clean-base"\n', ""
            return 0, "", ""
        return 0, "", ""

    mock_vbox = mocker.patch.object(provider, "_run_vbox", side_effect=_fake_vbox)

    status = await provider.check_permissions()
    assert status.ready is True
    assert status.version == "7.1.4r165100"

    vms = await provider.list_machines()
    assert len(vms) == 1
    assert vms[0].name == "win11-home"
    assert vms[0].state == "off"

    started = await provider.start("win11-home", wait_for_ip=True)
    assert started.state == "running"
    assert started.ip_address == "192.168.56.102"

    snap = await provider.create_snapshot("win11-home", "clean-base")
    assert snap.name == "clean-base"

    restored = await provider.restore_snapshot("win11-home", "clean-base")
    assert restored.state == "running"

    cloned = await provider.clone_linked(
        "win11-clone", source_vm="win11-home", snapshot_name="clean-base", start_vm=False
    )
    assert cloned.provider == "virtualbox"

    await provider.delete_snapshot("win11-home", "clean-base")
    await provider.delete("win11-home", remove_disks=True)
    assert mock_vbox.call_count >= 10


def test_machine_cli_virtualbox_provider(mocker: MockerFixture) -> None:
    fake = mocker.MagicMock(spec=VirtualBoxMachineProvider)
    fake.provider_name = "virtualbox"
    fake.check_permissions = AsyncMock(
        return_value=VirtualBoxPermissionStatus(
            vboxmanage_path="VBoxManage", version="7.1.4", ready=True
        )
    )
    fake.list_machines = AsyncMock(
        return_value=[
            MachineInfo(
                name="win11-home",
                provider="virtualbox",
                state="running",
                ip_address="192.168.56.102",
                cpu_count=4,
                memory_mb=4096,
                snapshots=("clean-base",),
            )
        ]
    )
    mocker.patch("iris.cli.machines._provider", return_value=fake)

    runner = CliRunner()
    res_doc = runner.invoke(app, ["machine", "doctor", "--provider", "virtualbox", "--json"])
    assert res_doc.exit_code == 0, res_doc.output
    assert json.loads(res_doc.output)["version"] == "7.1.4"

    res_list = runner.invoke(app, ["machine", "list", "--provider", "virtualbox", "--json"])
    assert res_list.exit_code == 0, res_list.output
    data = json.loads(res_list.output)
    assert data["provider"] == "virtualbox"
    assert data["machines"][0]["ip_address"] == "192.168.56.102"
