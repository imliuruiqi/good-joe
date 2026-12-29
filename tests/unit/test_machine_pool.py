"""Unit tests for concurrent isolated VM pool (`MachinePool` & `MachineLease`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from iris.core.errors import MachineError
from iris.core.types import MachineInfo
from iris.drivers.rdp import RDPDriver
from iris.drivers.remote import RemoteWorkerDriver
from iris.machines import HyperVMachineProvider, MachinePool


@pytest.mark.asyncio
async def test_static_pool_exclusive_concurrency_and_snapshot_reset(
    mocker: MockerFixture,
) -> None:
    provider = mocker.MagicMock()
    provider.provider_name = "hyperv"
    provider.start = AsyncMock(
        side_effect=lambda name, **_: MachineInfo(
            name=name,
            provider="hyperv",
            state="running",
            ip_address="172.25.0.10" if name == "vm-1" else "172.25.0.11",
            snapshots=("clean-base",),
        )
    )
    provider.restore_snapshot = AsyncMock(return_value=None)
    provider.stop = AsyncMock(return_value=None)

    pool = MachinePool(
        provider,
        machines=["vm-1", "vm-2"],
        rdp_username="iris",
        rdp_password="pw",
        reset_snapshot="clean-base",
    )
    assert pool.capacity == 2

    active: set[str] = set()
    max_concurrent = 0
    seen_vms: list[str] = []

    async def worker(task_id: int) -> None:
        nonlocal max_concurrent
        async with pool.acquire() as lease:
            assert isinstance(lease.driver, RDPDriver)
            assert lease.machine.name not in active  # strictly exclusive
            active.add(lease.machine.name)
            max_concurrent = max(max_concurrent, len(active))
            seen_vms.append(f"{task_id}:{lease.machine.name}")
            await asyncio.sleep(0.02)
            active.remove(lease.machine.name)

    async with pool:
        await asyncio.gather(*(worker(i) for i in range(4)))

    assert max_concurrent == 2
    assert len(seen_vms) == 4
    assert provider.restore_snapshot.await_count == 4


@pytest.mark.asyncio
async def test_static_pool_remote_worker_mode_and_error_recovery(
    mocker: MockerFixture,
) -> None:
    provider = mocker.MagicMock()
    provider.provider_name = "virtualbox"
    provider.start = AsyncMock(
        return_value=MachineInfo(
            name="vm-gpu",
            provider="virtualbox",
            state="running",
            ip_address="192.168.56.5",
        )
    )
    provider.restore_snapshot = AsyncMock(return_value=None)
    provider.stop = AsyncMock(return_value=None)

    pool = MachinePool(
        provider,
        machines=["vm-gpu"],
        remote_port=8765,
        remote_token="tok",
        reset_snapshot="clean",
        stop_on_release=True,
    )

    with pytest.raises(RuntimeError, match="task crashed"):
        async with pool.acquire() as lease:
            assert isinstance(lease.driver, RemoteWorkerDriver)
            assert lease.driver.remote_config.url == "http://192.168.56.5:8765"
            raise RuntimeError("task crashed")

    # Even after exception, snapshot reset, stop, and queue return must all execute
    provider.restore_snapshot.assert_awaited_once_with("vm-gpu", "clean")
    provider.stop.assert_awaited_once_with("vm-gpu")
    async with pool.acquire(reset_after=False) as lease2:
        assert lease2.machine.name == "vm-gpu"


@pytest.mark.asyncio
async def test_ephemeral_differencing_pool_clone_and_cleanup(
    mocker: MockerFixture, tmp_path: Path
) -> None:
    provider = HyperVMachineProvider(powershell_path="pwsh")
    base = tmp_path / "base.vhdx"
    base.write_bytes(b"vhdx")

    mocker.patch.object(
        provider,
        "clone_differencing",
        new=AsyncMock(
            side_effect=lambda name, **_: MachineInfo(
                name=name,
                provider="hyperv",
                state="running",
                ip_address="172.25.0.88",
            )
        ),
    )
    delete_mock = mocker.patch.object(provider, "delete", new=AsyncMock(return_value=None))

    pool = MachinePool(
        provider,
        base_vhdx=base,
        dest_dir=tmp_path / "clones",
        max_workers=2,
        rdp_username="iris",
        rdp_password="pw",
    )
    async with pool.acquire() as lease:
        assert lease.ephemeral is True
        assert lease.machine.name.startswith("iris-ephemeral-")
        clone_name = lease.machine.name

    delete_mock.assert_awaited_once_with(clone_name, remove_disks=True)


def test_machine_pool_validation_errors(mocker: MockerFixture, tmp_path: Path) -> None:
    provider = mocker.MagicMock()
    with pytest.raises(MachineError, match="requires either"):
        MachinePool(provider)
    with pytest.raises(MachineError, match="dest_dir"):
        MachinePool(HyperVMachineProvider(), base_vhdx=tmp_path / "b.vhdx")
    with pytest.raises(MachineError, match="HyperVMachineProvider"):
        MachinePool(provider, base_vhdx=tmp_path / "b.vhdx", dest_dir=tmp_path)


def test_android_remote_tcp_auto_connect(mocker: MockerFixture) -> None:
    from iris.drivers import AndroidDriver, is_adb_tcp_serial

    assert is_adb_tcp_serial("192.168.1.50:5555") is True
    assert is_adb_tcp_serial("redroid-01.lan:5555") is True
    assert is_adb_tcp_serial("emulator-5554") is False
    assert is_adb_tcp_serial("R3CN90ABCDE") is False

    connect_mock = mocker.patch(
        "iris.drivers.android.adb_connect", return_value="connected to 10.0.1.50:5555"
    )
    drv = AndroidDriver(serial="10.0.1.50:5555")
    assert drv.serial == "10.0.1.50:5555"
    assert drv.serial == "10.0.1.50:5555"  # only connects once
    connect_mock.assert_called_once()
