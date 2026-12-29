"""Opt-in live integration test for HyperVMachineProvider + agentless RDPDriver.

Run explicitly on a Windows Pro/Enterprise host with a prepared Hyper-V VM:
    uv run pytest tests/integration/test_hyperv_rdp_live.py -m integration -v -s
"""

from __future__ import annotations

import os

import pytest

from iris.core.config import RdpConfig
from iris.core.types import NormalizedPoint
from iris.drivers.rdp import RDPDriver
from iris.engine.diff import compare_screenshots
from iris.machines.hyperv import HyperVMachineProvider


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hyperv_and_agentless_rdp_end_to_end() -> None:
    vm_name = os.environ.get("IRIS_TEST_HYPERV_VM", "iris-win11-poc")
    username = os.environ.get("IRIS_TEST_RDP_USER", "iris")
    password = os.environ.get("IRIS_TEST_RDP_PASSWORD", "IrisTest2026!")
    snapshot_name = os.environ.get("IRIS_TEST_HYPERV_SNAPSHOT", "clean-base")

    provider = HyperVMachineProvider()
    perm = await provider.check_permissions()
    if not perm.ready:
        pytest.skip(f"Hyper-V not ready: {perm.hint}")

    vms = await provider.list_machines()
    if not any(v.name == vm_name for v in vms):
        pytest.skip(f"Hyper-V VM {vm_name!r} not found.")

    info = await provider.start(vm_name, wait_for_ip=True, timeout_s=60.0)
    assert info.ip_address is not None

    rdp_cfg = RdpConfig(
        host=info.ip_address,
        username=username,
        password=password,
        width=1920,
        height=1080,
        show_wallpaper=False,
        initial_frame_wait_s=2.0,
    )
    async with RDPDriver(rdp_cfg) as driver:
        before = await driver.screenshot()
        assert before.width == 1920
        assert before.height == 1080

        # Open Notepad via Win+R and type English + Chinese Unicode natively
        await driver.press(["win", "r"])
        await driver.wait(0.8)
        await driver.type_text("notepad")
        await driver.press(["enter"])
        await driver.wait(1.5)
        await driver.type_text("Iris Agentless RDP Test 2026 - 中文原生输入测试！")
        await driver.wait(0.8)

        after = await driver.screenshot()
        diff = compare_screenshots(before, after)
        assert diff.changed, f"Expected Notepad & Chinese input to change screen, got {diff}"

        # Move + click harmlessly inside Notepad text area
        await driver.click(NormalizedPoint(x=0.5, y=0.5))

    # Restore clean snapshot if present so the VM stays pristine
    if snapshot_name in info.snapshots:
        restored = await provider.restore_snapshot(vm_name, snapshot_name)
        assert restored.name == vm_name


@pytest.mark.integration
@pytest.mark.asyncio
async def test_machine_pool_live_acquire_and_reset() -> None:
    from iris.machines import MachinePool

    vm_name = os.environ.get("IRIS_TEST_HYPERV_VM", "iris-win11-poc")
    username = os.environ.get("IRIS_TEST_RDP_USER", "iris")
    password = os.environ.get("IRIS_TEST_RDP_PASSWORD", "IrisTest2026!")
    snapshot_name = os.environ.get("IRIS_TEST_HYPERV_SNAPSHOT", "clean-base")

    provider = HyperVMachineProvider()
    perm = await provider.check_permissions()
    if not perm.ready:
        pytest.skip(f"Hyper-V not ready: {perm.hint}")
    if not any(v.name == vm_name for v in await provider.list_machines()):
        pytest.skip(f"Hyper-V VM {vm_name!r} not found.")

    pool = MachinePool(
        provider,
        machines=[vm_name],
        rdp_username=username,
        rdp_password=password,
        reset_snapshot=snapshot_name,
    )
    async with pool, pool.acquire() as lease:
        shot = await lease.driver.screenshot()
        assert shot.width == 1920 and shot.height == 1080
        assert lease.machine.ip_address is not None
