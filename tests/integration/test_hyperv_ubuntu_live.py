"""Opt-in live integration test: Windows host -> Hyper-V Ubuntu GNOME Desktop worker.

Run explicitly on a Windows Pro/Enterprise host with a prepared Ubuntu Hyper-V VM
running `iris worker --host 0.0.0.0 --port 8765 --token ubuntu-live`:
    uv run pytest tests/integration/test_hyperv_ubuntu_live.py -m integration -v -s
"""

from __future__ import annotations

import os

import pytest

from iris.core.config import RemoteDriverConfig
from iris.core.types import NormalizedPoint
from iris.drivers.remote import RemoteWorkerDriver
from iris.machines.hyperv import HyperVMachineProvider


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hyperv_ubuntu_gnome_remote_worker_live() -> None:
    vm_name = os.environ.get("IRIS_TEST_UBUNTU_VM", "iris-ubuntu-poc")
    worker_port = int(os.environ.get("IRIS_TEST_UBUNTU_WORKER_PORT", "8765"))
    worker_token = os.environ.get("IRIS_TEST_UBUNTU_WORKER_TOKEN", "ubuntu-live")
    snapshot_name = os.environ.get("IRIS_TEST_UBUNTU_SNAPSHOT", "clean-base")

    provider = HyperVMachineProvider()
    perm = await provider.check_permissions()
    if not perm.ready:
        pytest.skip(f"Hyper-V not ready: {perm.hint}")

    vms = await provider.list_machines()
    if not any(v.name == vm_name for v in vms):
        pytest.skip(f"Hyper-V Ubuntu VM {vm_name!r} not found.")

    info = await provider.start(vm_name, wait_for_ip=True, timeout_s=60.0)
    assert info.ip_address is not None

    cfg = RemoteDriverConfig(
        url=f"http://{info.ip_address}:{worker_port}",
        token=worker_token,
        lossless=False,
        jpeg_quality=85,
    )
    async with RemoteWorkerDriver(cfg) as driver:
        disp = driver.display_info()
        assert disp.width > 0 and disp.height > 0
        shot = await driver.screenshot()
        assert shot.width == disp.width and shot.height == disp.height
        # Harmless mouse move on Ubuntu GNOME desktop
        await driver.move(NormalizedPoint(x=0.5, y=0.5))

    if snapshot_name in info.snapshots:
        restored = await provider.restore_snapshot(vm_name, snapshot_name)
        assert restored.name == vm_name
