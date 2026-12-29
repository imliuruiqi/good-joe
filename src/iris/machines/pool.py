"""Concurrent isolated VM/sandbox lease pool (`MachinePool` & `MachineLease`)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from iris.core.config import DriverConfig, RdpConfig, RemoteDriverConfig
from iris.core.errors import MachineError
from iris.core.protocols import Driver, MachineProvider
from iris.core.types import MachineInfo
from iris.drivers.rdp import RDPDriver
from iris.drivers.remote import RemoteWorkerDriver
from iris.machines.hyperv import HyperVMachineProvider


@dataclass(frozen=True)
class MachineLease:
    """Exclusive handle to a running isolated VM and its connected `Driver`."""

    machine: MachineInfo
    driver: Driver
    ephemeral: bool = False


class MachinePool:
    """Concurrency-safe lease pool managing isolated VMs with automatic clean-state resets.

    Supports two deployment modes:
    1. **Static VM pool** (`machines=["vm-1", "vm-2"]`): leases existing VMs exclusively
       and reverts `reset_snapshot` (e.g. `"clean-base"`) after each lease completes.
    2. **Ephemeral Hyper-V differencing pool** (`base_vhdx=...`, `dest_dir=...`,
       `max_workers=N`): dynamically clones a fresh differencing VHDX VM per lease and
       destroys it (plus disk) on release.
    """

    def __init__(
        self,
        provider: MachineProvider,
        *,
        machines: Sequence[str] = (),
        base_vhdx: Path | str | None = None,
        dest_dir: Path | str | None = None,
        max_workers: int = 2,
        ephemeral_prefix: str = "iris-ephemeral",
        memory_mb: int = 4096,
        cpu_count: int = 4,
        switch_name: str = "Default Switch",
        reset_snapshot: str | None = "clean-base",
        stop_on_release: bool = False,
        rdp_username: str | None = None,
        rdp_password: str | None = None,
        rdp_port: int = 3389,
        rdp_width: int = 1920,
        rdp_height: int = 1080,
        remote_port: int | None = None,
        remote_token: str | None = None,
        driver_config: DriverConfig | None = None,
        startup_timeout_s: float = 120.0,
    ) -> None:
        self._provider = provider
        self._machines = list(machines)
        self._base_vhdx = Path(base_vhdx) if base_vhdx is not None else None
        self._dest_dir = Path(dest_dir) if dest_dir is not None else None
        self._ephemeral_mode = self._base_vhdx is not None
        if not self._machines and not self._ephemeral_mode:
            raise MachineError(
                "MachinePool requires either `machines=[...]` or `base_vhdx=...` + `dest_dir=...`."
            )
        if self._ephemeral_mode:
            if self._dest_dir is None:
                raise MachineError(
                    "Ephemeral MachinePool requires `dest_dir` alongside `base_vhdx`."
                )
            if not isinstance(provider, HyperVMachineProvider):
                raise MachineError(
                    "Ephemeral differencing VHDX mode requires `HyperVMachineProvider`."
                )

        self._max_workers = max(1, max_workers)
        self._ephemeral_prefix = ephemeral_prefix
        self._memory_mb = memory_mb
        self._cpu_count = cpu_count
        self._switch_name = switch_name
        self._reset_snapshot = reset_snapshot
        self._stop_on_release = stop_on_release
        self._rdp_username = rdp_username
        self._rdp_password = rdp_password
        self._rdp_port = rdp_port
        self._rdp_width = rdp_width
        self._rdp_height = rdp_height
        self._remote_port = remote_port
        self._remote_token = remote_token
        self._driver_config = driver_config
        self._startup_timeout_s = startup_timeout_s

        self._queue: asyncio.Queue[str] | None = None
        self._semaphore: asyncio.Semaphore | None = None

    @property
    def capacity(self) -> int:
        """Maximum number of concurrent VM leases supported by this pool."""
        return self._max_workers if self._ephemeral_mode else len(self._machines)

    def _ensure_primitives(self) -> None:
        if self._ephemeral_mode:
            if self._semaphore is None:
                self._semaphore = asyncio.Semaphore(self._max_workers)
        elif self._queue is None:
            q: asyncio.Queue[str] = asyncio.Queue()
            for name in self._machines:
                q.put_nowait(name)
            self._queue = q

    async def __aenter__(self) -> MachinePool:
        self._ensure_primitives()
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def _build_driver(self, ip_address: str) -> Driver:
        if self._remote_port is not None:
            return RemoteWorkerDriver(
                RemoteDriverConfig(
                    url=f"http://{ip_address}:{self._remote_port}",
                    token=self._remote_token,
                ),
                config=self._driver_config,
            )
        return RDPDriver(
            RdpConfig(
                host=ip_address,
                port=self._rdp_port,
                username=self._rdp_username,
                password=self._rdp_password,
                width=self._rdp_width,
                height=self._rdp_height,
            ),
            config=self._driver_config,
        )

    async def _close_driver(self, driver: Driver) -> None:
        close_fn = getattr(driver, "close", None)
        if callable(close_fn):
            res = close_fn()
            if asyncio.iscoroutine(res):
                with contextlib.suppress(Exception):
                    await res

    @contextlib.asynccontextmanager
    async def acquire(self, *, reset_after: bool = True) -> AsyncIterator[MachineLease]:
        """Acquire an exclusive VM lease and automatically clean/reset it on exit."""
        self._ensure_primitives()
        if self._ephemeral_mode:
            async with self._acquire_ephemeral() as lease:
                yield lease
            return
        async with self._acquire_static(reset_after=reset_after) as lease:
            yield lease

    @contextlib.asynccontextmanager
    async def _acquire_static(self, *, reset_after: bool) -> AsyncIterator[MachineLease]:
        assert self._queue is not None
        vm_name = await self._queue.get()
        driver: Driver | None = None
        try:
            info = await self._provider.start(
                vm_name, wait_for_ip=True, timeout_s=self._startup_timeout_s
            )
            if not info.ip_address:
                raise MachineError(f"VM {vm_name!r} did not report an IPv4 address.")
            driver = self._build_driver(info.ip_address)
            yield MachineLease(machine=info, driver=driver, ephemeral=False)
        finally:
            if driver is not None:
                await self._close_driver(driver)
            if reset_after and self._reset_snapshot:
                with contextlib.suppress(MachineError):
                    await self._provider.restore_snapshot(vm_name, self._reset_snapshot)
            if self._stop_on_release:
                with contextlib.suppress(MachineError):
                    await self._provider.stop(vm_name)
            self._queue.put_nowait(vm_name)

    @contextlib.asynccontextmanager
    async def _acquire_ephemeral(self) -> AsyncIterator[MachineLease]:
        assert self._semaphore is not None
        assert isinstance(self._provider, HyperVMachineProvider)
        assert self._base_vhdx is not None and self._dest_dir is not None

        await self._semaphore.acquire()
        clone_name = f"{self._ephemeral_prefix}-{uuid.uuid4().hex[:8]}"
        driver: Driver | None = None
        created = False
        try:
            info = await self._provider.clone_differencing(
                clone_name,
                base_vhdx=self._base_vhdx,
                dest_dir=self._dest_dir,
                memory_mb=self._memory_mb,
                cpu_count=self._cpu_count,
                switch_name=self._switch_name,
                start_vm=True,
            )
            created = True
            if not info.ip_address:
                raise MachineError(f"Cloned VM {clone_name!r} did not report an IPv4 address.")
            driver = self._build_driver(info.ip_address)
            yield MachineLease(machine=info, driver=driver, ephemeral=True)
        finally:
            if driver is not None:
                await self._close_driver(driver)
            if created:
                with contextlib.suppress(MachineError):
                    await self._provider.delete(clone_name, remove_disks=True)
            self._semaphore.release()
