"""Agentless Oracle VirtualBox VM lifecycle provider (Windows Home, Pro, macOS, Linux)."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict

from iris.core.errors import MachineError
from iris.core.types import DisplayInfo, MachineInfo, MachineSnapshot, MachineState, Screenshot
from iris.machines.hyperv import extract_ipv4

_VBOX_LIST_RE = re.compile(r'^"(.+?)"\s+\{([^}]+)\}\s*$')
_VBOX_DEFAULT_WINDOWS_PATHS = (
    Path(r"C:\Program Files\Oracle\VirtualBox\VBoxManage.exe"),
    Path(r"C:\Program Files (x86)\Oracle\VirtualBox\VBoxManage.exe"),
)

_VBOX_STATE_MAP: dict[str, MachineState] = {
    "running": "running",
    "poweroff": "off",
    "aborted": "off",
    "saved": "saved",
    "paused": "paused",
    "starting": "starting",
    "stopping": "stopping",
    "restoring": "starting",
    "livesnapshotting": "running",
}


class VirtualBoxPermissionStatus(BaseModel):
    """Diagnostic status of Oracle VirtualBox (`VBoxManage`) availability."""

    model_config = ConfigDict(frozen=True)

    provider: str = "virtualbox"
    vboxmanage_path: str | None = None
    version: str | None = None
    ready: bool = False
    hint: str | None = None


def find_vboxmanage(explicit_path: str | None = None) -> str | None:
    """Locate `VBoxManage` on PATH or standard Windows VirtualBox install directories."""
    if explicit_path:
        return explicit_path
    found = shutil.which("VBoxManage") or shutil.which("vboxmanage")
    if found:
        return found
    for candidate in _VBOX_DEFAULT_WINDOWS_PATHS:
        if candidate.exists():
            return str(candidate)
    return None


def map_vbox_state(raw_state: str) -> MachineState:
    """Normalize a VirtualBox `VMState` string into Iris `MachineState`."""
    return _VBOX_STATE_MAP.get(raw_state.strip().lower(), "unknown")


def parse_vbox_list_vms(output: str) -> list[tuple[str, str]]:
    """Parse `VBoxManage list vms` output into `(name, uuid)` tuples."""
    vms: list[tuple[str, str]] = []
    for raw_line in output.splitlines():
        match = _VBOX_LIST_RE.match(raw_line.strip())
        if match:
            vms.append((match.group(1), match.group(2)))
    return vms


def parse_vbox_vminfo(output: str) -> dict[str, str]:
    """Parse `VBoxManage showvminfo <name> --machinereadable` key=value lines."""
    info: dict[str, str] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().strip('"')
        val = val.strip()
        if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
            val = val[1:-1]
        info[key] = val
    return info


def parse_vbox_snapshots(output: str) -> tuple[str, ...]:
    """Parse `VBoxManage snapshot <name> list --machinereadable` snapshot names."""
    names: list[str] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line.startswith("SnapshotName"):
            continue
        if "=" not in line:
            continue
        _, val = line.split("=", 1)
        cleaned = val.strip().strip('"')
        if cleaned:
            names.append(cleaned)
    return tuple(names)


def parse_vbox_guest_ip(output: str) -> str | None:
    """Parse `VBoxManage guestproperty get ...` output and return a valid IPv4 if set."""
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line.lower().startswith("value:"):
            candidate = line.split(":", 1)[1].strip()
            return extract_ipv4(candidate)
    return None


class VirtualBoxMachineProvider:
    """Agentless Oracle VirtualBox VM lifecycle provider (works on Windows Home/Pro/macOS/Linux)."""

    def __init__(self, *, vboxmanage_path: str | None = None) -> None:
        self._vboxmanage_path = vboxmanage_path

    @property
    def provider_name(self) -> str:
        return "virtualbox"

    def _resolve_exe(self) -> str:
        exe = find_vboxmanage(self._vboxmanage_path)
        if not exe:
            raise MachineError(
                "Oracle VirtualBox (`VBoxManage`) not found. "
                "Install VirtualBox (free & open-source, works on Windows Home): "
                "winget install Oracle.VirtualBox"
            )
        return exe

    def _run_vbox_sync(
        self,
        args: list[str],
        *,
        timeout_s: float = 120.0,
        allow_fail: bool = False,
    ) -> tuple[int, str, str]:
        exe = self._resolve_exe()
        proc = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0 and not allow_fail:
            detail = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            raise MachineError(f"VBoxManage {' '.join(args[:2])} failed: {detail}")
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    async def _run_vbox(
        self,
        args: list[str],
        *,
        timeout_s: float = 120.0,
        allow_fail: bool = False,
    ) -> tuple[int, str, str]:
        return await asyncio.to_thread(
            self._run_vbox_sync, args, timeout_s=timeout_s, allow_fail=allow_fail
        )

    async def check_permissions(self) -> VirtualBoxPermissionStatus:
        """Check whether `VBoxManage` is installed and callable."""
        exe = await asyncio.to_thread(find_vboxmanage, self._vboxmanage_path)
        if not exe:
            return VirtualBoxPermissionStatus(
                hint=(
                    "VirtualBox not found. Windows Home/macOS/Linux users can install it via: "
                    "winget install Oracle.VirtualBox"
                )
            )
        rc, out, err = await self._run_vbox(["--version"], timeout_s=15.0, allow_fail=True)
        if rc != 0:
            return VirtualBoxPermissionStatus(
                vboxmanage_path=exe,
                hint=f"VBoxManage --version failed: {err or out}",
            )
        return VirtualBoxPermissionStatus(
            vboxmanage_path=exe,
            version=out.splitlines()[0].strip() if out else None,
            ready=True,
        )

    async def _query_guest_ip(self, name: str) -> str | None:
        for nic_idx in range(4):
            rc, out, _ = await self._run_vbox(
                ["guestproperty", "get", name, f"/VirtualBox/GuestInfo/Net/{nic_idx}/V4/IP"],
                timeout_s=10.0,
                allow_fail=True,
            )
            if rc == 0:
                ip = parse_vbox_guest_ip(out)
                if ip:
                    return ip
        return None

    async def _query_snapshots(self, name: str) -> tuple[str, ...]:
        rc, out, _ = await self._run_vbox(
            ["snapshot", name, "list", "--machinereadable"],
            timeout_s=15.0,
            allow_fail=True,
        )
        return parse_vbox_snapshots(out) if rc == 0 else ()

    async def inspect(self, name: str) -> MachineInfo:
        """Return live state, resources, IPv4, and snapshots for VirtualBox VM `name`."""
        _, out, _ = await self._run_vbox(["showvminfo", name, "--machinereadable"], timeout_s=30.0)
        kv = parse_vbox_vminfo(out)
        state = map_vbox_state(kv.get("VMState", "unknown"))
        cpu = int(kv["cpus"]) if kv.get("cpus", "").isdigit() else None
        mem_mb = int(kv["memory"]) if kv.get("memory", "").isdigit() else None
        ip = await self._query_guest_ip(name) if state == "running" else None
        snaps = await self._query_snapshots(name)
        return MachineInfo(
            name=kv.get("name", name),
            provider="virtualbox",
            state=state,
            ip_address=ip,
            cpu_count=cpu,
            memory_mb=mem_mb,
            snapshots=snaps,
        )

    async def list_machines(self) -> list[MachineInfo]:
        """List all registered VirtualBox VMs with live metadata."""
        _, out, _ = await self._run_vbox(["list", "vms"], timeout_s=30.0)
        entries = parse_vbox_list_vms(out)
        machines: list[MachineInfo] = []
        for vm_name, _ in entries:
            machines.append(await self.inspect(vm_name))
        return machines

    async def get_ip(self, name: str, *, timeout_s: float = 60.0) -> str:
        """Poll VirtualBox Guest Additions properties until VM `name` reports an IPv4 address."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            ip = await self._query_guest_ip(name)
            if ip:
                return ip
            if time.monotonic() >= deadline:
                raise MachineError(
                    f"Timed out after {timeout_s:.1f}s waiting for IPv4 on VirtualBox VM {name!r}. "
                    "Ensure VirtualBox Guest Additions are installed inside the VM."
                )
            await asyncio.sleep(1.0)

    async def start(
        self,
        name: str,
        *,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> MachineInfo:
        """Start VirtualBox VM `name` headlessly (idempotent if already running)."""
        info = await self.inspect(name)
        if info.state != "running":
            await self._run_vbox(["startvm", name, "--type", "headless"], timeout_s=60.0)
        if wait_for_ip:
            await self.get_ip(name, timeout_s=timeout_s)
        return await self.inspect(name)

    async def stop(self, name: str, *, force: bool = False) -> None:
        """Shut down VM `name` via ACPI power button, or hard poweroff when `force=True`."""
        info = await self.inspect(name)
        if info.state == "off":
            return
        action = "poweroff" if force else "acpipowerbutton"
        await self._run_vbox(["controlvm", name, action], timeout_s=60.0)

    async def restart(
        self,
        name: str,
        *,
        force: bool = False,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> MachineInfo:
        """Restart VM `name` and optionally wait for an IPv4 address."""
        if force:
            await self._run_vbox(["controlvm", name, "reset"], timeout_s=60.0)
        else:
            await self.stop(name, force=False)
            await asyncio.sleep(2.0)
            await self.start(name, wait_for_ip=False)
        if wait_for_ip:
            await asyncio.sleep(2.0)
            await self.get_ip(name, timeout_s=timeout_s)
        return await self.inspect(name)

    async def create_snapshot(self, name: str, snapshot_name: str) -> MachineSnapshot:
        """Take a named live/offline VirtualBox snapshot on VM `name`."""
        await self._run_vbox(
            ["snapshot", name, "take", snapshot_name, "--live"],
            timeout_s=120.0,
        )
        return MachineSnapshot(name=snapshot_name, machine_name=name)

    async def restore_snapshot(self, name: str, snapshot_name: str) -> MachineInfo:
        """Revert VM `name` to `snapshot_name` (powers off briefly if running, then resumes)."""
        before = await self.inspect(name)
        was_running = before.state == "running"
        if was_running:
            await self.stop(name, force=True)
        await self._run_vbox(["snapshot", name, "restore", snapshot_name], timeout_s=120.0)
        if was_running:
            return await self.start(name, wait_for_ip=False)
        return await self.inspect(name)

    async def delete_snapshot(self, name: str, snapshot_name: str) -> None:
        """Delete snapshot `snapshot_name` from VM `name`."""
        await self._run_vbox(["snapshot", name, "delete", snapshot_name], timeout_s=120.0)

    async def clone_linked(
        self,
        name: str,
        *,
        source_vm: str,
        snapshot_name: str,
        start_vm: bool = False,
    ) -> MachineInfo:
        """Create a fast linked clone from `source_vm`'s `snapshot_name`."""
        await self._run_vbox(
            [
                "clonevm",
                source_vm,
                "--snapshot",
                snapshot_name,
                "--options",
                "link",
                "--name",
                name,
                "--register",
            ],
            timeout_s=120.0,
        )
        if start_vm:
            return await self.start(name, wait_for_ip=True)
        return await self.inspect(name)

    async def delete(self, name: str, *, remove_disks: bool = False) -> None:
        """Power off and unregister VM `name` (optionally deleting its disk files)."""
        info = await self.inspect(name)
        if info.state != "off":
            await self.stop(name, force=True)
        args = ["unregistervm", name]
        if remove_disks:
            args.append("--delete")
        await self._run_vbox(args, timeout_s=60.0)

    async def capture_screenshot(self, name: str) -> Screenshot:
        """Capture an agentless PNG screenshot directly via `VBoxManage controlvm screenshotpng`."""
        def _capture_tmp() -> Image.Image:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                self._run_vbox_sync(["controlvm", name, "screenshotpng", str(tmp_path)])
                with Image.open(tmp_path) as img:
                    return img.convert("RGB")
            finally:
                tmp_path.unlink(missing_ok=True)

        rgb = await asyncio.to_thread(_capture_tmp)
        return Screenshot(
            image=rgb,
            display=DisplayInfo(
                name=f"virtualbox:{name}",
                width=rgb.width,
                height=rgb.height,
                scale_factor=1.0,
                is_primary=True,
            ),
        )
