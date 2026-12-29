"""Virtual machine and sandbox lifecycle providers (`MachineProvider`)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import Literal

from iris.core.errors import MachineError
from iris.core.protocols import MachineProvider
from iris.machines.hyperv import (
    HyperVMachineProvider,
    HyperVPermissionStatus,
    decode_rgb565_thumbnail,
    escape_ps_single_quoted,
    extract_ipv4,
    map_hyperv_state,
    parse_vm_records,
)
from iris.machines.pool import MachineLease, MachinePool
from iris.machines.unattend import build_single_file_iso, generate_autounattend_xml
from iris.machines.virtualbox import (
    VirtualBoxMachineProvider,
    VirtualBoxPermissionStatus,
    find_vboxmanage,
    map_vbox_state,
    parse_vbox_guest_ip,
    parse_vbox_list_vms,
    parse_vbox_snapshots,
    parse_vbox_vminfo,
)

MachineProviderKind = Literal["auto", "hyperv", "virtualbox"]


def _is_hyperv_available() -> bool:
    """Return True on Windows when the Hyper-V PowerShell module is installed."""
    if sys.platform != "win32":
        return False
    exe = shutil.which("pwsh") or shutil.which("powershell")
    if not exe:
        return False
    try:
        proc = subprocess.run(
            [
                exe,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[bool](Get-Module -ListAvailable Hyper-V)",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0 and "true" in proc.stdout.strip().lower()
    except Exception:
        return False


def create_machine_provider(kind: MachineProviderKind = "auto") -> MachineProvider:
    """Instantiate a concrete `MachineProvider` (`hyperv`, `virtualbox`, or `auto`).

    In `"auto"` mode: selects `HyperVMachineProvider` on Windows Pro/Enterprise when Hyper-V
    is installed, and falls back to `VirtualBoxMachineProvider` on Windows Home / macOS / Linux.
    """
    if kind == "hyperv":
        return HyperVMachineProvider()
    if kind == "virtualbox":
        return VirtualBoxMachineProvider()
    if kind == "auto":
        if _is_hyperv_available():
            return HyperVMachineProvider()
        if find_vboxmanage() is not None:
            return VirtualBoxMachineProvider()
        return HyperVMachineProvider() if sys.platform == "win32" else VirtualBoxMachineProvider()
    raise MachineError(f"Unsupported machine provider: {kind!r}")


__all__ = [
    "HyperVMachineProvider",
    "HyperVPermissionStatus",
    "MachineLease",
    "MachinePool",
    "MachineProvider",
    "MachineProviderKind",
    "VirtualBoxMachineProvider",
    "VirtualBoxPermissionStatus",
    "build_single_file_iso",
    "create_machine_provider",
    "decode_rgb565_thumbnail",
    "escape_ps_single_quoted",
    "extract_ipv4",
    "find_vboxmanage",
    "generate_autounattend_xml",
    "map_hyperv_state",
    "map_vbox_state",
    "parse_vbox_guest_ip",
    "parse_vbox_list_vms",
    "parse_vbox_snapshots",
    "parse_vbox_vminfo",
    "parse_vm_records",
]
