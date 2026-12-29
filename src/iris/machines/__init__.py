"""Virtual machine and sandbox lifecycle providers (`MachineProvider`)."""

from __future__ import annotations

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
from iris.machines.unattend import build_single_file_iso, generate_autounattend_xml

MachineProviderKind = Literal["hyperv"]


def create_machine_provider(kind: MachineProviderKind = "hyperv") -> MachineProvider:
    """Instantiate a concrete `MachineProvider` backend."""
    if kind == "hyperv":
        return HyperVMachineProvider()
    raise MachineError(f"Unsupported machine provider: {kind!r}")


__all__ = [
    "HyperVMachineProvider",
    "HyperVPermissionStatus",
    "MachineProvider",
    "MachineProviderKind",
    "build_single_file_iso",
    "create_machine_provider",
    "decode_rgb565_thumbnail",
    "escape_ps_single_quoted",
    "extract_ipv4",
    "generate_autounattend_xml",
    "map_hyperv_state",
    "parse_vm_records",
]
