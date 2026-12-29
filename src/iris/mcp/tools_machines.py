"""MCP tools for agentless virtual machine lifecycle control (Hyper-V, etc.)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer

from iris.core.protocols import MachineProvider


def register_machine_tools(
    server: MCPServer,
    get_provider: Callable[[], MachineProvider],
) -> None:
    """Register VM lifecycle tools on the Iris MCP server."""

    @server.tool(
        name="iris_machine_list",
        description=(
            "List isolated virtual machines managed by the active MachineProvider (e.g. Hyper-V), "
            "returning each VM's name, state, IPv4 address, CPU/RAM, and saved snapshots."
        ),
    )
    async def iris_machine_list() -> dict[str, Any]:
        provider = get_provider()
        vms = await provider.list_machines()
        return {
            "provider": provider.provider_name,
            "machines": [vm.model_dump() for vm in vms],
        }

    @server.tool(
        name="iris_machine_start",
        description=(
            "Power on a managed virtual machine and optionally wait until its IPv4 address "
            "is ready for RDP automation."
        ),
    )
    async def iris_machine_start(
        name: str,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        info = await get_provider().start(name, wait_for_ip=wait_for_ip, timeout_s=timeout_s)
        return info.model_dump()

    @server.tool(
        name="iris_machine_stop",
        description="Shut down a managed virtual machine (set force=True for hard power-off).",
    )
    async def iris_machine_stop(name: str, force: bool = False) -> dict[str, Any]:
        await get_provider().stop(name, force=force)
        return {"name": name, "stopped": True, "force": force}

    @server.tool(
        name="iris_machine_restart",
        description="Restart a managed virtual machine and optionally wait for IPv4 readiness.",
    )
    async def iris_machine_restart(
        name: str,
        force: bool = False,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        info = await get_provider().restart(
            name, force=force, wait_for_ip=wait_for_ip, timeout_s=timeout_s
        )
        return info.model_dump()

    @server.tool(
        name="iris_machine_snapshot",
        description="Save a named checkpoint/snapshot of a managed virtual machine.",
    )
    async def iris_machine_snapshot(name: str, snapshot_name: str) -> dict[str, Any]:
        snap = await get_provider().create_snapshot(name, snapshot_name)
        return snap.model_dump()

    @server.tool(
        name="iris_machine_restore",
        description=(
            "Revert a managed virtual machine back to a previously saved clean snapshot "
            "(useful for resetting dirty test environments in seconds)."
        ),
    )
    async def iris_machine_restore(name: str, snapshot_name: str) -> dict[str, Any]:
        info = await get_provider().restore_snapshot(name, snapshot_name)
        return info.model_dump()
