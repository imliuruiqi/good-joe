"""CLI subcommands for agentless virtual machine lifecycle control (`iris machine ...`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from iris.cli._format import cli_guard, emit_json, live_status, render_kv_result, should_use_json
from iris.cli._options import JsonOpt
from iris.core.errors import MachineError
from iris.core.protocols import MachineProvider
from iris.core.types import MachineInfo, MachineState
from iris.engine.sync import run_sync
from iris.machines import (
    HyperVMachineProvider,
    HyperVPermissionStatus,
    MachineProviderKind,
    VirtualBoxMachineProvider,
    VirtualBoxPermissionStatus,
    create_machine_provider,
)

_console = Console()

ProviderOpt = Annotated[
    MachineProviderKind,
    typer.Option(
        "--provider",
        "-p",
        help=(
            "VM backend: auto (Hyper-V on Win Pro, VirtualBox on Home/macOS/Linux) "
            "| hyperv | virtualbox."
        ),
    ),
]

machine_app = typer.Typer(
    name="machine",
    help="Manage isolated virtual machines (Hyper-V / VirtualBox: start, stop, snapshot, clone).",
    no_args_is_help=True,
)


def _provider(kind: MachineProviderKind = "auto") -> MachineProvider:
    return create_machine_provider(kind)


def _state_badge(state: MachineState) -> str:
    if state == "running":
        return "[bold green]running[/bold green]"
    if state == "off":
        return "[dim]off[/dim]"
    if state in ("starting", "stopping"):
        return f"[cyan]{state}[/cyan]"
    if state in ("saved", "paused"):
        return f"[yellow]{state}[/yellow]"
    return f"[magenta]{state}[/magenta]"


def _format_memory(memory_mb: int | None) -> str:
    if memory_mb is None:
        return "-"
    if memory_mb >= 1024:
        return f"{memory_mb / 1024.0:.1f} GB"
    return f"{memory_mb} MB"


def _render_hyperv_doctor(status: HyperVPermissionStatus, *, json_output: bool) -> None:
    payload = status.model_dump()
    if should_use_json(json_output=json_output):
        emit_json(payload, indent=2)
        return

    table = Table(
        title="Iris Machine Diagnostics (Hyper-V)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Check", style="bold")
    table.add_column("Status")

    ready_badge = (
        "[bold green]READY[/bold green]" if status.ready else "[bold red]NOT READY[/bold red]"
    )
    mod_badge = (
        "[green]installed[/green]" if status.hyperv_module_installed else "[red]missing[/red]"
    )
    hv_admin = "[green]yes (no-UAC)[/green]" if status.is_hyperv_admin else "[yellow]no[/yellow]"
    elevated = "[green]yes[/green]" if status.is_admin else "[dim]no[/dim]"
    switches = ", ".join(status.switches) if status.switches else "[dim]none[/dim]"

    table.add_row("Overall", ready_badge)
    table.add_row("Hyper-V Module", mod_badge)
    table.add_row("Hyper-V Admins", hv_admin)
    table.add_row("Elevated Admin", elevated)
    table.add_row("Virtual Switches", switches)
    table.add_row("PowerShell", status.powershell_path or "[red]not found[/red]")
    _console.print(table)
    if status.hint:
        _console.print(
            Panel(f"[yellow]{status.hint}[/yellow]", title="Next Step", border_style="yellow")
        )


def _render_vbox_doctor(status: VirtualBoxPermissionStatus, *, json_output: bool) -> None:
    payload = status.model_dump()
    if should_use_json(json_output=json_output):
        emit_json(payload, indent=2)
        return

    table = Table(
        title="Iris Machine Diagnostics (VirtualBox)",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Check", style="bold")
    table.add_column("Status")

    ready_badge = (
        "[bold green]READY[/bold green]" if status.ready else "[bold red]NOT READY[/bold red]"
    )
    table.add_row("Overall", ready_badge)
    table.add_row("VBoxManage", status.vboxmanage_path or "[red]not found[/red]")
    table.add_row("Version", status.version or "[dim]-[/dim]")
    _console.print(table)
    if status.hint:
        _console.print(
            Panel(f"[yellow]{status.hint}[/yellow]", title="Next Step", border_style="yellow")
        )


def _render_machine_list(
    provider_name: str, vms: list[MachineInfo], *, json_output: bool
) -> None:
    payload = {"provider": provider_name, "machines": [vm.model_dump() for vm in vms]}
    if should_use_json(json_output=json_output):
        emit_json(payload, indent=2)
        return

    if not vms:
        _console.print(f"[yellow]No {provider_name} virtual machines found.[/yellow]")
        return

    table = Table(
        title=f"Managed Virtual Machines ({provider_name})",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Name", style="bold")
    table.add_column("State")
    table.add_column("IPv4")
    table.add_column("vCPU", justify="right")
    table.add_column("RAM", justify="right")
    table.add_column("Snapshots")

    for vm in vms:
        snaps = ", ".join(vm.snapshots) if vm.snapshots else "[dim]-[/dim]"
        table.add_row(
            vm.name,
            _state_badge(vm.state),
            vm.ip_address or "[dim]-[/dim]",
            str(vm.cpu_count) if vm.cpu_count is not None else "-",
            _format_memory(vm.memory_mb),
            snaps,
        )
    _console.print(table)


def _render_machine_info(info: MachineInfo, *, title: str, json_output: bool) -> None:
    if should_use_json(json_output=json_output):
        emit_json(info.model_dump(), indent=2)
        return

    snaps = ", ".join(info.snapshots) if info.snapshots else "none"
    cpu_str = f"{info.cpu_count} vCPU" if info.cpu_count is not None else "-"
    lines = [
        f"[bold]Name:[/bold]      {info.name}  [dim]({info.provider})[/dim]",
        f"[bold]State:[/bold]     {_state_badge(info.state)}",
        f"[bold]IPv4:[/bold]      {info.ip_address or '[dim]-[/dim]'}",
        f"[bold]Resources:[/bold] {cpu_str} · {_format_memory(info.memory_mb)}",
        f"[bold]Snapshots:[/bold] {snaps}",
    ]
    border = "green" if info.state == "running" else "cyan"
    _console.print(Panel("\n".join(lines), title=title, border_style=border))


@machine_app.command("doctor")
def machine_doctor(provider: ProviderOpt = "auto", json_output: JsonOpt = False) -> None:
    """Check Hyper-V / VirtualBox readiness, permissions, and virtual switches."""
    with cli_guard(json_output=json_output):
        drv = _provider(provider)
        if isinstance(drv, VirtualBoxMachineProvider):
            vbox_status = run_sync(drv.check_permissions())
            _render_vbox_doctor(vbox_status, json_output=json_output)
        elif isinstance(drv, HyperVMachineProvider):
            hv_status = run_sync(drv.check_permissions())
            _render_hyperv_doctor(hv_status, json_output=json_output)


@machine_app.command("list")
def machine_list(provider: ProviderOpt = "auto", json_output: JsonOpt = False) -> None:
    """List all managed virtual machines with state, IPv4, and snapshots."""
    with cli_guard(json_output=json_output):
        drv = _provider(provider)
        with live_status(f"Listing {drv.provider_name} VMs...", json_output=json_output):
            vms = run_sync(drv.list_machines())
        _render_machine_list(drv.provider_name, vms, json_output=json_output)


@machine_app.command("inspect")
def machine_inspect(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    provider: ProviderOpt = "auto",
    json_output: JsonOpt = False,
) -> None:
    """Inspect a single virtual machine's state, IPv4 address, and checkpoints."""
    with cli_guard(json_output=json_output):
        info = run_sync(_provider(provider).inspect(name))
        _render_machine_info(info, title=f"VM {info.name}", json_output=json_output)


@machine_app.command("start")
def machine_start(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    provider: ProviderOpt = "auto",
    wait_ip: Annotated[
        bool,
        typer.Option("--wait-ip/--no-wait-ip", help="Wait until VM reports an IPv4 address."),
    ] = True,
    timeout: Annotated[
        float, typer.Option("--timeout", help="Maximum seconds to wait for IPv4 address.")
    ] = 120.0,
    json_output: JsonOpt = False,
) -> None:
    """Start a virtual machine and optionally wait until its IPv4 address is ready."""
    with cli_guard(json_output=json_output):
        with live_status(f"Starting VM {name!r}...", json_output=json_output):
            info = run_sync(_provider(provider).start(name, wait_for_ip=wait_ip, timeout_s=timeout))
        _render_machine_info(info, title=f"Started VM {info.name}", json_output=json_output)


@machine_app.command("stop")
def machine_stop(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    provider: ProviderOpt = "auto",
    force: Annotated[
        bool,
        typer.Option("--force", help="Hard power off instead of graceful guest shutdown."),
    ] = False,
    json_output: JsonOpt = False,
) -> None:
    """Shut down or power off a virtual machine."""
    with cli_guard(json_output=json_output):
        with live_status(f"Stopping VM {name!r}...", json_output=json_output):
            run_sync(_provider(provider).stop(name, force=force))
        mode = " (forced)" if force else ""
        render_kv_result(
            {"name": name, "stopped": True, "force": force},
            summary_line=f"[bold green]OK[/bold green] Stopped VM [cyan]{name!r}[/cyan]{mode}",
            json_output=json_output,
        )


@machine_app.command("restart")
def machine_restart(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    provider: ProviderOpt = "auto",
    force: Annotated[bool, typer.Option("--force", help="Force restart.")] = False,
    wait_ip: Annotated[
        bool,
        typer.Option("--wait-ip/--no-wait-ip", help="Wait until VM reports an IPv4 address."),
    ] = True,
    timeout: Annotated[float, typer.Option("--timeout", help="IP wait timeout (s).")] = 120.0,
    json_output: JsonOpt = False,
) -> None:
    """Restart a virtual machine."""
    with cli_guard(json_output=json_output):
        with live_status(f"Restarting VM {name!r}...", json_output=json_output):
            info = run_sync(
                _provider(provider).restart(
                    name, force=force, wait_for_ip=wait_ip, timeout_s=timeout
                )
            )
        _render_machine_info(info, title=f"Restarted VM {info.name}", json_output=json_output)


@machine_app.command("ip")
def machine_ip(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    provider: ProviderOpt = "auto",
    timeout: Annotated[float, typer.Option("--timeout", help="IP wait timeout (s).")] = 60.0,
    json_output: JsonOpt = False,
) -> None:
    """Resolve the active IPv4 address of a running virtual machine."""
    with cli_guard(json_output=json_output):
        ip = run_sync(_provider(provider).get_ip(name, timeout_s=timeout))
        render_kv_result(
            {"name": name, "ip_address": ip},
            summary_line=f"[bold]{name}[/bold]  [cyan]{ip}[/cyan]",
            json_output=json_output,
        )


@machine_app.command("snapshot")
def machine_snapshot(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    snapshot_name: Annotated[str, typer.Argument(help="Checkpoint / snapshot name.")],
    provider: ProviderOpt = "auto",
    json_output: JsonOpt = False,
) -> None:
    """Create a named checkpoint/snapshot of a virtual machine."""
    with cli_guard(json_output=json_output):
        with live_status(
            f"Creating snapshot {snapshot_name!r} on {name!r}...", json_output=json_output
        ):
            snap = run_sync(_provider(provider).create_snapshot(name, snapshot_name))
        render_kv_result(
            snap.model_dump(),
            summary_line=(
                f"[bold green]OK[/bold green] Saved snapshot [cyan]{snap.name!r}[/cyan] "
                f"on [bold]{snap.machine_name}[/bold]"
            ),
            json_output=json_output,
        )


@machine_app.command("restore")
def machine_restore(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    snapshot_name: Annotated[str, typer.Argument(help="Checkpoint / snapshot name to restore.")],
    provider: ProviderOpt = "auto",
    json_output: JsonOpt = False,
) -> None:
    """Revert a virtual machine to a previously saved checkpoint/snapshot."""
    with cli_guard(json_output=json_output):
        with live_status(
            f"Restoring snapshot {snapshot_name!r} on {name!r}...", json_output=json_output
        ):
            info = run_sync(_provider(provider).restore_snapshot(name, snapshot_name))
        _render_machine_info(
            info,
            title=f"Restored {info.name} → {snapshot_name}",
            json_output=json_output,
        )


@machine_app.command("delete-snapshot")
def machine_delete_snapshot(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    snapshot_name: Annotated[str, typer.Argument(help="Checkpoint / snapshot name to delete.")],
    provider: ProviderOpt = "auto",
    json_output: JsonOpt = False,
) -> None:
    """Delete a checkpoint/snapshot from a virtual machine."""
    with cli_guard(json_output=json_output):
        run_sync(_provider(provider).delete_snapshot(name, snapshot_name))
        render_kv_result(
            {"name": name, "snapshot": snapshot_name, "deleted": True},
            summary_line=(
                f"[bold green]OK[/bold green] Deleted snapshot [cyan]{snapshot_name!r}[/cyan] "
                f"from [bold]{name}[/bold]"
            ),
            json_output=json_output,
        )


@machine_app.command("clone")
def machine_clone(
    name: Annotated[str, typer.Argument(help="New ephemeral VM name.")],
    provider: ProviderOpt = "auto",
    base_vhdx: Annotated[
        Path | None, typer.Option("--base-vhdx", help="[Hyper-V] Parent golden VHDX path.")
    ] = None,
    dest_dir: Annotated[
        Path | None, typer.Option("--dest-dir", help="[Hyper-V] Directory for differencing VHDX.")
    ] = None,
    source_vm: Annotated[
        str | None, typer.Option("--source-vm", help="[VirtualBox] Source VM name to clone.")
    ] = None,
    from_snapshot: Annotated[
        str | None,
        typer.Option("--from-snapshot", help="[VirtualBox] Source snapshot for linked clone."),
    ] = None,
    memory_mb: Annotated[int, typer.Option("--memory-mb", help="RAM in MB.")] = 4096,
    cpus: Annotated[int, typer.Option("--cpus", help="Virtual CPU count.")] = 4,
    switch: Annotated[
        str, typer.Option("--switch", help="[Hyper-V] Virtual switch.")
    ] = "Default Switch",
    start: Annotated[
        bool, typer.Option("--start", help="Start the cloned VM immediately.")
    ] = False,
    json_output: JsonOpt = False,
) -> None:
    """Create a fast ephemeral clone (Hyper-V differencing VHDX or VirtualBox linked clone)."""
    with cli_guard(json_output=json_output):
        drv = _provider(provider)
        with live_status(f"Cloning VM {name!r}...", json_output=json_output):
            if isinstance(drv, VirtualBoxMachineProvider):
                if not source_vm or not from_snapshot:
                    raise MachineError(
                        "VirtualBox clone requires --source-vm and --from-snapshot."
                    )
                info = run_sync(
                    drv.clone_linked(
                        name,
                        source_vm=source_vm,
                        snapshot_name=from_snapshot,
                        start_vm=start,
                    )
                )
            elif isinstance(drv, HyperVMachineProvider):
                if base_vhdx is None or dest_dir is None:
                    raise MachineError("Hyper-V clone requires --base-vhdx and --dest-dir.")
                info = run_sync(
                    drv.clone_differencing(
                        name,
                        base_vhdx=base_vhdx,
                        dest_dir=dest_dir,
                        memory_mb=memory_mb,
                        cpu_count=cpus,
                        switch_name=switch,
                        start_vm=start,
                    )
                )
            else:
                raise MachineError(f"Clone is not supported by provider {drv.provider_name!r}.")
        _render_machine_info(info, title=f"Cloned VM {info.name}", json_output=json_output)


@machine_app.command("init-windows")
def machine_init_windows(
    name: Annotated[str, typer.Argument(help="New Windows VM name.")],
    iso: Annotated[Path, typer.Option("--iso", help="Path to Windows 10/11 ISO image.")],
    dest_dir: Annotated[
        Path, typer.Option("--dest-dir", help="Directory to store VM files and VHDX.")
    ],
    password: Annotated[
        str, typer.Option("--password", help="Local Windows password for the sandbox account.")
    ],
    user: Annotated[str, typer.Option("--user", help="Local Windows username.")] = "iris",
    memory_mb: Annotated[int, typer.Option("--memory-mb", help="RAM in MB.")] = 6144,
    cpus: Annotated[int, typer.Option("--cpus", help="Virtual CPU count.")] = 4,
    disk_gb: Annotated[int, typer.Option("--disk-gb", help="Dynamic VHDX max size (GB).")] = 64,
    switch: Annotated[
        str, typer.Option("--switch", help="Hyper-V virtual switch.")
    ] = "Default Switch",
    snapshot: Annotated[
        str, typer.Option("--snapshot", help="Clean snapshot name saved after install.")
    ] = "clean-base",
    wait_ready: Annotated[
        bool,
        typer.Option(
            "--wait/--no-wait",
            help="Wait for unattended install to finish, eject ISOs, and save clean snapshot.",
        ),
    ] = True,
    timeout: Annotated[
        float, typer.Option("--timeout", help="Max install wait timeout in seconds.")
    ] = 1800.0,
    json_output: JsonOpt = False,
) -> None:
    """[Hyper-V] Create & unattended-install a Windows VM with RDP enabled and clean snapshot."""
    with cli_guard(json_output=json_output):
        hv = HyperVMachineProvider()
        msg = (
            f"Provisioning Windows VM {name!r} (unattended install, ~5-10 min)..."
            if wait_ready
            else f"Booting unattended Windows installer on {name!r}..."
        )
        with live_status(msg, json_output=json_output):
            info = run_sync(
                hv.init_windows_vm(
                    name,
                    windows_iso=iso,
                    dest_dir=dest_dir,
                    password=password,
                    username=user,
                    memory_mb=memory_mb,
                    cpu_count=cpus,
                    disk_size_gb=disk_gb,
                    switch_name=switch,
                    snapshot_name=snapshot or None,
                    wait_ready=wait_ready,
                    ready_timeout_s=timeout,
                )
            )
        _render_machine_info(info, title=f"Provisioned VM {info.name}", json_output=json_output)


@machine_app.command("delete")
def machine_delete(
    name: Annotated[str, typer.Argument(help="Virtual machine name to delete.")],
    provider: ProviderOpt = "auto",
    remove_disks: Annotated[
        bool,
        typer.Option("--remove-disks", help="Also delete attached disk files from disk."),
    ] = False,
    json_output: JsonOpt = False,
) -> None:
    """Stop and delete a virtual machine (optionally deleting its disk files)."""
    with cli_guard(json_output=json_output):
        drv: Any = _provider(provider)
        delete_fn = getattr(drv, "delete", None)
        if not callable(delete_fn):
            raise MachineError(f"Delete is not supported by provider {drv.provider_name!r}.")
        run_sync(delete_fn(name, remove_disks=remove_disks))
        suffix = " (and disks)" if remove_disks else ""
        render_kv_result(
            {"name": name, "deleted": True, "remove_disks": remove_disks},
            summary_line=f"[bold green]OK[/bold green] Deleted VM [cyan]{name!r}[/cyan]{suffix}",
            json_output=json_output,
        )
