"""CLI subcommands for agentless virtual machine lifecycle control (`iris machine ...`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from iris.cli._format import cli_guard, emit_json, live_status, render_kv_result, should_use_json
from iris.cli._options import JsonOpt
from iris.core.types import MachineInfo, MachineState
from iris.engine.sync import run_sync
from iris.machines import HyperVMachineProvider, HyperVPermissionStatus

_console = Console()

machine_app = typer.Typer(
    name="machine",
    help="Manage isolated virtual machines (start, stop, restart, snapshot, restore, clone).",
    no_args_is_help=True,
)


def _provider() -> HyperVMachineProvider:
    return HyperVMachineProvider()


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


def _render_machine_doctor(status: HyperVPermissionStatus, *, json_output: bool) -> None:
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
    hv_admin = (
        "[green]yes (no-UAC)[/green]"
        if status.is_hyperv_admin
        else "[yellow]no[/yellow]"
    )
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


def _render_machine_list(vms: list[MachineInfo], *, json_output: bool) -> None:
    payload = {"provider": "hyperv", "machines": [vm.model_dump() for vm in vms]}
    if should_use_json(json_output=json_output):
        emit_json(payload, indent=2)
        return

    if not vms:
        _console.print("[yellow]No Hyper-V virtual machines found.[/yellow]")
        return

    table = Table(
        title="Managed Virtual Machines (hyperv)",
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


def _render_machine_info(
    info: MachineInfo,
    *,
    title: str,
    json_output: bool,
) -> None:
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
def machine_doctor(json_output: JsonOpt = False) -> None:
    """Check Hyper-V readiness, permissions (no-UAC Hyper-V Admins), and virtual switches."""
    with cli_guard(json_output=json_output):
        status = run_sync(_provider().check_permissions())
        _render_machine_doctor(status, json_output=json_output)


@machine_app.command("list")
def machine_list(json_output: JsonOpt = False) -> None:
    """List all Hyper-V virtual machines with state, IPv4, and snapshots."""
    with cli_guard(json_output=json_output):
        with live_status("Listing Hyper-V VMs...", json_output=json_output):
            vms = run_sync(_provider().list_machines())
        _render_machine_list(vms, json_output=json_output)


@machine_app.command("inspect")
def machine_inspect(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    json_output: JsonOpt = False,
) -> None:
    """Inspect a single virtual machine's state, IPv4 address, and checkpoints."""
    with cli_guard(json_output=json_output):
        info = run_sync(_provider().inspect(name))
        _render_machine_info(info, title=f"VM {info.name}", json_output=json_output)


@machine_app.command("start")
def machine_start(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    wait_ip: Annotated[
        bool,
        typer.Option("--wait-ip/--no-wait-ip", help="Wait until VM reports an IPv4 address."),
    ] = True,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Maximum seconds to wait for IPv4 address."),
    ] = 120.0,
    json_output: JsonOpt = False,
) -> None:
    """Start a virtual machine and optionally wait until its IPv4 address is ready."""
    with cli_guard(json_output=json_output):
        with live_status(f"Starting VM {name!r}...", json_output=json_output):
            info = run_sync(_provider().start(name, wait_for_ip=wait_ip, timeout_s=timeout))
        _render_machine_info(info, title=f"Started VM {info.name}", json_output=json_output)


@machine_app.command("stop")
def machine_stop(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    force: Annotated[
        bool,
        typer.Option("--force", help="Hard power off instead of graceful guest shutdown."),
    ] = False,
    json_output: JsonOpt = False,
) -> None:
    """Shut down or power off a virtual machine."""
    with cli_guard(json_output=json_output):
        with live_status(f"Stopping VM {name!r}...", json_output=json_output):
            run_sync(_provider().stop(name, force=force))
        mode = " (forced)" if force else ""
        render_kv_result(
            {"name": name, "stopped": True, "force": force},
            summary_line=f"[bold green]OK[/bold green] Stopped VM [cyan]{name!r}[/cyan]{mode}",
            json_output=json_output,
        )


@machine_app.command("restart")
def machine_restart(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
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
                _provider().restart(name, force=force, wait_for_ip=wait_ip, timeout_s=timeout)
            )
        _render_machine_info(info, title=f"Restarted VM {info.name}", json_output=json_output)


@machine_app.command("ip")
def machine_ip(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    timeout: Annotated[float, typer.Option("--timeout", help="IP wait timeout (s).")] = 60.0,
    json_output: JsonOpt = False,
) -> None:
    """Resolve the active IPv4 address of a running virtual machine."""
    with cli_guard(json_output=json_output):
        ip = run_sync(_provider().get_ip(name, timeout_s=timeout))
        render_kv_result(
            {"name": name, "ip_address": ip},
            summary_line=f"[bold]{name}[/bold]  [cyan]{ip}[/cyan]",
            json_output=json_output,
        )


@machine_app.command("snapshot")
def machine_snapshot(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    snapshot_name: Annotated[str, typer.Argument(help="Checkpoint / snapshot name.")],
    json_output: JsonOpt = False,
) -> None:
    """Create a named checkpoint/snapshot of a virtual machine."""
    with cli_guard(json_output=json_output):
        with live_status(
            f"Creating snapshot {snapshot_name!r} on {name!r}...", json_output=json_output
        ):
            snap = run_sync(_provider().create_snapshot(name, snapshot_name))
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
    json_output: JsonOpt = False,
) -> None:
    """Revert a virtual machine to a previously saved checkpoint/snapshot."""
    with cli_guard(json_output=json_output):
        with live_status(
            f"Restoring snapshot {snapshot_name!r} on {name!r}...", json_output=json_output
        ):
            info = run_sync(_provider().restore_snapshot(name, snapshot_name))
        _render_machine_info(
            info,
            title=f"Restored {info.name} → {snapshot_name}",
            json_output=json_output,
        )


@machine_app.command("delete-snapshot")
def machine_delete_snapshot(
    name: Annotated[str, typer.Argument(help="Virtual machine name.")],
    snapshot_name: Annotated[str, typer.Argument(help="Checkpoint / snapshot name to delete.")],
    json_output: JsonOpt = False,
) -> None:
    """Delete a checkpoint/snapshot from a virtual machine."""
    with cli_guard(json_output=json_output):
        run_sync(_provider().delete_snapshot(name, snapshot_name))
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
    base_vhdx: Annotated[Path, typer.Option("--base-vhdx", help="Parent golden VHDX path.")],
    dest_dir: Annotated[Path, typer.Option("--dest-dir", help="Directory for differencing VHDX.")],
    memory_mb: Annotated[int, typer.Option("--memory-mb", help="RAM in MB.")] = 4096,
    cpus: Annotated[int, typer.Option("--cpus", help="Virtual CPU count.")] = 4,
    switch: Annotated[
        str, typer.Option("--switch", help="Hyper-V virtual switch.")
    ] = "Default Switch",
    start: Annotated[
        bool, typer.Option("--start", help="Start the cloned VM immediately.")
    ] = False,
    json_output: JsonOpt = False,
) -> None:
    """Create a fast ephemeral VM clone backed by a Hyper-V differencing VHDX."""
    with cli_guard(json_output=json_output):
        with live_status(f"Cloning differencing VM {name!r}...", json_output=json_output):
            info = run_sync(
                _provider().clone_differencing(
                    name,
                    base_vhdx=base_vhdx,
                    dest_dir=dest_dir,
                    memory_mb=memory_mb,
                    cpu_count=cpus,
                    switch_name=switch,
                    start_vm=start,
                )
            )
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
    """Create & unattended-install a Windows VM with RDP enabled and clean-base snapshot."""
    with cli_guard(json_output=json_output):
        msg = (
            f"Provisioning Windows VM {name!r} (unattended install, ~5-10 min)..."
            if wait_ready
            else f"Booting unattended Windows installer on {name!r}..."
        )
        with live_status(msg, json_output=json_output):
            info = run_sync(
                _provider().init_windows_vm(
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
    remove_disks: Annotated[
        bool,
        typer.Option("--remove-disks", help="Also delete attached VHDX files from disk."),
    ] = False,
    json_output: JsonOpt = False,
) -> None:
    """Stop and delete a virtual machine (optionally deleting its VHDX disks)."""
    with cli_guard(json_output=json_output):
        run_sync(_provider().delete(name, remove_disks=remove_disks))
        suffix = " (and VHDX disks)" if remove_disks else ""
        render_kv_result(
            {"name": name, "deleted": True, "remove_disks": remove_disks},
            summary_line=f"[bold green]OK[/bold green] Deleted VM [cyan]{name!r}[/cyan]{suffix}",
            json_output=json_output,
        )
