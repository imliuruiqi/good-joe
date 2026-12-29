"""Agentless Hyper-V virtual machine lifecycle provider (Windows Pro/Enterprise)."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict

from iris.core.errors import MachineError
from iris.core.types import DisplayInfo, MachineInfo, MachineSnapshot, MachineState, Screenshot
from iris.machines.unattend import build_single_file_iso, generate_autounattend_xml

_HYPERV_STATE_MAP: dict[str, MachineState] = {
    "2": "running",
    "running": "running",
    "3": "off",
    "off": "off",
    "4": "stopping",
    "stopping": "stopping",
    "6": "saved",
    "saved": "saved",
    "9": "paused",
    "paused": "paused",
    "10": "starting",
    "starting": "starting",
    "32770": "starting",
    "32773": "saving" if False else "stopping",
}


class HyperVPermissionStatus(BaseModel):
    """Diagnostic status of Hyper-V readiness and non-elevated permissions."""

    model_config = ConfigDict(frozen=True)

    powershell_path: str | None = None
    hyperv_module_installed: bool = False
    is_admin: bool = False
    is_hyperv_admin: bool = False
    switches: tuple[str, ...] = ()
    ready: bool = False
    hint: str | None = None


def escape_ps_single_quoted(value: str) -> str:
    """Safely escape a string literal for PowerShell single-quoted context."""
    return value.replace("'", "''")


def map_hyperv_state(raw_state: Any) -> MachineState:
    """Normalize a Hyper-V VM state enum or integer into Iris `MachineState`."""
    key = str(raw_state).strip().lower()
    return _HYPERV_STATE_MAP.get(key, "unknown")


def extract_ipv4(addresses: Any) -> str | None:
    """Select the first valid non-loopback, non-link-local IPv4 address from VM NIC data."""
    if isinstance(addresses, str):
        candidates = [addresses]
    elif isinstance(addresses, list):
        candidates = [str(item) for item in addresses]
    else:
        return None

    fallback: str | None = None
    for raw in candidates:
        text = raw.strip()
        try:
            addr = ipaddress.IPv4Address(text)
        except ValueError:
            continue
        if addr.is_loopback:
            continue
        if addr.is_link_local:
            fallback = fallback or str(addr)
            continue
        return str(addr)
    return fallback


def parse_vm_records(raw_json: str) -> list[MachineInfo]:
    """Parse JSON emitted by our Hyper-V PowerShell query into `MachineInfo` objects."""
    cleaned = raw_json.strip()
    if not cleaned:
        return []
    data = json.loads(cleaned)
    items = [data] if isinstance(data, dict) else list(data) if isinstance(data, list) else []
    machines: list[MachineInfo] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("Name"):
            continue
        raw_snaps = item.get("Snapshots") or []
        snaps: tuple[str, ...]
        if isinstance(raw_snaps, str):
            snaps = (raw_snaps,)
        elif isinstance(raw_snaps, list):
            snaps = tuple(str(s) for s in raw_snaps if s)
        else:
            snaps = ()
        mem_bytes = item.get("MemoryAssigned") or item.get("MemoryStartup")
        mem_mb = (
            max(1, int(mem_bytes) // (1024 * 1024))
            if isinstance(mem_bytes, int) and mem_bytes > 0
            else None
        )
        cpu = int(item["ProcessorCount"]) if isinstance(item.get("ProcessorCount"), int) else None
        machines.append(
            MachineInfo(
                name=str(item["Name"]),
                provider="hyperv",
                state=map_hyperv_state(item.get("State", "unknown")),
                ip_address=extract_ipv4(item.get("IPAddresses")),
                cpu_count=cpu,
                memory_mb=mem_mb,
                snapshots=snaps,
            )
        )
    return machines


def decode_rgb565_thumbnail(raw_bytes: bytes, width: int, height: int) -> Image.Image:
    """Decode a Hyper-V WMI RGB565 raw buffer into an RGB PIL Image."""
    expected = width * height * 2
    if len(raw_bytes) < expected:
        raise MachineError(
            f"Truncated Hyper-V WMI thumbnail buffer: got {len(raw_bytes)} bytes, need {expected}."
        )
    arr = np.frombuffer(raw_bytes[:expected], dtype=np.uint16).reshape((height, width))
    red = ((arr >> 11) & 0x1F) * 255 // 31
    green = ((arr >> 5) & 0x3F) * 255 // 63
    blue = (arr & 0x1F) * 255 // 31
    rgb = np.stack([red, green, blue], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _resolve_powershell() -> str:
    found = shutil.which("pwsh") or shutil.which("powershell")
    if not found:
        raise MachineError(
            "PowerShell (`pwsh` or `powershell`) not found on PATH; Hyper-V requires Windows."
        )
    return found


class HyperVMachineProvider:
    """Agentless Windows Hyper-V VM lifecycle manager (no UAC needed for Hyper-V Admins)."""

    def __init__(self, *, powershell_path: str | None = None) -> None:
        self._powershell_path = powershell_path

    @property
    def provider_name(self) -> str:
        return "hyperv"

    def _run_ps_sync(self, script: str, *, timeout_s: float = 120.0) -> str:
        exe = self._powershell_path or _resolve_powershell()
        proc = subprocess.run(
            [exe, "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
            if "权限" in err or "permission" in err.lower() or "access" in err.lower():
                raise MachineError(
                    f"Hyper-V permission error: {err}. "
                    "Run once in an elevated PowerShell and sign out/in: "
                    'Add-LocalGroupMember -Group "Hyper-V Administrators" -Member $env:USERNAME'
                )
            raise MachineError(f"Hyper-V PowerShell command failed: {err}")
        return proc.stdout.strip()

    async def _run_ps(self, script: str, *, timeout_s: float = 120.0) -> str:
        return await asyncio.to_thread(self._run_ps_sync, script, timeout_s=timeout_s)

    async def check_permissions(self) -> HyperVPermissionStatus:
        """Check whether Hyper-V is installed and usable without UAC elevation."""
        exe = self._powershell_path or shutil.which("pwsh") or shutil.which("powershell")
        if not exe:
            return HyperVPermissionStatus(
                hint="PowerShell is unavailable; HyperVMachineProvider only runs on Windows."
            )
        script = (
            "$id = [Security.Principal.WindowsIdentity]::GetCurrent();"
            "$p = [Security.Principal.WindowsPrincipal]$id;"
            "$mod = [bool](Get-Module -ListAvailable Hyper-V);"
            "$isAdmin = $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator);"
            "$isHvAdmin = $p.IsInRole('BUILTIN\\Hyper-V Administrators');"
            "$switches = @();"
            "if ($mod -and ($isAdmin -or $isHvAdmin)) {"
            "  try { $switches = @(Get-VMSwitch | ForEach-Object { $_.Name }) } catch {}"
            "}"
            "[PSCustomObject]@{"
            "  mod=$mod; admin=$isAdmin; hv_admin=$isHvAdmin; switches=$switches"
            "} | ConvertTo-Json -Compress"
        )
        try:
            raw = await self._run_ps(script, timeout_s=30.0)
            parsed = json.loads(raw) if raw else {}
        except Exception as exc:
            return HyperVPermissionStatus(powershell_path=exe, hint=str(exc))

        mod = bool(parsed.get("mod", False))
        is_admin = bool(parsed.get("admin", False))
        is_hv_admin = bool(parsed.get("hv_admin", False))
        raw_switches = parsed.get("switches") or []
        switches = (
            (raw_switches,)
            if isinstance(raw_switches, str)
            else tuple(str(s) for s in raw_switches)
        )
        ready = mod and (is_admin or is_hv_admin)
        hint: str | None = None
        if not mod:
            hint = (
                "Hyper-V feature is not enabled (requires Windows Pro/Enterprise). "
                "Enable with elevated PowerShell: "
                "Enable-WindowsOptionalFeature -Online -FeatureName Microsoft-Hyper-V -All"
            )
        elif not (is_admin or is_hv_admin):
            hint = (
                "Add current user to Hyper-V Administrators (once, then sign out/in): "
                'Add-LocalGroupMember -Group "Hyper-V Administrators" -Member $env:USERNAME'
            )
        return HyperVPermissionStatus(
            powershell_path=exe,
            hyperv_module_installed=mod,
            is_admin=is_admin,
            is_hyperv_admin=is_hv_admin,
            switches=switches,
            ready=ready,
            hint=hint,
        )

    async def list_machines(self) -> list[MachineInfo]:
        """List all Hyper-V VMs with state, resources, IP addresses, and snapshot names."""
        script = (
            "$neighbors = $null;"
            "$vms = @(Get-VM | ForEach-Object {"
            "  $nic = Get-VMNetworkAdapter -VM $_ -ErrorAction SilentlyContinue;"
            "  $ips = @($nic.IPAddresses | Where-Object { $_ });"
            "  if ($ips.Count -eq 0 -and $_.State -eq 'Running' -and $nic) {"
            "    if ($null -eq $neighbors) {"
            "      $neighbors = @(Get-NetNeighbor -AddressFamily IPv4 -ErrorAction SilentlyContinue"
            "        | Where-Object { $_.State -ne 'Unreachable' });"
            "    }"
            "    $macs = @($nic.MacAddress | Where-Object { $_ }"
            "      | ForEach-Object { ($_ -replace '[:-]', '').ToUpper() });"
            "    if ($macs.Count -gt 0) {"
            "      $ips = @($neighbors | Where-Object {"
            "        $macs -contains (($_.LinkLayerAddress -replace '[:-]', '').ToUpper())"
            "      } | ForEach-Object { $_.IPAddress });"
            "    }"
            "  }"
            "  $snaps = @(Get-VMSnapshot -VM $_ -ErrorAction SilentlyContinue"
            "    | ForEach-Object { $_.Name });"
            "  [PSCustomObject]@{"
            "    Name=$_.Name; State=$_.State.ToString(); ProcessorCount=$_.ProcessorCount;"
            "    MemoryAssigned=$_.MemoryAssigned; MemoryStartup=$_.MemoryStartup;"
            "    IPAddresses=$ips; Snapshots=$snaps"
            "  }"
            "});"
            "ConvertTo-Json -InputObject $vms -Depth 4 -Compress"
        )
        raw = await self._run_ps(script)
        return parse_vm_records(raw)

    async def inspect(self, name: str) -> MachineInfo:
        """Return live metadata for Hyper-V VM `name`."""
        q = escape_ps_single_quoted(name)
        script = (
            f"$vm = Get-VM -Name '{q}' -ErrorAction Stop;"
            "$nic = Get-VMNetworkAdapter -VM $vm -ErrorAction SilentlyContinue;"
            "$ips = @($nic.IPAddresses | Where-Object { $_ });"
            "if ($ips.Count -eq 0 -and $vm.State -eq 'Running' -and $nic) {"
            "  $macs = @($nic.MacAddress | Where-Object { $_ }"
            "    | ForEach-Object { ($_ -replace '[:-]', '').ToUpper() });"
            "  if ($macs.Count -gt 0) {"
            "    $ips = @(Get-NetNeighbor -AddressFamily IPv4 -ErrorAction SilentlyContinue"
            "      | Where-Object {"
            "        $_.State -ne 'Unreachable' -and "
            "        $macs -contains (($_.LinkLayerAddress -replace '[:-]', '').ToUpper())"
            "      } | ForEach-Object { $_.IPAddress });"
            "  }"
            "}"
            "$snaps = @(Get-VMSnapshot -VM $vm -ErrorAction SilentlyContinue"
            "  | ForEach-Object { $_.Name });"
            "[PSCustomObject]@{"
            "  Name=$vm.Name; State=$vm.State.ToString(); ProcessorCount=$vm.ProcessorCount;"
            "  MemoryAssigned=$vm.MemoryAssigned; MemoryStartup=$vm.MemoryStartup;"
            "  IPAddresses=$ips; Snapshots=$snaps"
            "} | ConvertTo-Json -Depth 4 -Compress"
        )
        raw = await self._run_ps(script)
        records = parse_vm_records(raw)
        if not records:
            raise MachineError(f"Hyper-V VM {name!r} not found.")
        return records[0]

    async def get_ip(self, name: str, *, timeout_s: float = 60.0) -> str:
        """Poll Hyper-V NIC integration service until VM `name` reports an IPv4 address."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            info = await self.inspect(name)
            if info.ip_address:
                return info.ip_address
            if time.monotonic() >= deadline:
                raise MachineError(
                    f"Timed out after {timeout_s:.1f}s waiting for IPv4 address on VM {name!r} "
                    f"(state={info.state})."
                )
            await asyncio.sleep(1.0)

    async def start(
        self,
        name: str,
        *,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> MachineInfo:
        """Start VM `name` (idempotent if already running) and optionally wait for IPv4."""
        q = escape_ps_single_quoted(name)
        await self._run_ps(
            f"$vm = Get-VM -Name '{q}' -ErrorAction Stop; "
            f"if ($vm.State -ne 'Running') {{ Start-VM -Name '{q}' -ErrorAction Stop }}"
        )
        if wait_for_ip:
            await self.get_ip(name, timeout_s=timeout_s)
        return await self.inspect(name)

    async def stop(self, name: str, *, force: bool = False) -> None:
        """Shut down VM `name` gracefully, or hard power-off when `force=True`."""
        q = escape_ps_single_quoted(name)
        flag = "-TurnOff -Force" if force else "-Force"
        await self._run_ps(
            f"$vm = Get-VM -Name '{q}' -ErrorAction Stop; "
            f"if ($vm.State -ne 'Off') {{ Stop-VM -Name '{q}' {flag} -ErrorAction Stop }}"
        )

    async def restart(
        self,
        name: str,
        *,
        force: bool = False,
        wait_for_ip: bool = True,
        timeout_s: float = 120.0,
    ) -> MachineInfo:
        """Restart VM `name` and optionally wait for an IPv4 address after reboot."""
        q = escape_ps_single_quoted(name)
        flag = "-Force" if force else ""
        await self._run_ps(f"Restart-VM -Name '{q}' {flag} -ErrorAction Stop")
        if wait_for_ip:
            await asyncio.sleep(2.0)
            await self.get_ip(name, timeout_s=timeout_s)
        return await self.inspect(name)

    async def create_snapshot(self, name: str, snapshot_name: str) -> MachineSnapshot:
        """Capture a named Hyper-V checkpoint on VM `name`."""
        q_vm = escape_ps_single_quoted(name)
        q_snap = escape_ps_single_quoted(snapshot_name)
        raw = await self._run_ps(
            f"Checkpoint-VM -Name '{q_vm}' -SnapshotName '{q_snap}' -ErrorAction Stop; "
            f"$s = Get-VMSnapshot -VMName '{q_vm}' -Name '{q_snap}' | Select-Object -Last 1; "
            f"[PSCustomObject]@{{ Name=$s.Name; Created=$s.CreationTime.ToString('o') }} "
            "| ConvertTo-Json -Compress"
        )
        parsed = json.loads(raw) if raw else {}
        return MachineSnapshot(
            name=str(parsed.get("Name", snapshot_name)),
            machine_name=name,
            created_at=str(parsed["Created"]) if parsed.get("Created") else None,
        )

    async def restore_snapshot(self, name: str, snapshot_name: str) -> MachineInfo:
        """Restore VM `name` to checkpoint `snapshot_name`."""
        q_vm = escape_ps_single_quoted(name)
        q_snap = escape_ps_single_quoted(snapshot_name)
        await self._run_ps(
            f"Restore-VMSnapshot -VMName '{q_vm}' -Name '{q_snap}' "
            "-Confirm:$false -ErrorAction Stop"
        )
        return await self.inspect(name)

    async def delete_snapshot(self, name: str, snapshot_name: str) -> None:
        """Delete checkpoint `snapshot_name` from VM `name`."""
        q_vm = escape_ps_single_quoted(name)
        q_snap = escape_ps_single_quoted(snapshot_name)
        await self._run_ps(
            f"Remove-VMSnapshot -VMName '{q_vm}' -Name '{q_snap}' -Confirm:$false -ErrorAction Stop"
        )

    async def clone_differencing(
        self,
        name: str,
        *,
        base_vhdx: Path | str,
        dest_dir: Path | str,
        memory_mb: int = 4096,
        cpu_count: int = 4,
        switch_name: str = "Default Switch",
        start_vm: bool = False,
    ) -> MachineInfo:
        """Create a fast ephemeral Gen2 VM backed by a Hyper-V differencing VHDX disk."""
        parent, target_dir = await asyncio.to_thread(
            lambda: (Path(base_vhdx).resolve(), Path(dest_dir).resolve())
        )
        if not await asyncio.to_thread(parent.exists):
            raise MachineError(f"Base VHDX not found: {parent}")
        diff_vhdx = target_dir / name / f"{name}.vhdx"
        q_name = escape_ps_single_quoted(name)
        q_parent = escape_ps_single_quoted(str(parent))
        q_diff = escape_ps_single_quoted(str(diff_vhdx))
        q_diff_dir = escape_ps_single_quoted(str(diff_vhdx.parent))
        q_dest = escape_ps_single_quoted(str(target_dir))
        q_switch = escape_ps_single_quoted(switch_name)
        script = (
            f"New-Item -ItemType Directory -Force -Path '{q_diff_dir}' | Out-Null; "
            f"New-VHD -ParentPath '{q_parent}' -Path '{q_diff}' "
            "-Differencing -ErrorAction Stop | Out-Null; "
            f"New-VM -Name '{q_name}' -Path '{q_dest}' -MemoryStartupBytes {memory_mb}MB "
            f"-VHDPath '{q_diff}' -Generation 2 -SwitchName '{q_switch}' "
            "-ErrorAction Stop | Out-Null; "
            f"Set-VM -Name '{q_name}' -ProcessorCount {cpu_count} "
            "-AutomaticCheckpointsEnabled $false; "
            f"Set-VMFirmware -VMName '{q_name}' -EnableSecureBoot Off"
        )
        await self._run_ps(script)
        if start_vm:
            return await self.start(name, wait_for_ip=True)
        return await self.inspect(name)

    async def delete(self, name: str, *, remove_disks: bool = False) -> None:
        """Stop and remove VM `name` (optionally deleting its attached VHDX files)."""
        q_name = escape_ps_single_quoted(name)
        disk_cleanup = (
            "$disks = @(Get-VMHardDiskDrive -VMName $vm.Name | ForEach-Object { $_.Path });"
            if remove_disks
            else "$disks = @();"
        )
        rm_disks = (
            "foreach ($d in $disks) { if (Test-Path $d) { Remove-Item -Force -LiteralPath $d } };"
            if remove_disks
            else ""
        )
        script = (
            f"$vm = Get-VM -Name '{q_name}' -ErrorAction Stop;"
            f"{disk_cleanup}"
            f"if ($vm.State -ne 'Off') "
            f"{{ Stop-VM -Name '{q_name}' -TurnOff -Force -ErrorAction Stop }};"
            f"Get-VMSnapshot -VMName '{q_name}' -ErrorAction SilentlyContinue "
            "| Remove-VMSnapshot -Confirm:$false;"
            f"Remove-VM -Name '{q_name}' -Force -ErrorAction Stop;"
            f"{rm_disks}"
        )
        await self._run_ps(script)

    async def run_guest_command(
        self,
        name: str,
        script_block: str,
        *,
        username: str,
        password: str,
        timeout_s: float = 60.0,
    ) -> str:
        """Run a PowerShell command inside VM `name` over VMBus (PowerShell Direct, no worker)."""
        q_name = escape_ps_single_quoted(name)
        q_user = escape_ps_single_quoted(username)
        q_pass = escape_ps_single_quoted(password)
        encoded = base64.b64encode(script_block.encode("utf-16-le")).decode("ascii")
        ps = (
            f"$sec = ConvertTo-SecureString '{q_pass}' -AsPlainText -Force;"
            f"$cred = New-Object System.Management.Automation.PSCredential('{q_user}', $sec);"
            f"$cmd = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('{encoded}'));"
            f"Invoke-Command -VMName '{q_name}' -Credential $cred "
            "-ScriptBlock ([scriptblock]::Create($cmd)) | Out-String"
        )
        return await self._run_ps(ps, timeout_s=timeout_s)

    async def capture_wmi_thumbnail(
        self,
        name: str,
        *,
        width: int = 1024,
        height: int = 768,
    ) -> Screenshot:
        """Capture VM `name` screen via Hyper-V WMI (works during UEFI/boot/login without RDP)."""
        q_name = escape_ps_single_quoted(name)
        ps = (
            "$ns = 'root\\virtualization\\v2';"
            "$vm = Get-CimInstance -Namespace $ns -ClassName Msvm_ComputerSystem "
            f"-Filter \"ElementName='{q_name}'\";"
            "if (-not $vm) { throw 'VM not found in WMI' };"
            "$vssd = Get-CimAssociatedInstance -InputObject $vm "
            "-ResultClassName Msvm_VirtualSystemSettingData | Select-Object -First 1;"
            "$vsms = Get-CimInstance -Namespace $ns "
            "-ClassName Msvm_VirtualSystemManagementService;"
            "$res = Invoke-CimMethod -InputObject $vsms "
            "-MethodName GetVirtualSystemThumbnailImage -Arguments @{"
            f"  TargetSystem = $vssd; WidthPixels = [uint16]{width}; "
            f"  HeightPixels = [uint16]{height}"
            "};"
            "if ($res.ReturnValue -ne 0 -or -not $res.ImageData) "
            '{ throw "WMI thumbnail failed: $($res.ReturnValue)" };'
            "[Convert]::ToBase64String([byte[]]$res.ImageData)"
        )
        raw_b64 = await self._run_ps(ps, timeout_s=30.0)
        image = decode_rgb565_thumbnail(base64.b64decode(raw_b64), width=width, height=height)
        return Screenshot(
            image=image,
            display=DisplayInfo(
                name=f"hyperv-wmi:{name}",
                width=width,
                height=height,
                scale_factor=1.0,
                is_primary=True,
            ),
        )

    async def _wait_for_guest_ready(
        self,
        name: str,
        *,
        username: str,
        password: str,
        timeout_s: float,
    ) -> None:
        deadline = time.monotonic() + max(10.0, timeout_s)
        while time.monotonic() < deadline:
            try:
                out = await self.run_guest_command(
                    name,
                    "if (Test-Path 'C:\\iris_ready.txt') { 'READY' } else { 'PENDING' }",
                    username=username,
                    password=password,
                    timeout_s=15.0,
                )
                if "READY" in out:
                    return
            except MachineError:
                pass
            await asyncio.sleep(10.0)
        raise MachineError(
            f"Timed out after {timeout_s:.0f}s waiting for unattended Windows setup on {name!r}."
        )

    async def init_windows_vm(
        self,
        name: str,
        *,
        windows_iso: Path | str,
        dest_dir: Path | str,
        password: str,
        username: str = "iris",
        memory_mb: int = 6144,
        cpu_count: int = 4,
        disk_size_gb: int = 64,
        switch_name: str = "Default Switch",
        snapshot_name: str | None = "clean-base",
        locale: str = "en-US",
        timezone: str = "China Standard Time",
        image_index: int = 1,
        wait_ready: bool = True,
        ready_timeout_s: float = 1800.0,
    ) -> MachineInfo:
        """Provision a fresh Gen2 Windows VM unattended from ISO, enable RDP, and snapshot."""
        iso_path, target_dir = await asyncio.to_thread(
            lambda: (Path(windows_iso).resolve(), Path(dest_dir).resolve())
        )
        if not await asyncio.to_thread(iso_path.exists):
            raise MachineError(f"Windows ISO not found: {iso_path}")

        vm_dir = target_dir / name
        vhdx_path = vm_dir / f"{name}.vhdx"
        unattend_iso = vm_dir / "unattend.iso"
        xml = generate_autounattend_xml(
            username=username,
            password=password,
            computer_name=name[:15].upper().replace("_", "-"),
            locale=locale,
            timezone=timezone,
            image_index=image_index,
        )
        await asyncio.to_thread(
            build_single_file_iso,
            "Autounattend.xml",
            xml.encode("utf-8"),
            unattend_iso,
        )

        q_name = escape_ps_single_quoted(name)
        q_dest = escape_ps_single_quoted(str(target_dir))
        q_vhdx = escape_ps_single_quoted(str(vhdx_path))
        q_iso = escape_ps_single_quoted(str(iso_path))
        q_unattend = escape_ps_single_quoted(str(unattend_iso))
        q_switch = escape_ps_single_quoted(switch_name)

        setup_script = (
            f"New-VHD -Path '{q_vhdx}' -SizeBytes {disk_size_gb}GB -Dynamic "
            "-ErrorAction Stop | Out-Null; "
            f"New-VM -Name '{q_name}' -Path '{q_dest}' -MemoryStartupBytes {memory_mb}MB "
            f"-VHDPath '{q_vhdx}' -Generation 2 -SwitchName '{q_switch}' "
            "-ErrorAction Stop | Out-Null; "
            f"Set-VM -Name '{q_name}' -ProcessorCount {cpu_count} "
            "-AutomaticCheckpointsEnabled $false; "
            f"Set-VMFirmware -VMName '{q_name}' -EnableSecureBoot Off; "
            f"$dvd1 = Add-VMDvdDrive -VMName '{q_name}' -Path '{q_iso}' -Passthru; "
            f"Add-VMDvdDrive -VMName '{q_name}' -Path '{q_unattend}' | Out-Null; "
            f"Set-VMFirmware -VMName '{q_name}' -FirstBootDevice $dvd1; "
            f"Start-VM -Name '{q_name}' -ErrorAction Stop; "
            "$ns = 'root\\virtualization\\v2'; "
            "$vmCim = Get-CimInstance -Namespace $ns -ClassName Msvm_ComputerSystem "
            f"-Filter \"ElementName='{q_name}'\"; "
            "$kbd = Get-CimAssociatedInstance -InputObject $vmCim "
            "-ResultClassName Msvm_Keyboard | Select-Object -First 1; "
            "if ($kbd) { for ($i=0; $i -lt 12; $i++) { Start-Sleep -Milliseconds 500; "
            "Invoke-CimMethod -InputObject $kbd -MethodName TypeKey "
            "-Arguments @{ keyCode = [uint32]0x20 } | Out-Null } }"
        )
        await self._run_ps(setup_script, timeout_s=120.0)

        if wait_ready:
            await self._wait_for_guest_ready(
                name, username=username, password=password, timeout_s=ready_timeout_s
            )
            await self._run_ps(f"Get-VMDvdDrive -VMName '{q_name}' | Set-VMDvdDrive -Path $null")
            if snapshot_name:
                await self.create_snapshot(name, snapshot_name)
        return await self.inspect(name)
