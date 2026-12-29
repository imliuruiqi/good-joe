"""Zero-dependency Windows `Autounattend.xml` and ISO9660/Joliet image generator."""

from __future__ import annotations

import struct
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

_SECTOR_SIZE = 2048


def _both16(value: int) -> bytes:
    return struct.pack("<HH", value, 0)[:2] + struct.pack(">H", value)


def _both32(value: int) -> bytes:
    return struct.pack("<I", value) + struct.pack(">I", value)


def _pad_sector(data: bytes) -> bytes:
    rem = len(data) % _SECTOR_SIZE
    return data if rem == 0 else data + b"\x00" * (_SECTOR_SIZE - rem)


def _pvd_datetime(dt: datetime) -> bytes:
    return dt.strftime("%Y%m%d%H%M%S00").encode("ascii") + b"\x00"


def _dir_datetime(dt: datetime) -> bytes:
    return bytes([dt.year - 1900, dt.month, dt.day, dt.hour, dt.minute, dt.second, 0])


def _make_dir_record(
    identifier: bytes,
    extent_lba: int,
    data_len: int,
    *,
    is_dir: bool,
    dt: datetime,
) -> bytes:
    flags = 0x02 if is_dir else 0x00
    body = bytearray()
    body.append(0)  # placeholder for length
    body.append(0)  # extended attribute record length
    body.extend(_both32(extent_lba))
    body.extend(_both32(data_len))
    body.extend(_dir_datetime(dt))
    body.append(flags)
    body.append(0)  # file unit size
    body.append(0)  # interleave gap size
    body.extend(_both16(1))  # volume sequence number
    body.append(len(identifier))
    body.extend(identifier)
    if len(body) % 2 == 1:
        body.append(0)
    body[0] = len(body)
    return bytes(body)


def _build_path_table(root_lba: int, *, big_endian: bool) -> bytes:
    endian = ">" if big_endian else "<"
    # Root entry: name_len=1, ext_attr=0, extent_lba, parent=1, name=0x00, pad=0x00
    return struct.pack(f"{endian}BBIHBB", 1, 0, root_lba, 1, 0, 0)


def _build_volume_descriptor(
    *,
    desc_type: int,
    volume_id: bytes,
    volume_space_sectors: int,
    path_table_size: int,
    l_path_lba: int,
    m_path_lba: int,
    root_record: bytes,
    dt: datetime,
    escape_seq: bytes = b"",
) -> bytes:
    vd = bytearray(_SECTOR_SIZE)
    vd[0] = desc_type
    vd[1:6] = b"CD001"
    vd[6] = 1
    vd[8:40] = b" " * 32  # system identifier
    vd[40:72] = volume_id[:32].ljust(32, b"\x00" if escape_seq else b" ")
    vd[80:88] = _both32(volume_space_sectors)
    if escape_seq:
        vd[88 : 88 + len(escape_seq)] = escape_seq
    vd[120:124] = _both16(1)  # volume set size
    vd[124:128] = _both16(1)  # volume sequence number
    vd[128:132] = _both16(_SECTOR_SIZE)
    vd[132:140] = _both32(path_table_size)
    vd[140:144] = struct.pack("<I", l_path_lba)
    vd[148:152] = struct.pack(">I", m_path_lba)
    vd[156 : 156 + len(root_record)] = root_record
    stamp = _pvd_datetime(dt)
    vd[813:830] = stamp
    vd[830:847] = stamp
    vd[847:864] = b"0" * 16 + b"\x00"
    vd[864:881] = b"0" * 16 + b"\x00"
    vd[881] = 1  # file structure version
    return bytes(vd)


def build_single_file_iso(
    filename: str,
    content: bytes,
    out_path: Path,
    *,
    volume_id: str = "UNATTEND",
) -> Path:
    """Write a spec-compliant ISO9660 Level 2 + Joliet Level 3 image with one root file."""
    now = datetime.now(UTC)
    data_sectors = max(1, (len(content) + _SECTOR_SIZE - 1) // _SECTOR_SIZE)
    file_lba = 25
    total_sectors = file_lba + data_sectors

    iso_name = f"{filename.upper()};1".encode("ascii")
    joliet_name = filename.encode("utf-16-be")

    iso_root_dir = _pad_sector(
        _make_dir_record(b"\x00", 21, _SECTOR_SIZE, is_dir=True, dt=now)
        + _make_dir_record(b"\x01", 21, _SECTOR_SIZE, is_dir=True, dt=now)
        + _make_dir_record(iso_name, file_lba, len(content), is_dir=False, dt=now)
    )
    joliet_root_dir = _pad_sector(
        _make_dir_record(b"\x00", 24, _SECTOR_SIZE, is_dir=True, dt=now)
        + _make_dir_record(b"\x01", 24, _SECTOR_SIZE, is_dir=True, dt=now)
        + _make_dir_record(joliet_name, file_lba, len(content), is_dir=False, dt=now)
    )

    iso_l_pt = _build_path_table(21, big_endian=False)
    iso_m_pt = _build_path_table(21, big_endian=True)
    joliet_l_pt = _build_path_table(24, big_endian=False)
    joliet_m_pt = _build_path_table(24, big_endian=True)

    pvd_root_rec = _make_dir_record(b"\x00", 21, _SECTOR_SIZE, is_dir=True, dt=now)
    svd_root_rec = _make_dir_record(b"\x00", 24, _SECTOR_SIZE, is_dir=True, dt=now)

    pvd = _build_volume_descriptor(
        desc_type=1,
        volume_id=volume_id.upper().encode("ascii")[:32],
        volume_space_sectors=total_sectors,
        path_table_size=len(iso_l_pt),
        l_path_lba=19,
        m_path_lba=20,
        root_record=pvd_root_rec,
        dt=now,
    )
    svd = _build_volume_descriptor(
        desc_type=2,
        volume_id=volume_id.encode("utf-16-be")[:32],
        volume_space_sectors=total_sectors,
        path_table_size=len(joliet_l_pt),
        l_path_lba=22,
        m_path_lba=23,
        root_record=svd_root_rec,
        dt=now,
        escape_seq=b"%/E",
    )
    vdst = bytearray(_SECTOR_SIZE)
    vdst[0] = 255
    vdst[1:6] = b"CD001"
    vdst[6] = 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        handle.write(b"\x00" * (16 * _SECTOR_SIZE))
        handle.write(pvd)
        handle.write(svd)
        handle.write(vdst)
        handle.write(_pad_sector(iso_l_pt))
        handle.write(_pad_sector(iso_m_pt))
        handle.write(iso_root_dir)
        handle.write(_pad_sector(joliet_l_pt))
        handle.write(_pad_sector(joliet_m_pt))
        handle.write(joliet_root_dir)
        handle.write(_pad_sector(content))
    return out_path


def generate_autounattend_xml(
    *,
    username: str = "iris",
    password: str,
    computer_name: str = "IRIS-SANDBOX",
    locale: str = "en-US",
    timezone: str = "China Standard Time",
    image_index: int = 1,
    bypass_hw_checks: bool = True,
) -> str:
    """Render an unattended Windows 10/11 UEFI answer file with RDP and AutoLogon enabled."""
    u = xml_escape(username)
    pw = xml_escape(password)
    cn = xml_escape(computer_name)
    loc = xml_escape(locale)
    tz = xml_escape(timezone)

    bypass_block = ""
    if bypass_hw_checks:
        reg_base = "reg add HKLM\\SYSTEM\\Setup\\LabConfig /v"
        bypass_block = f"""
      <RunSynchronous>
        <RunSynchronousCommand wcm:action="add">
          <Order>1</Order>
          <Path>{reg_base} BypassTPMCheck /t REG_DWORD /d 1 /f</Path>
        </RunSynchronousCommand>
        <RunSynchronousCommand wcm:action="add">
          <Order>2</Order>
          <Path>{reg_base} BypassSecureBootCheck /t REG_DWORD /d 1 /f</Path>
        </RunSynchronousCommand>
        <RunSynchronousCommand wcm:action="add">
          <Order>3</Order>
          <Path>{reg_base} BypassRAMCheck /t REG_DWORD /d 1 /f</Path>
        </RunSynchronousCommand>
      </RunSynchronous>"""

    cmd_rdp = (
        'cmd /c reg add "HKLM\\SYSTEM\\CurrentControlSet\\Control\\Terminal Server" '
        "/v fDenyTSConnections /t REG_DWORD /d 0 /f"
    )
    cmd_fw = (
        'cmd /c netsh advfirewall firewall set rule group="remote desktop" new enable=Yes'
    )
    cmd_power = (
        "cmd /c powercfg -change -monitor-timeout-ac 0 &amp;&amp; "
        "powercfg -change -standby-timeout-ac 0"
    )
    cmd_ready = (
        'powershell -NoProfile -Command "Get-NetConnectionProfile | '
        "Set-NetConnectionProfile -NetworkCategory Private; "
        'Set-Content -Path C:\\iris_ready.txt -Value (Get-Date -Format o)"'
    )

    return f"""<?xml version="1.0" encoding="utf-8"?>
<unattend xmlns="urn:schemas-microsoft-com:unattend"
          xmlns:wcm="http://schemas.microsoft.com/WMIConfig/2002/State">
  <settings pass="windowsPE">
    <component name="Microsoft-Windows-International-Core-WinPE"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">
      <SetupUILanguage><UILanguage>{loc}</UILanguage></SetupUILanguage>
      <InputLocale>{loc}</InputLocale>
      <SystemLocale>{loc}</SystemLocale>
      <UILanguage>{loc}</UILanguage>
      <UserLocale>{loc}</UserLocale>
    </component>
    <component name="Microsoft-Windows-Setup"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">{bypass_block}
      <DiskConfiguration>
        <Disk wcm:action="add">
          <DiskID>0</DiskID>
          <WillWipeDisk>true</WillWipeDisk>
          <CreatePartitions>
            <CreatePartition wcm:action="add">
              <Order>1</Order><Type>EFI</Type><Size>100</Size>
            </CreatePartition>
            <CreatePartition wcm:action="add">
              <Order>2</Order><Type>MSR</Type><Size>16</Size>
            </CreatePartition>
            <CreatePartition wcm:action="add">
              <Order>3</Order><Type>Primary</Type><Extend>true</Extend>
            </CreatePartition>
          </CreatePartitions>
          <ModifyPartitions>
            <ModifyPartition wcm:action="add">
              <Order>1</Order><PartitionID>1</PartitionID>
              <Format>FAT32</Format><Label>System</Label>
            </ModifyPartition>
            <ModifyPartition wcm:action="add">
              <Order>2</Order><PartitionID>3</PartitionID>
              <Format>NTFS</Format><Label>Windows</Label><Letter>C</Letter>
            </ModifyPartition>
          </ModifyPartitions>
        </Disk>
      </DiskConfiguration>
      <ImageInstall>
        <OSImage>
          <InstallFrom>
            <MetaData wcm:action="add">
              <Key>/IMAGE/INDEX</Key><Value>{image_index}</Value>
            </MetaData>
          </InstallFrom>
          <InstallTo><DiskID>0</DiskID><PartitionID>3</PartitionID></InstallTo>
          <WillShowUI>OnError</WillShowUI>
        </OSImage>
      </ImageInstall>
      <UserData>
        <AcceptEula>true</AcceptEula>
        <FullName>Iris Sandbox</FullName>
        <Organization>Iris</Organization>
      </UserData>
    </component>
  </settings>
  <settings pass="specialize">
    <component name="Microsoft-Windows-Shell-Setup"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">
      <ComputerName>{cn}</ComputerName>
      <TimeZone>{tz}</TimeZone>
    </component>
    <component name="Microsoft-Windows-TerminalServices-LocalSessionManager"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">
      <fDenyTSConnections>false</fDenyTSConnections>
    </component>
    <component name="Networking-MPSSVC-Svc"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">
      <FirewallGroups>
        <FirewallGroup wcm:action="add" wcm:keyValue="RemoteDesktop">
          <Active>true</Active><Group>Remote Desktop</Group><Profile>all</Profile>
        </FirewallGroup>
      </FirewallGroups>
    </component>
  </settings>
  <settings pass="oobeSystem">
    <component name="Microsoft-Windows-International-Core"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">
      <InputLocale>{loc}</InputLocale>
      <SystemLocale>{loc}</SystemLocale>
      <UILanguage>{loc}</UILanguage>
      <UserLocale>{loc}</UserLocale>
    </component>
    <component name="Microsoft-Windows-Shell-Setup"
               processorArchitecture="amd64"
               publicKeyToken="31bf3856ad364e35"
               language="neutral"
               versionScope="nonSxS">
      <OOBE>
        <HideEULAPage>true</HideEULAPage>
        <HideLocalAccountScreen>true</HideLocalAccountScreen>
        <HideOEMRegistrationScreen>true</HideOEMRegistrationScreen>
        <HideOnlineAccountScreens>true</HideOnlineAccountScreens>
        <HideWirelessSetupInOOBE>true</HideWirelessSetupInOOBE>
        <ProtectYourPC>3</ProtectYourPC>
      </OOBE>
      <UserAccounts>
        <LocalAccounts>
          <LocalAccount wcm:action="add">
            <Name>{u}</Name>
            <DisplayName>Iris Sandbox</DisplayName>
            <Group>Administrators</Group>
            <Password><Value>{pw}</Value><PlainText>true</PlainText></Password>
          </LocalAccount>
        </LocalAccounts>
      </UserAccounts>
      <AutoLogon>
        <Enabled>true</Enabled><LogonCount>999</LogonCount>
        <Username>{u}</Username>
        <Password><Value>{pw}</Value><PlainText>true</PlainText></Password>
      </AutoLogon>
      <FirstLogonCommands>
        <SynchronousCommand wcm:action="add">
          <Order>1</Order>
          <CommandLine>{cmd_rdp}</CommandLine>
        </SynchronousCommand>
        <SynchronousCommand wcm:action="add">
          <Order>2</Order>
          <CommandLine>{cmd_fw}</CommandLine>
        </SynchronousCommand>
        <SynchronousCommand wcm:action="add">
          <Order>3</Order>
          <CommandLine>{cmd_power}</CommandLine>
        </SynchronousCommand>
        <SynchronousCommand wcm:action="add">
          <Order>4</Order>
          <CommandLine>{cmd_ready}</CommandLine>
        </SynchronousCommand>
      </FirstLogonCommands>
    </component>
  </settings>
</unattend>
"""
