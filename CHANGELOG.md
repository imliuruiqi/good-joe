# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

## [0.1.0] - 2027-01-02

### Added
- **Pure-Vision GUI Engine & SDK**: Unified `Agent` / `Joe` SDK (`click`, `double_click`, `right_click`, `drag`, `scroll`, `type_text`, `press`, `hold_key`, `see`, `extract`, `expect`, `wait_for`, `act`), fluent `.expect(...)` / `expect_succeeded()` / `expect_changed()` assertions, `joe.testing.fake_agent` mocks, and built-in `pytest` plugin (`agent` / `joe_agent` fixtures, failure capture, and `suite_report.html`).
- **Cross-Platform & Remote Drivers**:
  - `WindowsDriver`: Pure-`ctypes` DXGI Desktop Duplication (~17.6 ms 4K capture, fullscreen DirectX/Vulkan support) with persistent GDI `mss` fallback, DPI Awareness v2, 64-bit Win32 `SendInput`, Unicode/CJK input, UAC detection, fail-safe corner, `Esc` / human mouse takeover interrupts, and click highlight overlay.
  - `LinuxDriver`: X11 (`mss` + `xdotool` + `xclip`) and Wayland (`grim` + `ydotool` + `wl-copy`).
  - `AndroidDriver`: Zero-dependency ADB capture, tap/long-press/swipe/scroll, ASCII & ADBKeyboard CJK input, custom `--adb-port`, TCP auto-connect, and `--no-grounder` mode.
  - `RDPDriver` (`[rdp]` extra) & `RemoteWorkerDriver` (`joe worker` HTTP daemon): Agentless Windows RDP (TLS+NLA, UTF-16LE Unicode) and lightweight zero-AI remote worker for 4K/DXGI/games/sandboxes.
- **VM / Sandbox Management (`joe machine`)**: `HyperVMachineProvider`, `VirtualBoxMachineProvider`, unattended Windows ISO provisioner (`init-windows`), differencing/linked clones, snapshots, and concurrent `MachinePool`.
- **Dual-Model Grounding & 2-Tier Acceleration**: Local `MolmoPoint-GUI-8B` server (`turbo` default / `fast` / `balanced` / `fp8` profiles + offline 4-bit pre-quantization), `OpenAIVisionGrounder` (`holo15`, `holo2`, `ui_venus`, `qwen_vl`), `ZoomInGrounder` + Drift Guard, `LocalExperienceStore`, and `VisualPatchCache`.
- **MCP v2 Server & CLI**: 26 native MCP tools (including `joe_batch`, window screenshot crop, app lifecycle, and VM/sandbox management), Typer + Rich CLI, and one-command `joe install-agent` (installs `joe-gui` + `joe-sdk` skills and registers MCP) for Antigravity, Claude Code, and Cursor.
- **Offline Trace Viewer**: Material Design 3 HTML report (`report.html`), `summary.md`, and `joe trace view`.

[Unreleased]: https://github.com/imliuruiqi/good-joe/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/imliuruiqi/good-joe/releases/tag/v0.1.0
