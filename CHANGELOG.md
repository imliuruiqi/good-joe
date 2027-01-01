# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

### Added
- **Pure-Vision GUI Engine & SDK**: Unified `Agent` / `Joe` SDK (`click`, `double_click`, `right_click`, `drag`, `scroll`, `type_text`, `press`, `hold_key`, `see`, `extract`, `expect`, `wait_for`, `act`), fluent `result.expect_succeeded()` / `result.expect_changed()` assertions, `joe.testing` mock helpers, and built-in `pytest` plugin (`joe_agent`, `joe_trace_dir`).
- **Windows 4K & Game Driver (`WindowsDriver`)**: Pure-`ctypes` DXGI Desktop Duplication (~17.6 ms 4K capture, fullscreen DirectX/Vulkan support) with persistent GDI `mss` fallback, DPI Awareness v2, 64-bit Win32 `SendInput`, Unicode/CJK input, UAC detection, fail-safe corner, `Esc` / human mouse takeover interrupts, and click highlight overlay.
- **Android ADB Driver (`AndroidDriver`)**: Zero-dependency ADB capture, tap/long-press/swipe/scroll, ASCII & ADBKeyboard CJK input, custom `--adb-port`, and `--no-grounder` mode.
- **Dual-Model Grounding & 2-Tier Acceleration**: Local `MolmoPoint-GUI-8B` server (`balanced` / `fast` / `turbo` / `fp8` profiles + offline 4-bit pre-quantization), `OpenAIVisionGrounder` (`holo15`, `holo2`, `ui_venus`, `qwen_vl`), `ZoomInGrounder` + Drift Guard, `LocalExperienceStore`, and `VisualPatchCache`.
- **MCP v2 Server & CLI**: 26 native MCP tools (including `joe_batch`, window screenshot crop, app lifecycle, and VM/sandbox machine management), Typer + Rich CLI, and one-command `joe install-agent` for Antigravity, Claude Code, and Cursor.
- **Offline Trace Viewer**: Material Design 3 HTML report (`report.html`), `summary.md`, and `joe trace view`.
