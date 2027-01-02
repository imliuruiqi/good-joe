# Joe Roadmap

> **Current Release**: `v0.1.0` ([PyPI](https://pypi.org/project/good-joe/) · [GitHub Release](https://github.com/imliuruiqi/good-joe/releases/tag/v0.1.0))

---

## Shipped in `v0.1.0`

- **Core Architecture**: Normalized `[0.0, 1.0]` coordinate system, 8 orthogonal `typing.Protocol` interfaces (`Driver`, `MachineProvider`, `Grounder`, `ActionCache`, `ExperienceStore`, `VisionProvider`, `Tracer`, `ConfirmationHook`), and `JoeConfig` (`pydantic-settings`).
- **Cross-Platform & Remote Drivers**:
  - `WindowsDriver`: Pure-`ctypes` DXGI Desktop Duplication (~17.6 ms at 4K, fullscreen DirectX/Vulkan) with GDI `mss` fallback, DPI v2, 64-bit `SendInput`, Unicode/CJK input, UAC/UIPI checks, fail-safe corner, `Esc` / human mouse takeover interrupts, click highlight overlay.
  - `LinuxDriver`: X11 (`mss` + `xdotool` + `xclip`) and Wayland (`grim` + `ydotool` + `wl-copy`).
  - `AndroidDriver`: Zero-dep ADB capture, tap/long-press/swipe/scroll, ADBKeyboard CJK input, custom `--adb-port`, TCP auto-connect.
  - `RDPDriver` (`[rdp]` extra) & `RemoteWorkerDriver` (`joe worker` HTTP daemon): Agentless Windows RDP and zero-AI remote 4K/game/sandbox execution.
- **VM / Sandbox Lifecycle (`joe machine`)**: `HyperVMachineProvider`, `VirtualBoxMachineProvider`, unattended Windows ISO provisioning (`init-windows`), differencing/linked clones, snapshots, and concurrent `MachinePool`.
- **Opinionated Grounding & Acceleration**:
  - Native `MolmoPoint-GUI-8B` server (`joe serve-molmo`, `joe quantize-molmo`): 4 profiles (`turbo` default, `fast`, `balanced`, `fp8`), offline 4-bit NF4 pre-quantization (33 GB → 6.6 GB, ~6 s load), 17/17 (100%) on the 4K benchmark (~6.7–7.3 px error, ~244 ms warm).
  - Fallback `OpenAIVisionGrounder` (`holo15`, `holo2`, `ui_venus`, `qwen_vl`) + `ZoomInGrounder` 2-stage drift guard.
  - 2-tier acceleration: `LocalExperienceStore` (EN/CJK trajectory memory) + `VisualPatchCache` (OpenCV template matching) + 4K native-resolution ROI diff (~4 ms).
- **SDK, Testing, CLI & MCP**:
  - Python SDK (`Joe` / `Agent` / `AsyncAgent`), fluent `.expect(...)` assertions, Pydantic v2 `extract(..., schema=...)`, `dry_run=True`, built-in `pytest11` plugin (`agent` fixture + failure capture + `suite_report.html`), and `joe.testing.fake_agent`.
  - 26-tool MCP v2 server (`stdio` / `streamable-http` / `sse`), Typer + Rich CLI, bundled `joe-gui` + `joe-sdk` skills (`joe install-agent`), and offline Material Design 3 Trace Viewer (`report.html`, `summary.md`, `joe trace view`).

---

## Next Priorities (`v0.2.x`)

1. **Lower Molmo Hosting Friction**
   - Pre-quantized 4-bit checkpoint distribution / auto-download workflow to avoid the 33 GB FP32 download step (GPU Docker hosting is already available under `docker/molmo/`).
2. **Visual Demos & Documentation Assets**
   - Real 4K desktop/game automation GIF and Material Design 3 Trace Viewer screenshot in `README.md`.
3. **Platform & Scope Expansion**
   - `MacOSDriver` (Quartz / CoreGraphics capture and input injection).
   - Multi-monitor selection and single-window scoping across drivers.
4. **Reliability & QA Ergonomics**
   - Retry/backoff policies and richer visual diff diagnostics in Trace Viewer.
   - Expanded live integration test coverage across Linux (X11/Wayland), RDP, and Android TCP targets.
