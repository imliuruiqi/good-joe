# AGENTS.md — Guide for AI Coding Agents Working on Iris

> **Iris** is a pure-vision, local-first, cross-platform GUI hand-eye & visual QA engine (Windows 4K Desktop + DirectX/Vulkan Games + Android ADB), built with Python 3.12 (`uv`), Pydantic v2, `pydantic-ai`, and MCP v2.

## 1. Quick Repository Map

```text
src/iris/
├── core/               # Domain contracts (NO external driver/model side effects)
│   ├── types.py        # Immutable Pydantic models + Screenshot (OpenCV resize_jpeg + _rgb_cache)
│   ├── protocols.py    # 8 orthogonal Protocols: Driver, MachineProvider, Grounder, ActionCache,
│   │                   #   ExperienceStore, VisionProvider, Tracer, ConfirmationHook
│   ├── config.py       # IrisConfig(BaseSettings) loading IRIS_* & .env
│   ├── geometry.py     # [0.0, 1.0] normalized <-> pixel <-> Win32 absolute transforms
│   └── errors.py       # IrisError hierarchy (FailSafeTriggeredError, HumanInterruptError, ...)
├── drivers/            # OS, remote RDP & mobile execution backends
│   ├── windows/        # WindowsDriver package: driver.py (DPI v2, SendInput, Unicode/paste, Esc),
│   │                   #   capture.py (pure-ctypes DXGI ~17ms 4K + GDI mss), overlay.py, win32_types.py
│   ├── linux.py        # LinuxDriver (X11 mss+xdotool+xclip / Wayland grim+ydotool+wl-copy)
│   ├── rdp.py          # Agentless RDPDriver (simple-rdp: TLS+NLA, 1080p ~2ms, UTF-16LE Chinese)
│   ├── remote.py       # RemoteWorkerDriver (HTTP client to `iris worker` for 4K/DXGI/games/sandbox)
│   ├── android.py      # Zero-dep AndroidDriver over ADB (screencap, tap/swipe, ADBKeyboard)
│   └── process.py      # App/window lifecycle: launch_app, focus_window, get_window_rect, is_process_running, close_process
├── worker/             # Lightweight Starlette HTTP worker daemon (`iris worker`, zero AI deps)
├── machines/           # Agentless isolated VM / sandbox lifecycle providers
│   ├── hyperv.py       # HyperVMachineProvider (Win Pro/Ent: start/stop/snapshot/restore/diff-clone/init-windows)
│   ├── virtualbox.py   # VirtualBoxMachineProvider (Win Home/macOS/Linux via VBoxManage + linked clones)
│   ├── pool.py         # MachinePool & MachineLease (concurrent exclusive leases + auto snapshot reset)
│   └── unattend.py     # Zero-dep ISO9660+Joliet builder & Windows Autounattend.xml generator
├── grounders/          # UI coordinate locators
│   ├── molmo.py        # MolmoPointHttpGrounder client
│   ├── openai_vision.py# OpenAIVisionGrounder (Holo1.5/2, UI-Venus, Qwen-VL, llama-server/Ollama)
│   ├── zoom.py         # ZoomInGrounder (2-stage crop refinement for 4K dense UI)
│   └── cached.py       # CachingGrounder decorator
├── cache/              # 2-tier low-cost acceleration
│   ├── visual.py       # VisualPatchCache (OpenCV template matching for low-level coordinates)
│   └── experience.py   # LocalExperienceStore (JSONL EN+CJK semantic trajectory memory)
├── vision/             # High-level VLM Planner / Verifier / Extractor
│   └── pydantic_ai.py  # PydanticAIVisionProvider (see, extract, plan_step, verify_step, thinking_budget)
├── engine/             # Execution orchestration
│   ├── primitives.py   # AsyncPrimitives (dry_run, clear/press_enter, hold_key, unified trace recording)
│   ├── grounding_guard.py # Box/ZoomIn Drift Guard & coordinate delta helpers
│   ├── _plan_exec.py   # PlannedAction target resolution & action dispatch
│   ├── agent.py        # AsyncAgent (SlidingWindowMemory, ExperienceMemory, multi-action batch, act+expect)
│   ├── factory.py      # Component assembly factories (`build_primitives`, `build_agent`)
│   ├── diff.py         # Fast OpenCV full-frame + 10x6 grid + native-res local ROI diff (~4ms 4K)
│   └── sync.py         # Sync facades (`Iris`, `Agent`, module-level `iris.*`)
├── serving/            # Local MolmoPoint-GUI-8B server (`molmo.py`, `molmo_backend.py`,
│                       #   `molmo_schemas.py`, `molmo_metrics.py`, `molmo_kernels.py`)
├── trace/              # Offline Trace Viewer (`local.py`, `annotate.py`, `viewer.py`, `markdown.py`,
│                       #   `server.py`, compiled `_{report,index}_template.html`)
├── mcp/                # Modular MCP tool groups (`batch.py`, `tools_{actions,vision,lifecycle,machines}.py`)
├── mcp_server.py       # MCP v2 (`MCPServer`) entry point exposing 26 native tools (stdio / http / sse)
└── cli/                # Typer + Rich CLI (`app.py`, `_options.py`, `actions.py`, `vision.py`,
                        #   `machines.py`, `serving.py`, `trace.py`, `install_agent.py`, `_format.py`)
trace-ui/               # Dev-only Vite + TypeScript + Biome source compiled into single-file
                        #   `src/iris/trace/_{report,index}_template.html` (zero Python runtime deps)
```

## 2. Architectural Invariants (Do Not Break)

1. **Normalized Coordinates Everywhere**: Internal APIs, `Driver`, `Grounder`, `ActionCache`, and `TraceEvent` strictly use `[0.0, 1.0]` normalized coordinates (`NormalizedPoint` / `NormalizedBox`). Only `Driver` implementations convert to physical pixels.
2. **Protocol Decoupling**: Always depend on `iris.core.protocols.*` (`Driver`, `Grounder`, `VisionProvider`, `ActionCache`, `ExperienceStore`, `Tracer`, `ConfirmationHook`) rather than concrete classes.
3. **Same-Frame Planner & Grounder Consistency**: In `AsyncAgent.act()`, pass the exact `before` `Screenshot` seen by the Planner into `_execute_plan(plan, screenshot=before)` so Grounder coordinates, drift metrics, and Trace overlays always reference the same frame.
4. **Strict Typing, Lint & Complexity Guardrails**: `pyproject.toml` enforces `mypy --strict` + `pydantic.mypy` (`warn_unreachable = true`, `disallow_any_generics = true`) and `ruff` (100-char line length, plus complexity caps `C901 <= 15`, `PLR0912 <= 15`, `PLR0915 <= 65`).
5. **Security, Commits & Versioning**: Never commit `.env`, `.iris_cache/`, `.iris_experience/`, `.iris_traces/`, or `trace-ui/node_modules/` (all ignored in `.gitignore`). All commits MUST follow **Conventional Commits** (`feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `test:`, `build:`, `chore:`, `ci:`), and releases follow **Semantic Versioning (SemVer 2.0.0)**.

## 3. Quality Gates & Commands

Run before every commit (use `--no-sync` when offline):

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -m "not integration" -q
```

When modifying the Trace Viewer / Hub UI under `trace-ui/`, rebuild the single-file offline templates and run TS/Biome checks before committing:

```bash
npm --prefix trace-ui run check
npm --prefix trace-ui run build
```

Opt-in live integration tests (require real Windows desktop / Molmo server / API key):

```bash
uv run pytest -m integration -v -s
```

## 4. Known Environment Gotchas

- **MCP SDK v2**: This repo uses `mcp>=2.0.0` where `FastMCP` was renamed to `MCPServer` (`from mcp.server.mcpserver import MCPServer`) and `ImageContent` uses `mime_type` (snake_case).
- **Windows ADB Port 5037 Conflict**: If `adb devices` hangs because another local process occupies port `5037`, set `IRIS_ADB_SERVER_PORT=5038` (or pass `--adb-port 5038`).
- **4K Screen Diff**: Always pass `focus_point` to `compare_screenshots()` when verifying clicks/edits so small localized changes on 3840×2160 displays are caught by the native-resolution ROI diff.
- **Mobile Scrolling**: Prefer `scroll` over `drag` on Android to avoid triggering OS bottom/edge navigation gestures.

## 5. Documentation Index

- [README.md](README.md) — Quick start, CLI, MCP setup, and feature overview
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Layered architecture, data flow, and extension points
- [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md) — Local MolmoPoint-GUI-8B & OpenAI-compatible grounder serving guide
- [docs/ROADMAP.md](docs/ROADMAP.md) — Current milestone status and next priorities
- [skills/iris-gui/SKILL.md](skills/iris-gui/SKILL.md) — External AI Agent usage guide (MCP & CLI)
