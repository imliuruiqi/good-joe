# AGENTS.md — Guide for AI Coding Agents Working on Iris

> **Iris** is a pure-vision, local-first, cross-platform GUI hand-eye & visual QA engine (Windows 4K Desktop + DirectX/Vulkan Games + Android ADB), built with Python 3.12 (`uv`), Pydantic v2, `pydantic-ai`, and MCP v2.

## 1. Quick Repository Map

```text
src/iris/
├── core/               # Domain contracts (NO external driver/model side effects)
│   ├── types.py        # Immutable Pydantic models + Screenshot (OpenCV resize_jpeg + _rgb_cache)
│   ├── protocols.py    # 7 orthogonal Protocols: Driver, Grounder, ActionCache, ExperienceStore,
│   │                   #   VisionProvider, Tracer, ConfirmationHook
│   ├── config.py       # IrisConfig(BaseSettings) loading IRIS_* & .env
│   ├── geometry.py     # [0.0, 1.0] normalized <-> pixel <-> Win32 absolute transforms
│   └── errors.py       # IrisError hierarchy (FailSafeTriggeredError, HumanInterruptError, ...)
├── drivers/            # OS & mobile execution backends
│   ├── windows.py      # WindowsDriver: Per-Monitor DPI v2, 64-bit SendInput, Unicode/paste, Esc
│   ├── _win32_capture.py # Pure-ctypes DXGI Desktop Duplication (~17ms 4K) + GDI mss fallback
│   ├── _win32_overlay.py # Optional click-through translucent red click-highlight ring
│   ├── android.py      # Zero-dep AndroidDriver over ADB (screencap, tap/swipe, ADBKeyboard)
│   └── process.py      # App/window lifecycle: launch_app, focus_window, is_process_running, close_process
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
│   ├── primitives.py   # AsyncPrimitives (dry_run, Drift Guard, ROI diff, hold_key)
│   ├── agent.py        # AsyncAgent (SlidingWindowMemory, ExperienceMemory, act+expect, interrupts)
│   ├── diff.py         # Fast OpenCV full-frame + native-res local ROI screenshot diff (~4ms 4K)
│   └── sync.py         # Sync facades (Iris, Agent, module-level iris.*)
├── serving/molmo.py    # Local FastAPI MolmoPoint-GUI-8B server (bnb4, DualPath INT4, KV prefix cache)
├── trace/              # Offline Material Design 3 HTML/Markdown Trace Viewer & local HTTP server
├── mcp_server.py       # MCP v2 (`MCPServer`) exposing 19 native tools (stdio / streamable-http / sse)
└── cli/app.py          # Typer CLI (`iris doctor|screenshot|ground|click|act|mcp|serve-molmo|trace`)
```

## 2. Architectural Invariants (Do Not Break)

1. **Normalized Coordinates Everywhere**: Internal APIs, `Driver`, `Grounder`, `ActionCache`, and `TraceEvent` strictly use `[0.0, 1.0]` normalized coordinates (`NormalizedPoint` / `NormalizedBox`). Only `Driver` implementations convert to physical pixels.
2. **Protocol Decoupling**: Always depend on `iris.core.protocols.*` (`Driver`, `Grounder`, `VisionProvider`, `ActionCache`, `ExperienceStore`, `Tracer`, `ConfirmationHook`) rather than concrete classes.
3. **Same-Frame Planner & Grounder Consistency**: In `AsyncAgent.act()`, pass the exact `before` `Screenshot` seen by the Planner into `_execute_plan(plan, screenshot=before)` so Grounder coordinates, drift metrics, and Trace overlays always reference the same frame.
4. **Strict Typing & Zero Lint Warnings**: `pyproject.toml` enforces `mypy --strict` + `pydantic.mypy` (`warn_unreachable = true`, `disallow_any_generics = true`) and `ruff` (100-char line length).
5. **Security & Local State Hygiene**: Never commit `.env`, `.iris_cache/`, `.iris_experience/`, or `.iris_traces/` (all ignored in `.gitignore`). Keep `main` commits in Conventional Commits format (`feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `test:`).

## 3. Quality Gates & Commands

Run before every commit (use `--no-sync` when offline):

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -m "not integration" -q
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
