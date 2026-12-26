# Iris

Pure-vision, local-first, cross-platform GUI hand-eye & visual QA automation framework built with Python 3.12 (`uv`), Pydantic v2, `pydantic-ai`, and MCP v2.

> **Positioning**: Local-first visual hand-eye & non-DOM QA engine for **Windows 4K Desktop**, **DirectX/Vulkan Games**, and **Android ADB** — usable as a Python QA SDK, CLI, or a **20-tool MCP Server** for Claude Code / Antigravity / Cursor.

## Highlights

- **Pure-Vision & QA Assertion Ergonomics**:
  - Natural-language primitives (`click`, `double_click`, `right_click`, `drag`, `scroll`, `type_text`, `press`, `hold_key`, `see`, `extract`, `expect`, `wait_for`, `act`) + app/window lifecycle helpers (`launch_app`, `focus_window`, `is_process_running`, `close_process`).
  - Built-in QA assertions: `agent.act("...", expect="Green banner visible")`, `result.expect_succeeded()`, `result.expect_changed()`, and `dry_run=True` simulation mode.
- **High-Speed Windows 4K + Game Capture (`WindowsDriver`)**:
  - Zero-dependency pure-`ctypes` **DXGI Desktop Duplication** (`~17.6 ms` 4K capture, supports fullscreen DirectX/Vulkan games) with automatic fallback to persistent GDI `mss`.
  - Zero-copy `_rgb_cache` + OpenCV `resize_jpeg` (`4.2 ms`) + native-resolution 4K ROI pixel-diff (`4.0 ms`) — **6.5× faster** local visual pipeline (`284 ms -> 43 ms/step`).
  - Per-Monitor DPI Awareness v2, 64-bit Win32 `SendInput`, Unicode/Chinese typing, UAC detection, global `Esc` / human mouse takeover interrupts, fail-safe corner, and optional Win32 click highlight overlay.
- **Android ADB Driver (`AndroidDriver`)**:
  - Zero extra Python dependencies: `screencap -p` (auto orientation), `tap` / long-press / `swipe` / `scroll`, ASCII & ADBKeyboard `ADB_INPUT_B64` CJK input, `keyevent` / `keycombination`, custom `--adb-port`, and zero-VRAM `--no-grounder` mode.
- **Dual-Model Precision & 2-Tier Low-Cost Acceleration**:
  - Separates high-level planning (`VisionProvider` via `pydantic-ai` with configurable `IRIS_VISION_THINKING_BUDGET`) from specialized local GUI grounding (`MolmoPoint-GUI-8B` or `OpenAIVisionGrounder`), protected by a Planner-Grounder Drift Guard.
  - **Tier 1 (`LocalExperienceStore`)**: bilingual EN/CJK semantic trajectory memory to skip redundant multi-step exploration.
  - **Tier 2 (`VisualPatchCache`)**: millisecond OpenCV template matching for zero-model repeated coordinates.
- **Observability**: Offline Material Design 3 HTML Trace Viewer (`report.html` + `summary.md` + `iris trace view`).

## Quick Start

### 1. Install (Zero-GPU Base Install)

Base installation has **zero PyTorch/CUDA dependencies** and works on any Windows/Linux machine:

```bash
uv sync
uv run iris doctor                       # Verify Windows DXGI/GDI capture (or --driver android)
```

- **Zero-GPU / No-Grounder MCP mode** (Claude / Antigravity / Cursor reads screenshots directly):
  ```bash
  uv run iris install-agent antigravity --no-grounder   # or: claude | cursor | all
  ```
- **Python SDK & Visual QA** (with local Grounder or any `pydantic-ai` Vision provider):

```python
from pydantic import BaseModel
import iris

iris.configure(
    grounder="http://localhost:8000",          # Local MolmoPoint-GUI-8B server (or IRIS_GROUNDER_KIND=openai)
    vision="google:gemini-3.8-flash",          # Any pydantic-ai provider
    cache=".iris_cache",
    tracer=".iris_traces",
)

# Stateless primitives with fluent QA assertions
iris.click("Search input box", verify_change=True).expect_succeeded().expect_changed()
iris.type_text("你好，Iris！")
iris.press("enter")
iris.wait_for("Search results are visible", timeout_s=10.0)

class PriceInfo(BaseModel):
    total: float
    currency: str

info = iris.extract("Extract total price and currency", schema=PriceInfo)

# Stateful Agent with Experience Memory + post-act visual assertion
agent = iris.Agent(
    grounder="http://localhost:8000",
    vision="google:gemini-3.8-flash",
    cache=".iris_cache",
    experience=".iris_experience",
    tracer=".iris_traces",
)
result = agent.act(
    "Enter 'Iris2026' and submit the form",
    expect="Green CONFIRMED: Iris2026 banner is visible",
    max_steps=8,
)
```

## Native Local MolmoPoint-GUI-8B Server (Windows & Linux)

```bash
uv sync --extra molmo-local

# Recommended one-time offline pre-quantization (33 GB FP32 -> 6.6 GB, ~6s startup):
uv run iris quantize-molmo --model-path "/path/to/MolmoPoint-GUI-8B" --out "/path/to/MolmoPoint-GUI-8B-bnb4"
```

> **CUDA version note**: `pyproject.toml` pins `pytorch-cu128` for `--extra molmo-local` (RTX 40/50 series). On CUDA 12.4/12.6 or CPU, override with `uv sync --extra molmo-local --index https://download.pytorch.org/whl/cu124` (or `/cpu`). Base `uv sync` does **not** install PyTorch.

| Profile (`-P`) | Best For | Peak VRAM | RTX 5080 Latency | Command |
|---|---|---:|---:|---|
| **`balanced`** *(default)* | 8–12 GB GPUs, or sharing GPU with other apps | **~7.3 GB** | ~506 ms | `uv run iris serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4"` |
| **`fast`** | 16 GB+ GPUs, single-click workflows (7.3 px center) | ~11.4 GB | **~435 ms** | `uv run iris serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P fast` |
| **`turbo`** *(lowest latency)* | 16 GB+ GPUs, incl. same-screen multi-query | ~11.4 GB | **~435 ms** cold / **~244 ms** warm | `uv run iris serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P turbo` |
| **`fp8`** *(Linux/WSL2 only)* | Dedicated Linux GPU host, highest precision (6.7 px) | ~10.3 GB | ~476 ms | `uv run iris serve-molmo -m "/path/to/MolmoPoint-GUI-8B" -P fp8 --host 0.0.0.0` |

> **Alternative lightweight grounders**: Set `IRIS_GROUNDER_KIND=openai` (or pass `--grounder-kind openai`) to connect to `llama-server` (GGUF), `vLLM`, or `Ollama` via `OpenAIVisionGrounder` (`holo15`, `holo2`, `ui_venus`, `qwen_vl`). See [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md).

## MCP Server (Claude Code / Antigravity / Cursor)

Iris ships a built-in **MCP v2** server exposing **20 native tools**:
- **Observe & Assert**: `iris_display_info` (live Grounder health probe), `iris_screenshot` (supports Windows `window_title` crop), `iris_ground`, `iris_see`, `iris_expect`, `iris_wait_for`, `iris_extract`
- **Act & Game Input**: `iris_click`, `iris_drag`, `iris_scroll`, `iris_type_text` (`clear` & `press_enter`), `iris_press`, `iris_hold_key`, `iris_wait`, `iris_batch`
- **App Lifecycle**: `iris_launch_app`, `iris_focus_window`, `iris_process_alive`, `iris_close_app`
- **Autonomous Loop**: `iris_act` (with optional `expect`, `output_fields` & `dry_run`)

```bash
# One-command setup (installs iris-gui Skill + registers MCP Server automatically)
uv run iris install-agent antigravity      # or: claude | cursor | all

# Claude Code MCP one-liner
claude mcp add iris -- uv run --no-sync --directory /path/to/iris iris mcp
```

```json
{
  "mcpServers": {
    "iris": {
      "command": "uv",
      "args": ["run", "--no-sync", "--directory", "/path/to/iris", "iris", "mcp"]
    }
  }
}
```

Pass `--driver android` (plus optional `--adb-port 5038` / `--no-grounder`) in `args` to control an Android phone/emulator over ADB, or `--dry-run` for safe simulation. For full Agent Skill installation (`Antigravity`, `Claude Code`, `Cursor`) and troubleshooting, see [skills/iris-gui/SKILL.md](skills/iris-gui/SKILL.md) and [skills/iris-gui/references/setup.md](skills/iris-gui/references/setup.md).

## CLI Reference

```bash
uv run iris doctor                                       # Check Windows DXGI/GDI + Grounder
uv run iris doctor --driver android                      # Check Android ADB devices + Grounder
uv run iris screenshot --out screen.png                  # Capture desktop (or --driver android)
uv run iris ground "the red SUBMIT button"               # Ground coordinates without clicking
uv run iris click "the red SUBMIT button" --verify-change --cache-dir .iris_cache
uv run iris type "你好Iris" --target "Name input field"
uv run iris press "ctrl+s"                               # Or "back" / "home" on Android
uv run iris act "calculate 5 + 5 and get the answer" --extract-fields answer:int --json
uv run iris act "Open Settings and open Battery" --driver android --adb-port 5038 --expect "Battery page visible" --json
uv run iris trace list && uv run iris trace view         # Open offline Material Design 3 viewer
uv run iris mcp --transport stdio                        # Start 20-tool MCP v2 server
```

## Documentation

| Document | Audience | Purpose |
|---|---|---|
| [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md) | Humans & QA Engineers | Python SDK cookbook, `pytest` fixtures, `iris.testing` mocks, and [examples/](examples/) |
| [AGENTS.md](AGENTS.md) | AI Coding Agents | Repository map, invariants, quality gates, and environment gotchas |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Humans & Agents | Layered architecture, Mermaid data flows, 7 Protocols, and extension guide |
| [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md) | Humans & Agents | MolmoPoint-GUI-8B serving modes, quantization, and OpenAI grounders |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Humans & Agents | Completed milestones, benchmarks, and upcoming priorities |
| [skills/iris-gui/SKILL.md](skills/iris-gui/SKILL.md) | External AI Agents | Operating Windows desktop, games, and Android via Iris MCP / CLI |
| [SECURITY.md](SECURITY.md) & [CONTRIBUTING.md](CONTRIBUTING.md) | Community | Safety guardrails, vulnerability reporting, and contribution workflow |

## License

Licensed under the [Apache License 2.0](LICENSE).

## Development & Quality Gates

```bash
uv sync
uv run ruff check .
uv run mypy src tests
uv run pytest -m "not integration" -q
uv run pytest -m integration -v -s
```
