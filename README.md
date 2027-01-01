# Joe (`good-joe`)

*More human than human.* Pure-vision, local-first, cross-platform GUI hand-eye & visual QA automation framework built with Python 3.12 (`uv`), Pydantic v2, `pydantic-ai`, and MCP v2.

> **Positioning**: Local-first visual hand-eye & non-DOM QA engine for **Windows 4K Desktop**, **DirectX/Vulkan Games**, and **Android ADB** — usable as a Python QA SDK, CLI, or a **26-tool MCP Server** for Claude Code / Antigravity / Cursor.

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
  - Separates high-level planning (`VisionProvider` via `pydantic-ai` with configurable `JOE_VISION_THINKING_BUDGET`) from specialized local GUI grounding (`MolmoPoint-GUI-8B` or `OpenAIVisionGrounder`), protected by a Planner-Grounder Drift Guard.
  - **Tier 1 (`LocalExperienceStore`)**: bilingual EN/CJK semantic trajectory memory to skip redundant multi-step exploration.
  - **Tier 2 (`VisualPatchCache`)**: millisecond OpenCV template matching for zero-model repeated coordinates.
- **Observability**: Offline Material Design 3 HTML Trace Viewer (`report.html` + `summary.md` + `joe trace view`).

## Quick Start

### 1. Install (Zero-GPU Base Install)

Base installation has **zero PyTorch/CUDA dependencies** and works on any Windows/Linux machine:

```bash
uv sync
uv run joe doctor                       # Verify Windows DXGI/GDI capture (or --driver android)
```

- **Zero-GPU / No-Grounder MCP mode** (Claude / Antigravity / Cursor reads screenshots directly):
  ```bash
  uv run joe install-agent antigravity --no-grounder   # or: claude | cursor | all
  ```
- **Python SDK & Visual QA** (with local Grounder or any `pydantic-ai` Vision provider):

```python
from pydantic import BaseModel
import joe

joe.configure(
    grounder="http://localhost:8000",          # Local MolmoPoint-GUI-8B server (or JOE_GROUNDER_KIND=openai)
    vision="google:gemini-3.8-flash",          # Any pydantic-ai provider
    cache=".joe_cache",
    tracer=".joe_traces",
)

# Stateless primitives with fluent QA assertions
joe.click("Search input box", verify_change=True).expect_succeeded().expect_changed()
joe.type_text("你好，Joe！")
joe.press("enter")
joe.wait_for("Search results are visible", timeout_s=10.0)

class PriceInfo(BaseModel):
    total: float
    currency: str

info = joe.extract("Extract total price and currency", schema=PriceInfo)

# Stateful Agent with Experience Memory + post-act visual assertion
agent = joe.Agent(
    grounder="http://localhost:8000",
    vision="google:gemini-3.8-flash",
    cache=".joe_cache",
    experience=".joe_experience",
    tracer=".joe_traces",
)
result = agent.act(
    "Enter 'Joe2026' and submit the form",
    expect="Green CONFIRMED: Joe2026 banner is visible",
    max_steps=8,
)
```

## Native Local MolmoPoint-GUI-8B Server (Windows & Linux)

Base installation has **zero PyTorch/CUDA dependencies**. To run the local GPU Molmo server (`joe serve-molmo`), install CUDA-enabled PyTorch first (following the standard `transformers` workflow) and then the `[molmo-local]` extra:

- **In another project (wheel / `pip` / `uv`)**:
  ```bash
  # Option 1 (recommended, works with pip or uv): install PyTorch for your CUDA version from pytorch.org first
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install "good-joe[molmo-local]"

  # Option 2 (uv auto-detects your GPU/CUDA driver automatically):
  uv pip install --torch-backend=auto "good-joe[molmo-local]"
  ```
- **From this repository**:
  ```bash
  uv sync --extra molmo-local

  # Recommended one-time offline pre-quantization (33 GB FP32 -> 6.6 GB, ~6s startup):
  uv run joe quantize-molmo --model-path "/path/to/MolmoPoint-GUI-8B" --out "/path/to/MolmoPoint-GUI-8B-bnb4"
  ```

> **Windows PyTorch note**: PyPI's default Windows `torch` wheel is CPU-only (`torch.version.cuda is None`). Always install CUDA-enabled `torch` + `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) (e.g. `cu124` / `cu126` / `cu128`) or pass `--torch-backend=auto` in `uv`. Inside this repo, `pyproject.toml` pins `pytorch-cu128` via `[tool.uv.sources]`; override with `uv sync --extra molmo-local --index https://download.pytorch.org/whl/cu124` if needed.

| Profile (`-P`) | Best For | Peak VRAM | RTX 5080 Latency | Command |
|---|---|---:|---:|---|
| **`balanced`** *(default)* | 8–12 GB GPUs, or sharing GPU with other apps | **~7.3 GB** | ~506 ms | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4"` |
| **`fast`** | 16 GB+ GPUs, single-click workflows (7.3 px center) | ~11.4 GB | **~435 ms** | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P fast` |
| **`turbo`** *(lowest latency)* | 16 GB+ GPUs, incl. same-screen multi-query | ~11.4 GB | **~435 ms** cold / **~244 ms** warm | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P turbo` |
| **`fp8`** *(Linux/WSL2 only)* | Dedicated Linux GPU host, highest precision (6.7 px) | ~10.3 GB | ~476 ms | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B" -P fp8 --host 0.0.0.0` |

> **Alternative lightweight grounders**: Set `JOE_GROUNDER_KIND=openai` (or pass `--grounder-kind openai`) to connect to `llama-server` (GGUF), `vLLM`, or `Ollama` via `OpenAIVisionGrounder` (`holo15`, `holo2`, `ui_venus`, `qwen_vl`). See [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md).

## MCP Server (Claude Code / Antigravity / Cursor)

Joe ships a built-in **MCP v2** server exposing **26 native tools**:
- **Observe & Assert**: `joe_display_info` (live Grounder health probe), `joe_screenshot` (supports Windows `window_title` crop), `joe_ground`, `joe_see`, `joe_expect`, `joe_wait_for`, `joe_extract`
- **Act & Game Input**: `joe_click`, `joe_drag`, `joe_scroll`, `joe_type_text` (`clear` & `press_enter`), `joe_press`, `joe_hold_key`, `joe_wait`, `joe_batch`
- **App Lifecycle**: `joe_launch_app`, `joe_focus_window`, `joe_process_alive`, `joe_close_app`
- **VM / Sandbox Machines**: `joe_machine_list`, `joe_machine_start`, `joe_machine_stop`, `joe_machine_restart`, `joe_machine_snapshot`, `joe_machine_restore`
- **Autonomous Loop**: `joe_act` (with optional `expect`, `output_fields` & `dry_run`)

```bash
# One-command setup (installs joe-gui Skill + registers MCP Server automatically)
uv run joe install-agent antigravity      # or: claude | cursor | all

# Claude Code MCP one-liner
claude mcp add joe -- uv run --no-sync --directory /path/to/joe joe mcp
```

```json
{
  "mcpServers": {
    "joe": {
      "command": "uv",
      "args": ["run", "--no-sync", "--directory", "/path/to/joe", "joe", "mcp"]
    }
  }
}
```

Pass `--driver android` (plus optional `--adb-port 5038` / `--no-grounder`) in `args` to control an Android phone/emulator over ADB, or `--dry-run` for safe simulation. For full Agent Skill installation (`Antigravity`, `Claude Code`, `Cursor`) and troubleshooting, see [skills/joe-gui/SKILL.md](skills/joe-gui/SKILL.md) and [skills/joe-gui/references/setup.md](skills/joe-gui/references/setup.md).

## CLI Reference

```bash
uv run joe doctor                                       # Check Windows DXGI/GDI + Grounder
uv run joe doctor --driver android                      # Check Android ADB devices + Grounder
uv run joe screenshot --out screen.png                  # Capture desktop (or --driver android)
uv run joe ground "the red SUBMIT button"               # Ground coordinates without clicking
uv run joe click "the red SUBMIT button" --verify-change --cache-dir .joe_cache
uv run joe type "你好Joe" --target "Name input field"
uv run joe press "ctrl+s"                               # Or "back" / "home" on Android
uv run joe act "calculate 5 + 5 and get the answer" --extract-fields answer:int --json
uv run joe act "Open Settings and open Battery" --driver android --adb-port 5038 --expect "Battery page visible" --json
uv run joe trace list && uv run joe trace view         # Open offline Material Design 3 viewer
uv run joe mcp --transport stdio                        # Start 26-tool MCP v2 server
```

## Documentation

| Document | Audience | Purpose |
|---|---|---|
| [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md) | Humans & QA Engineers | Python SDK cookbook, `pytest` fixtures, `joe.testing` mocks, and [examples/](examples/) |
| [AGENTS.md](AGENTS.md) | AI Coding Agents | Repository map, invariants, quality gates, and environment gotchas |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Humans & Agents | Layered architecture, Mermaid data flows, 7 Protocols, and extension guide |
| [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md) | Humans & Agents | MolmoPoint-GUI-8B serving modes, quantization, and OpenAI grounders |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Humans & Agents | Completed milestones, benchmarks, and upcoming priorities |
| [skills/joe-gui/SKILL.md](skills/joe-gui/SKILL.md) | External AI Agents | Operating Windows desktop, games, and Android via Joe MCP / CLI |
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
