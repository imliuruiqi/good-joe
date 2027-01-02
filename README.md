# Joe (`good-joe`)

[![PyPI](https://img.shields.io/pypi/v/good-joe.svg)](https://pypi.org/project/good-joe/)
[![CI](https://github.com/imliuruiqi/good-joe/actions/workflows/ci.yml/badge.svg)](https://github.com/imliuruiqi/good-joe/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

*More human than human.* Pure-vision, local-first GUI automation and visual QA framework for desktops, DirectX/Vulkan games, Android devices, and isolated VMs — usable as a Python SDK, `pytest` plugin, CLI, or 26-tool MCP v2 server.

[Platforms](#platforms) · [Quick Start](#quick-start) · [MCP Server](#mcp-server) · [CLI Reference](#cli-reference) · [Documentation](#documentation)

---

## Why Dedicated Grounding by Default

UI workflows usually expose a single path to complete a task. General-purpose VLMs do not ground UI coordinates reliably enough across multi-step flows — one or two missed clicks on a small button or dense menu will stall or fail the entire run.

Joe is opinionated about separating **planning** from **grounding**:
- **Planner** (`pydantic-ai`: Gemini, OpenAI, Anthropic, or local endpoints) decides *what* to do next.
- **Grounder** (**`MolmoPoint-GUI-8B`**, hosted locally or on a LAN GPU machine) resolves *exact pixel coordinates* (**17/17 = 100%** accuracy, **6.7–7.3 px** center error on Joe's 4K benchmark).

The client package stays lightweight (**zero PyTorch/CUDA dependencies**); the GPU grounder runs as a decoupled HTTP service (`joe serve-molmo`) that multiple clients, VMs, or CI runners can share.

---

## Platforms

| Driver / Layer | Target | Backend & Capabilities |
|---|---|---|
| `windows` | Windows 4K Desktop & DX/Vulkan Games | Pure-`ctypes` DXGI Desktop Duplication (~17.6 ms at 4K) with GDI `mss` fallback, DPI v2, 64-bit `SendInput`, Unicode/CJK input, UAC/UIPI guard |
| `linux` | Linux Desktop | X11 (`mss` + `xdotool` + `xclip`) and Wayland (`grim` + `ydotool` + `wl-copy`) |
| `android` | Android Devices & Emulators | Zero-dep ADB (`screencap`, tap/long-press/swipe/scroll, ADBKeyboard CJK, TCP auto-connect) |
| `rdp` | Remote Windows VMs (agentless) | TLS + NLA RDP with UTF-16LE Unicode via `simple-rdp` (`[rdp]` extra) |
| `remote` | Remote 4K / Game / Sandbox Hosts | Lightweight HTTP daemon (`joe worker`, zero AI/MCP deps) |
| `joe machine` | Hyper-V & VirtualBox VMs | Start/stop/restart, snapshots, diff/linked clones, unattended `init-windows`, concurrent `MachinePool` |

### Core Engine

- **Precision & Drift Protection**: Dedicated local grounding + 2-stage `ZoomInGrounder` drift guard + 4K native-resolution ROI pixel diff (~4 ms).
- **2-Tier Local Acceleration**: `LocalExperienceStore` (bilingual EN/CJK trajectory memory) + `VisualPatchCache` (millisecond OpenCV template matching for repeated coordinates).
- **Visual QA & CI Testing**: Fluent `.expect(...)` assertions, Pydantic v2 `extract(..., schema=...)`, `dry_run=True` simulation, built-in `pytest` plugin (`agent` fixture, failure capture, `suite_report.html`), and `joe.testing.fake_agent` for headless CI unit tests.
- **Safety & Observability**: Fail-safe corner, global `Esc` abort, human mouse takeover detection, `ConfirmationHook`, and 100% offline Material Design 3 HTML traces (`report.html`, `summary.md`, `joe trace view`).

---

## Quick Start

### 1. Install Joe

Base installation has **zero PyTorch/CUDA dependencies** and runs on any CPU-only Windows or Linux machine:

```bash
# As a project dependency
uv add good-joe                     # or: pip install good-joe
uv add "good-joe[rdp]"              # optional: agentless RDP driver

# From this repository
uv sync
```

Copy `.env.example` to `.env` to configure `JOE_VISION_MODEL`, your provider API key, and `JOE_MOLMO_URL` (defaults to `http://127.0.0.1:8000`).

### 2. Start the Grounding Server (Recommended Default)

Install CUDA-enabled PyTorch first (PyPI's default Windows `torch` wheel is CPU-only), then `[molmo-local]`:

```bash
# External project (pip or uv)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "good-joe[molmo-local]"
# Or let uv select the CUDA backend automatically:
uv pip install --torch-backend=auto "good-joe[molmo-local]"

# Inside this repository (pinned to pytorch-cu128 in pyproject.toml)
uv sync --extra molmo-local

# One-time offline pre-quantization (33 GB FP32 -> 6.6 GB, ~6 s startup)
uv run joe quantize-molmo -m "/path/to/MolmoPoint-GUI-8B" -o "/path/to/MolmoPoint-GUI-8B-bnb4"
```

Start `joe serve-molmo` with the profile matching your GPU (pass `--host 0.0.0.0` to share one GPU box over LAN):

| Profile | Best For | Peak VRAM | RTX 5080 Latency | Command |
|---|---|---:|---:|---|
| **`turbo`** *(default)* | 16 GB+ GPUs, lowest latency (incl. same-screen multi-query) | ~11.4 GB | **~435 ms** cold / **~244 ms** warm | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4"` |
| **`fast`** | 16 GB+ GPUs, single-click workflows (7.3 px center error) | ~11.4 GB | **~435 ms** | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P fast` |
| **`balanced`** | **8–12 GB GPUs**, or sharing GPU with games/apps | **~7.3 GB** | ~506 ms | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P balanced` |
| **`fp8`** *(Linux/WSL2)* | Dedicated Linux GPU host, highest precision (6.7 px) | ~10.3 GB | ~476 ms | `uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B" -P fp8 --host 0.0.0.0` |

On Linux / WSL2 with NVIDIA Container Toolkit, you can also run it via Docker Compose:

```bash
docker compose -f docker/molmo/compose.yml up -d
```

Verify display capture and grounder connectivity:

```bash
uv run joe doctor                   # or: uv run joe doctor --driver android
```

> **Fallbacks (when no Molmo GPU host is available)**:
> - **Lightweight 2B–4B grounders**: Set `JOE_GROUNDER_KIND=openai` to connect `OpenAIVisionGrounder` to `llama-server` (GGUF), `vLLM`, or `Ollama` (`holo15`, `holo2`, `ui_venus`, `qwen_vl`). See [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md).
> - **No-grounder evaluation**: Pass `--no-grounder` to fall back to Planner direct coordinates (CPU-only, lower click reliability on dense UIs).

### 3. Run via Python SDK & Pytest

```python
from pydantic import BaseModel
from joe import Joe

class CalcResult(BaseModel):
    answer: int

with Joe(run_name="calc_check") as agent:
    res = agent.act(
        "Open Calculator and compute 256 * 128",
        output_schema=CalcResult,
    ).expect("Calculator displays 32,768")
    print(res.output.answer)
```

Joe registers a `pytest11` plugin automatically (no `conftest.py` required):

```python
def test_calculator(agent):
    with agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator"):
        agent.type("256*128", enter=True).expect("Calculator displays 32,768")
```

```bash
uv run pytest tests/qa/ --joe-trace=retain-on-failure
```

See [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md) and [examples/](examples/) for stateless scripts, game smoke tests, and offline `fake_agent` unit tests.

---

## MCP Server

Joe ships a native **MCP v2** server exposing **26 tools** for Claude Code, Antigravity, Cursor, or any MCP client:

- **Observe & Assert**: `joe_display_info`, `joe_screenshot` (supports Windows `window_title` crop), `joe_ground`, `joe_see`, `joe_expect`, `joe_wait_for`, `joe_extract`
- **Act**: `joe_click`, `joe_drag`, `joe_scroll`, `joe_type_text`, `joe_press`, `joe_hold_key`, `joe_wait`, `joe_batch`
- **App Lifecycle**: `joe_launch_app`, `joe_focus_window`, `joe_process_alive`, `joe_close_app`
- **VMs / Sandboxes**: `joe_machine_list`, `joe_machine_start`, `joe_machine_stop`, `joe_machine_restart`, `joe_machine_snapshot`, `joe_machine_restore`
- **Autonomous Loop**: `joe_act`

```bash
# Install bundled joe-gui + joe-sdk skills and register MCP server (uses grounder by default)
uv run joe install-agent antigravity                # or: claude | cursor | all

# Manual registration in Claude Code
claude mcp add joe -- uv run --no-sync --directory /path/to/good-joe joe mcp
```

```json
{
  "mcpServers": {
    "joe": {
      "command": "uv",
      "args": ["run", "--no-sync", "--directory", "/path/to/good-joe", "joe", "mcp"]
    }
  }
}
```

Pass `--driver android --adb-port 5038`, `--driver remote --remote-url http://<host>:8765`, `--dry-run`, or `--no-grounder` (CPU-only fallback) in `args` as needed. See [skills/joe-gui/SKILL.md](skills/joe-gui/SKILL.md) and [skills/joe-gui/references/setup.md](skills/joe-gui/references/setup.md).

---

## CLI Reference

```bash
# Diagnostics & primitives
uv run joe doctor                                       # Windows/Linux desktop + grounder
uv run joe doctor --driver android                      # Android ADB + grounder
uv run joe screenshot --out screen.png                  # Capture screen
uv run joe ground "the red SUBMIT button"               # Locate without clicking
uv run joe click "the red SUBMIT button" --verify-change --cache-dir .joe_cache
uv run joe type "你好Joe" --target "Name input field" --clear --enter
uv run joe press "ctrl+s"                               # Or "back" / "home" on Android

# Autonomous execution
uv run joe act "calculate 5 + 5" --extract-fields answer:int --json
uv run joe act "Open Settings and Battery" --driver android --expect "Battery page visible" --json

# Isolated VMs, remote worker, traces & MCP
uv run joe machine list                                 # Hyper-V / VirtualBox VMs
uv run joe worker --port 8765 --token secret            # Expose local driver over HTTP
uv run joe trace list && uv run joe trace view          # Offline Material Design 3 viewer
uv run joe mcp --transport stdio                        # 26-tool MCP v2 server
```

---

## Documentation

| Document | Audience | Purpose |
|---|---|---|
| [docs/SDK_GUIDE.md](docs/SDK_GUIDE.md) | Developers & QA | Python SDK patterns, `pytest` plugin, `joe.testing`, and [examples/](examples/) |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Developers & Agents | Layered architecture, data flows, 8 Protocols, and extension points |
| [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md) | Developers & Operators | MolmoPoint-GUI-8B profiles, quantization, CUDA setup, and fallback grounders |
| [skills/joe-gui/SKILL.md](skills/joe-gui/SKILL.md) | AI Agents | Operating live desktops, games, and Android via Joe MCP / CLI |
| [skills/joe-sdk/SKILL.md](skills/joe-sdk/SKILL.md) | AI Coding Agents | Authoring Joe Python scripts and `pytest` visual QA suites |
| [AGENTS.md](AGENTS.md) | AI Coding Agents | Repository map, architectural invariants, quality gates, and gotchas |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Contributors | Completed milestones, benchmarks, and upcoming work |
| [SECURITY.md](SECURITY.md) & [CONTRIBUTING.md](CONTRIBUTING.md) | Community | Safety boundaries, vulnerability disclosure, and contribution workflow |

---

## Development & Quality Gates

```bash
uv sync
uv run ruff check .
uv run mypy src tests
uv run pytest -m "not integration" -q

# Opt-in live desktop / model integration tests
uv run pytest -m integration -v -s

# Trace Viewer UI (only when editing trace-ui/)
npm --prefix trace-ui run check
npm --prefix trace-ui run build
```

## License

Licensed under the [Apache License 2.0](LICENSE).
