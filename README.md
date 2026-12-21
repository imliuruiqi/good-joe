# Iris

Pure-vision, AI-native, local-first, cross-platform GUI automation framework built with Python (`uv`), `pydantic` v2, `pydantic-ai`, and strict `Protocol` decoupling.

## Highlights

- **Pure-Vision & Natural Language First**: Operate the desktop with intuitive primitives (`click`, `double_click`, `right_click`, `drag`, `scroll`, `type_text`, `press`, `see`, `extract`, `expect`, `wait_for`, `act`).
- **Dual-Model Precision**: Separates high-level planning (`VisionProvider` via `pydantic-ai` — Gemini, OpenAI, Anthropic, or local OpenAI-compatible models) from specialized GUI point grounding (`MolmoPointHttpGrounder`), normalized internally to `[0.0, 1.0]`.
- **Low-Cost Execution**:
  - `VisualPatchCache` (`CachingGrounder`) matches repeated UI targets via OpenCV template matching at zero model cost, automatically invalidating stale cache entries when an action causes no screen change.
  - Fast pixel-diff pre-check (`compare_screenshots`) avoids unnecessary VLM verification calls.
- **Stateful & Stateless Modes**:
  - Stateless functions (`iris.click(...)`) & Typer CLI (`iris ground`, `iris click`, `iris see`, `iris act`) — ready for external AI agents (e.g., Claude Code) to use Iris as a Grounder + Executor skill.
  - Stateful `Agent` / `AsyncAgent` preserving full text step history and a bounded sliding window of recent screenshots.
- **Windows Primary-Display Driver**: Per-Monitor DPI Awareness v2, 64-bit Win32 `SendInput`, native Unicode/Chinese text input (plus clipboard paste mode), UAC/elevated window detection, and mouse-corner fail-safe.

## Quick Start

```python
from pydantic import BaseModel
import iris

# Configure once (or via IRIS_MOLMO_URL / IRIS_VISION_MODEL / IRIS_CACHE_DIR / IRIS_TRACE_DIR)
iris.configure(
    grounder="http://localhost:8000",          # Local/WSL MolmoPoint-GUI-8B server
    vision="google-gla:gemini-2.5-flash",      # Any pydantic-ai provider
    cache=".iris_cache",
    tracer=".iris_traces",
)

# Stateless primitives
iris.click("Search input box")
iris.type_text("你好，Iris！")
iris.press("enter")
iris.wait_for("Search results are visible", timeout_s=10.0)

class PriceInfo(BaseModel):
    total: float
    currency: str

info = iris.extract("Extract total price and currency", schema=PriceInfo)

# Stateful Agent with operation history + autonomous dual-model act()
agent = iris.Agent(
    grounder="http://localhost:8000",
    vision="google-gla:gemini-2.5-flash",
    cache=".iris_cache",
    tracer=".iris_traces",
)
agent.click("Settings gear icon")
result = agent.act("Enable dark mode", max_steps=10)
```

## Native Local MolmoPoint-GUI-8B Server (Windows & Linux)

Install the optional local CUDA 12.8 dependencies (`torch+cu128`, `bitsandbytes`, `transformers`, `fastapi`, `uvicorn`):

```bash
uv sync --extra molmo-local

# Recommended one-time offline pre-quantization (shrinks 33 GB FP32 -> 6.6 GB, ~6s startup):
uv run iris quantize-molmo --model-path "E:\models\MolmoPoint-GUI-8B" --out "E:\models\MolmoPoint-GUI-8B-bnb4"
```

Choose one of three serving modes based on your GPU VRAM and platform (see [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md) for full details and [experiments/grounding_bench/README.md](experiments/grounding_bench/README.md) for preserved RTX 5080 benchmarks):

| Mode | Best For | Peak VRAM | RTX 5080 Latency | Command |
|---|---|---:|---:|---|
| **① Low-VRAM Standard** *(default)* | 8–12 GB GPUs, or sharing GPU with other apps | **~7.3 GB** | ~506 ms | `uv run iris serve-molmo -m "E:\models\MolmoPoint-GUI-8B-bnb4" --no-cpu-offload` |
| **② 16GB+ DualPath Turbo** *(recommended)* | 16 GB+ GPUs on Windows or Linux (zero Triton) | ~11.4 GB | **~435 ms** cold / **~244 ms** warm | Add `--dual-path-int4` (and `--kv-prefix-cache` for same-screen multi-query) |
| **③ Linux/WSL2 Advanced** | Dedicated Linux GPU host or highest FP8 precision (6.7 px) | ~10.3–11.3 GB | ~433–476 ms | Add `--host 0.0.0.0 --compile` (optional `--quant-backend torchao-fp8`) |

Or configure `IRIS_MOLMO_MODEL_PATH` in `.env` (e.g. a local NTFS directory) and simply run:

```bash
uv run iris serve-molmo
```

> **Alternative lightweight models**: Iris also ships `iris.OpenAIVisionGrounder` (presets: `holo15`, `holo2`, `ui_venus`, `qwen_vl`) for connecting to `llama-server` (GGUF), `vLLM`, or `Ollama`. See [docs/GROUNDING_SERVING.md](docs/GROUNDING_SERVING.md).

## CLI (for Humans & External AI Agents)

```bash
uv run iris doctor
uv run iris serve-molmo --no-cpu-offload --dual-path-int4 --kv-prefix-cache
uv run iris screenshot --out screen.png
uv run iris ground "the red SUBMIT button"
uv run iris click "the red SUBMIT button" --verify-change --cache-dir .iris_cache
uv run iris type "你好Iris" --target "Name input field"
uv run iris press "ctrl+s"
uv run iris see "Save confirmation banner is visible" --vision google:gemini-3.8-flash
uv run iris act "Open Notepad and write hello" --vision google:gemini-3.8-flash
uv run iris trace list
uv run iris trace view
uv run iris mcp --transport stdio                  # MCP Server for Claude Code / Antigravity
uv run iris mcp --driver android --transport stdio # MCP Server targeting Android ADB
```

## MCP Server (Claude Code / Antigravity / Cursor)

Iris ships a built-in Model Context Protocol (`mcp` v2) server exposing 13 native GUI tools (`iris_display_info`, `iris_screenshot`, `iris_ground`, `iris_click`, `iris_drag`, `iris_scroll`, `iris_type_text`, `iris_press`, `iris_wait`, `iris_see`, `iris_wait_for`, `iris_extract`, `iris_act`):

```json
{
  "mcpServers": {
    "iris": {
      "command": "uv",
      "args": ["run", "--directory", "e:/projects/iris", "iris", "mcp"]
    }
  }
}
```

Pass `--driver android` (and optional `--adb-serial <id>`) in `args` to control an Android phone/emulator over ADB, or `--dry-run` for safe simulation.

## Development & Quality Gates

```bash
uv sync
uv run ruff check .
uv run mypy src tests
uv run pytest -m "not integration" -v
uv run pytest -m integration -v -s
```
