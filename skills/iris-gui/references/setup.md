# Installing & Configuring Iris for External AI Agents

This guide covers adding the `iris-gui` skill and registering the **Iris MCP Server** in **Antigravity**, **Claude Code**, **Cursor**, or any MCP-compatible client.

> Replace `/path/to/iris` below with the actual path to your local Iris repository (or omit `--directory` if you installed globally via `uv tool install`).

---

## 0. One-Command / One-Sentence Install (Fastest)

Run a single command (or simply ask your agent: *"Run `uv run --directory /path/to/iris iris install-agent antigravity` to install Iris"*):

```bash
# Antigravity (installs ~/.gemini/config/skills/iris-gui + merges ~/.gemini/config/mcp_config.json)
uv run --directory /path/to/iris iris install-agent antigravity

# Claude Code / Cursor / All at once
uv run --directory /path/to/iris iris install-agent claude
uv run --directory /path/to/iris iris install-agent cursor
uv run --directory /path/to/iris iris install-agent all

# Android ADB variant (registers separate `iris-android` MCP server)
uv run --directory /path/to/iris iris install-agent antigravity --name iris-android --driver android --adb-port 5038 --no-grounder
```

---

## 1. Manual Skill Installation (Optional)

Copy (or symlink) the `skills/iris-gui/` folder into your agent's skill directory:

| Agent | Global Skill Path | Project-Local Path |
|---|---|---|
| **Antigravity** | `~/.gemini/config/skills/iris-gui/` | `<workspace>/.agents/skills/iris-gui/` |
| **Claude Code** | `~/.claude/skills/iris-gui/` | `<workspace>/.claude/skills/iris-gui/` |
| **Cursor / Codex** | `~/.agents/skills/iris-gui/` | `<workspace>/.agents/skills/iris-gui/` |

PowerShell example (Antigravity global skill):

```powershell
New-Item -ItemType Directory -Force "$HOME\.gemini\config\skills" | Out-Null
Copy-Item -Recurse -Force "/path/to/iris/skills/iris-gui" "$HOME\.gemini\config\skills\iris-gui"
```

---

## 2. Register the Iris MCP Server (Recommended)

### Option A — Claude Code CLI

```bash
# Windows desktop & games (default: DXGI capture + local Grounder if running)
claude mcp add iris -- uv run --no-sync --directory /path/to/iris iris mcp

# Zero-VRAM / no-Grounder mode (great when Claude itself reads screenshots and passes x/y)
claude mcp add iris -- uv run --no-sync --directory /path/to/iris iris mcp --no-grounder

# Android ADB device (add --adb-port 5038 if port 5037 is occupied on Windows)
claude mcp add iris-android -- uv run --no-sync --directory /path/to/iris iris mcp --driver android --adb-port 5038 --no-grounder
```

### Option B — Antigravity (`~/.gemini/config/mcp_config.json`) / Cursor / Claude Desktop

```json
{
  "mcpServers": {
    "iris": {
      "command": "uv",
      "args": [
        "run",
        "--no-sync",
        "--directory",
        "/path/to/iris",
        "iris",
        "mcp",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

- For **Android**, append `"--driver", "android", "--adb-port", "5038"` (and optionally `"--no-grounder"`).
- For **safe preview mode**, append `"--dry-run"`.
- If you want `iris_act` / `iris_see` / `iris_extract` to use a cloud Vision model outside the Iris repo `.env`, add an `"env"` block with `IRIS_VISION_MODEL` and your provider API key (e.g., `GEMINI_API_KEY` or `OPENAI_API_KEY`).

---

## 3. Optional: Global `iris` CLI Install

To run `iris ...` from any directory without `--directory`:

```bash
uv tool install -e /path/to/iris
iris doctor --json
```

---

## 4. Recommended: Local Grounder Server (Pixel-Accurate `target="..."`)

`iris mcp` does **not** auto-start a local Grounder server (keeping the GPU model in a single shared daemon avoids MCP startup timeouts and duplicate VRAM allocation across sessions). Start it once in a separate terminal (or background daemon) before running tasks:

### Option A — MolmoPoint-GUI-8B (Recommended for 4K Desktop & Games)

Requires `uv sync --extra molmo-local` and an NVIDIA GPU. Set `IRIS_MOLMO_MODEL_PATH` in `.env` (or pass `-m <path>`):

```bash
# Optional one-time offline pre-quantization (33 GB FP32 -> 6.6 GB, ~6s startup):
uv run --directory /path/to/iris iris quantize-molmo --model-path "/path/to/MolmoPoint-GUI-8B" --out "/path/to/MolmoPoint-GUI-8B-bnb4"
```

Choose a profile (`-P`) matching your GPU VRAM:

| Profile (`-P`) | Best For | Peak VRAM | RTX 5080 Latency | Command |
|---|---|---:|---:|---|
| **`balanced`** *(default)* | 8–12 GB GPUs, or sharing GPU with games/apps | **~7.3 GB** | ~506 ms | `uv run --directory /path/to/iris iris serve-molmo -P balanced` |
| **`fast`** | 16 GB+ GPUs, single-click workflows (7.3 px center) | ~11.4 GB | **~435 ms** | `uv run --directory /path/to/iris iris serve-molmo -P fast` |
| **`turbo`** | 16 GB+ GPUs, fastest repeated queries on same screen | ~11.4 GB | **~435 ms** cold / **~244 ms** warm | `uv run --directory /path/to/iris iris serve-molmo -P turbo` |
| **`fp8`** *(Linux/WSL2 only)* | Dedicated Linux GPU host, highest precision (6.7 px) | ~10.3 GB | ~476 ms | `uv run --directory /path/to/iris iris serve-molmo -P fp8 --host 0.0.0.0` |

Verify it is ready: `curl http://127.0.0.1:8000/health` (or call `iris_display_info()` and check `grounder_healthy: true`).

### Option B — Lightweight OpenAI-Compatible Grounders (2B–4B / GGUF / Ollama)

For smaller GPUs or existing `llama-server` / `vLLM` / `Ollama` servers, set:
- `IRIS_GROUNDER_KIND=openai`
- `IRIS_GROUNDER_URL=http://127.0.0.1:8080/v1`
- `IRIS_GROUNDER_MODEL=<model-name>`
- `IRIS_GROUNDER_PRESET=holo15 | holo2 | ui_venus | qwen_vl`

Or pass `--grounder-kind openai --grounder-preset holo2 --grounder-url http://127.0.0.1:8080/v1` to `iris mcp` / `iris act`.

---

## 5. Quick Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `adb devices` hangs on Windows | Another process occupies TCP port `5037` | Pass `--adb-port 5038` or set `IRIS_ADB_SERVER_PORT=5038` |
| `MolmoPoint request failed` | Local Grounder server is not running | Either start `iris serve-molmo`, pass `--no-grounder`, or call `iris_click(x=..., y=...)` directly |
| `Vision model required` | `IRIS_VISION_MODEL` / API key not set | Only needed for `iris_act` / `iris_see` / `iris_expect` / `iris_extract`; Tier A tools work without it |
| Clicks ignored on elevated/admin window | Target app runs as Administrator (UIPI) | Run the agent/MCP server in an elevated terminal |
| `HumanInterruptError` | User moved mouse manually or pressed `Esc` | Expected safety abort; confirm with user before resuming |
