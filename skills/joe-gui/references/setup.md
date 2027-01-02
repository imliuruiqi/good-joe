# Installing & Configuring Joe for External AI Agents

This guide covers adding the `joe-gui` skill and registering the **Joe MCP Server** in **Antigravity**, **Claude Code**, **Cursor**, or any MCP-compatible client.

> Replace `/path/to/good-joe` below with the actual path to your local Joe repository (or omit `--directory` if you installed globally via `uv tool install`).

---

## 0. One-Command / One-Sentence Install (Fastest)

Run a single command (or simply ask your agent: *"Run `uv run --directory /path/to/good-joe joe install-agent antigravity` to install Joe"*):

```bash
# Antigravity (installs joe-gui & joe-sdk skills + merges ~/.gemini/config/mcp_config.json)
uv run --directory /path/to/good-joe joe install-agent antigravity

# Claude Code / Cursor / All at once
uv run --directory /path/to/good-joe joe install-agent claude
uv run --directory /path/to/good-joe joe install-agent cursor
uv run --directory /path/to/good-joe joe install-agent all

# Android ADB variant (registers separate `joe-android` MCP server)
uv run --directory /path/to/good-joe joe install-agent antigravity --name joe-android --driver android --adb-port 5038
```

---

## 1. Manual Skill Installation (Optional)

Copy (or symlink) the `skills/joe-gui/` folder into your agent's skill directory:

| Agent | Global Skill Path | Project-Local Path |
|---|---|---|
| **Antigravity** | `~/.gemini/config/skills/joe-gui/` | `<workspace>/.agents/skills/joe-gui/` |
| **Claude Code** | `~/.claude/skills/joe-gui/` | `<workspace>/.claude/skills/joe-gui/` |
| **Cursor / Codex** | `~/.agents/skills/joe-gui/` | `<workspace>/.agents/skills/joe-gui/` |

PowerShell example (Antigravity global skill):

```powershell
New-Item -ItemType Directory -Force "$HOME\.gemini\config\skills" | Out-Null
Copy-Item -Recurse -Force "/path/to/good-joe/skills/joe-gui" "$HOME\.gemini\config\skills\joe-gui"
```

---

## 2. Register the Joe MCP Server (Recommended)

### Option A — Claude Code CLI

```bash
# Windows/Linux desktop & games (default: uses dedicated MolmoPoint Grounder)
claude mcp add joe -- uv run --no-sync --directory /path/to/good-joe joe mcp

# Android ADB device (add --adb-port 5038 if port 5037 is occupied on Windows)
claude mcp add joe-android -- uv run --no-sync --directory /path/to/good-joe joe mcp --driver android --adb-port 5038

# Fallback only (no GPU grounder; lower click precision on dense UIs)
claude mcp add joe -- uv run --no-sync --directory /path/to/good-joe joe mcp --no-grounder
```

### Option B — Antigravity (`~/.gemini/config/mcp_config.json`) / Cursor / Claude Desktop

```json
{
  "mcpServers": {
    "joe": {
      "command": "uv",
      "args": [
        "run",
        "--no-sync",
        "--directory",
        "/path/to/good-joe",
        "joe",
        "mcp",
        "--transport",
        "stdio"
      ]
    }
  }
}
```

- For **Android**, append `"--driver", "android", "--adb-port", "5038"`.
- For **safe preview mode**, append `"--dry-run"`.
- For **CPU-only fallback** without a GPU grounder, append `"--no-grounder"` (lower click reliability on dense UIs).
- If you want `joe_act` / `joe_see` / `joe_extract` to use a cloud Vision model outside the Joe repo `.env`, add an `"env"` block with `JOE_VISION_MODEL` and your provider API key (e.g., `GEMINI_API_KEY` or `OPENAI_API_KEY`).

---

## 3. Optional: Global `joe` CLI Install

To run `joe ...` from any directory without `--directory`:

```bash
uv tool install -e /path/to/good-joe
joe doctor --json
```

---

## 4. Dedicated Grounder Server (Recommended Default)

UI tasks are usually single-path — a single missed click from a general VLM can fail the entire task. Hosting `MolmoPoint-GUI-8B` (locally or on a shared LAN GPU box via `--host 0.0.0.0`) is Joe's recommended default.

`joe mcp` does **not** auto-start the Grounder server (keeping the GPU model in a single shared HTTP daemon avoids MCP startup timeouts and duplicate VRAM allocation across sessions). Start it once in a separate terminal or background service:

### Option A — MolmoPoint-GUI-8B (Default & Highest Precision)

Requires `uv sync --extra molmo-local` and an NVIDIA GPU. Set `JOE_MOLMO_MODEL_PATH` in `.env` (or pass `-m <path>`):

```bash
# One-time offline pre-quantization (33 GB FP32 -> 6.6 GB, ~6 s startup):
uv run --directory /path/to/good-joe joe quantize-molmo --model-path "/path/to/MolmoPoint-GUI-8B" --out "/path/to/MolmoPoint-GUI-8B-bnb4"
```

Choose a profile (`-P`) matching your GPU VRAM:

| Profile (`-P`) | Best For | Peak VRAM | RTX 5080 Latency | Command |
|---|---|---:|---:|---|
| **`turbo`** *(default)* | 16 GB+ GPUs, fastest repeated queries on same screen | ~11.4 GB | **~435 ms** cold / **~244 ms** warm | `uv run --directory /path/to/good-joe joe serve-molmo -P turbo` |
| **`fast`** | 16 GB+ GPUs, single-click workflows (7.3 px center) | ~11.4 GB | **~435 ms** | `uv run --directory /path/to/good-joe joe serve-molmo -P fast` |
| **`balanced`** | 8–12 GB GPUs, or sharing GPU with games/apps | **~7.3 GB** | ~506 ms | `uv run --directory /path/to/good-joe joe serve-molmo -P balanced` |
| **`fp8`** *(Linux/WSL2 only)* | Dedicated Linux GPU host, highest precision (6.7 px) | ~10.3 GB | ~476 ms | `uv run --directory /path/to/good-joe joe serve-molmo -P fp8 --host 0.0.0.0` |

Verify it is ready: `curl http://127.0.0.1:8000/health` (or call `joe_display_info()` and check `grounder_healthy: true`).

### Option B — Lightweight OpenAI-Compatible Grounders (Constrained-Hardware Fallback)

When an 8B GPU host is unavailable, connect to `llama-server` (GGUF), `vLLM`, or `Ollama` via:
- `JOE_GROUNDER_KIND=openai`
- `JOE_OPENAI_GROUNDER_URL=http://127.0.0.1:8080/v1`
- `JOE_OPENAI_GROUNDER_MODEL=<model-name>`
- `JOE_OPENAI_GROUNDER_PRESET=holo15 | holo2 | ui_venus | qwen_vl`

Or pass `--grounder-kind openai --grounder-preset holo2 --grounder-url http://127.0.0.1:8080/v1` to `joe mcp` / `joe act`.

---

## 5. Quick Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `adb devices` hangs on Windows | Another process occupies TCP port `5037` | Pass `--adb-port 5038` or set `JOE_ADB_SERVER_PORT=5038` |
| `MolmoPoint request failed` | Local Grounder server is not running | Either start `joe serve-molmo`, pass `--no-grounder`, or call `joe_click(x=..., y=...)` directly |
| `Vision model required` | `JOE_VISION_MODEL` / API key not set | Only needed for `joe_act` / `joe_see` / `joe_expect` / `joe_extract`; Tier A tools work without it |
| Clicks ignored on elevated/admin window | Target app runs as Administrator (UIPI) | Run the agent/MCP server in an elevated terminal |
| `HumanInterruptError` | User moved mouse manually or pressed `Esc` | Expected safety abort; confirm with user before resuming |
