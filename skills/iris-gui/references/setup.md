# Installing & Configuring Iris for External AI Agents

This guide covers adding the `iris-gui` skill and registering the **Iris MCP Server** in **Antigravity**, **Claude Code**, **Cursor**, or any MCP-compatible client.

> Replace `E:/projects/iris` below with the actual path to your local Iris repository.

---

## 1. Install the `iris-gui` Skill

Copy (or symlink) the `skills/iris-gui/` folder into your agent's skill directory:

| Agent | Global Skill Path | Project-Local Path |
|---|---|---|
| **Antigravity** | `~/.gemini/antigravity/skills/iris-gui/` | `<workspace>/.agents/skills/iris-gui/` |
| **Claude Code** | `~/.claude/skills/iris-gui/` | `<workspace>/.claude/skills/iris-gui/` |
| **Cursor / Codex** | `~/.agents/skills/iris-gui/` | `<workspace>/.agents/skills/iris-gui/` |

PowerShell example (Antigravity global skill):

```powershell
New-Item -ItemType Directory -Force "$HOME\.gemini\antigravity\skills" | Out-Null
Copy-Item -Recurse -Force "E:\projects\iris\skills\iris-gui" "$HOME\.gemini\antigravity\skills\iris-gui"
```

---

## 2. Register the Iris MCP Server (Recommended)

### Option A — Claude Code CLI

```bash
# Windows desktop & games (default: DXGI capture + local Grounder if running)
claude mcp add iris -- uv run --directory E:/projects/iris iris mcp

# Zero-VRAM / no-Grounder mode (great when Claude itself reads screenshots and passes x/y)
claude mcp add iris -- uv run --directory E:/projects/iris iris mcp --no-grounder

# Android ADB device (add --adb-port 5038 if port 5037 is occupied on Windows)
claude mcp add iris-android -- uv run --directory E:/projects/iris iris mcp --driver android --adb-port 5038 --no-grounder
```

### Option B — Antigravity / Cursor / Claude Desktop (`mcp_config.json`)

```json
{
  "mcpServers": {
    "iris": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "E:/projects/iris",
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
uv tool install -e E:/projects/iris
iris doctor --json
```

---

## 4. Optional: Local Grounder Server (Pixel-Accurate `target="..."`)

If you want pixel-accurate local grounding (`iris_ground` and natural-language `target="..."` in `iris_click`), start a local Grounder in a separate terminal:

- **MolmoPoint-GUI-8B** (requires `uv sync --extra molmo-local` and an 8–16 GB NVIDIA GPU):
  ```bash
  uv run --directory E:/projects/iris iris serve-molmo -m "E:\models\MolmoPoint-GUI-8B-bnb4"
  ```
- **Lightweight OpenAI-compatible Grounder** (Holo1.5 / Holo2 / UI-Venus / Qwen-VL on `llama-server` or Ollama):
  Set `IRIS_GROUNDER_KIND=openai`, `IRIS_GROUNDER_URL=http://127.0.0.1:8080/v1`, `IRIS_GROUNDER_MODEL=...`.

---

## 5. Quick Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `adb devices` hangs on Windows | Another process occupies TCP port `5037` | Pass `--adb-port 5038` or set `IRIS_ADB_SERVER_PORT=5038` |
| `MolmoPoint request failed` | Local Grounder server is not running | Either start `iris serve-molmo`, pass `--no-grounder`, or call `iris_click(x=..., y=...)` directly |
| `Vision model required` | `IRIS_VISION_MODEL` / API key not set | Only needed for `iris_act` / `iris_see` / `iris_expect` / `iris_extract`; Tier A tools work without it |
| Clicks ignored on elevated/admin window | Target app runs as Administrator (UIPI) | Run the agent/MCP server in an elevated terminal |
| `HumanInterruptError` | User moved mouse manually or pressed `Esc` | Expected safety abort; confirm with user before resuming |
