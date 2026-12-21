# Iris 项目现状总结与下一阶段路线图（Session Handoff）

> 更新时间：2026-12-19
> 仓库路径：`e:\projects\iris`
> 质量门禁：`uv run ruff check .`（0 告警）、`uv run mypy src tests`（56 文件 `--strict` 零错误）、`uv run pytest -m "not integration"`（67/67 通过）

---

## 1. 已完成能力总览（含两个会话的合并进展）

### 1.1 核心架构与配置体系 (`src/iris/core/`, `.env.example`)
- **标准内部坐标协议**：统一 `[0.0, 1.0]` 归一化主屏坐标（`NormalizedPoint` / `NormalizedBox`），由 `geometry.py` 与 `Driver` 负责与物理/虚拟桌面像素双向映射。
- **6 个正交 `typing.Protocol`**：`Driver`、`Grounder`、`ActionCache`、`VisionProvider`、`Tracer`、`ConfirmationHook`。
- **Pydantic v2 + `pydantic-settings`**：`IrisConfig(BaseSettings)` 支持 `IRIS_*`、`IRIS_DRIVER__*` 嵌套环境变量与 `.env` 自动加载，已提供 [.env.example](../.env.example) 模板。

### 1.2 Windows 驱动与安全护栏 (`src/iris/drivers/`)
- `WindowsDriver`（主屏）：Per-Monitor DPI v2（已在 **4K 200% DPI** 实测零偏移）、64-bit Win32 `SendInput`（`_win32_types.py`）、`KEYEVENTF_UNICODE` 中文输入 + 剪贴板粘贴、鼠标左上角急停与 UAC 提权检测。
- 真机全链路验收：
  - `tests/integration/test_windows_sandbox.py`：4K 200% DPI 跨进程点击 + 中文 Unicode 输入通过。
  - `tests/integration/test_molmo_live.py`：WSL `MolmoPoint-GUI-8B` 自然语言定位 + `VisualPatchCache` 零模型命中通过。
  - `tests/integration/test_act_live.py`：**双模型 `agent.act()` 多步闭环验收通过**（`google:gemini-3.8-flash` Planner + `MolmoPoint-GUI-8B` Grounder + `WindowsDriver` + `LocalArtifactTracer`，4 步零失误完成输入框点击 → 输入 `Iris2026` → 提交表单 → 识别绿色 `CONFIRMED` 横幅并 `finish`）。

### 1.3 Grounder 生态与极致性能推理 (`src/iris/grounders/`, `src/iris/serving/`, `src/iris/cache/`)
- **原生 MolmoPoint 推理引擎（`iris serve-molmo` + `iris quantize-molmo`）** — 详见 [GROUNDING_SERVING.md](./GROUNDING_SERVING.md) 与 [experiments/grounding_bench/README.md](../experiments/grounding_bench/README.md)：
  - **离线预量化 (`iris quantize-molmo`)**：磁盘体积 **33 GB → 6.59 GB (5×)**，加载耗时 **35.4 s → 6.16 s (5.7×)**，17 目标基准 **17/17 (100%)** 零掉点。
  - **三档推理模式**：
    1. **低显存默认模式（Mode ①）**：`bf16` + `float32_attention=False` + `max_crops=6` + 融合 Emb/LM-Head + 早停 → **~506 ms**，峰值显存 **7.34 GB**（比基线 1744 ms 提速 **3.4×**，显存降近一半）。
    2. **16GB+ DualPath Turbo（Mode ②，Windows/Linux 原生免 Triton）**：`--dual-path-int4`（`bnb4` prefill + PyTorch TinyGEMM INT4 decode）+ 启动自动 CUDA 预热（消除首请求 8–12s JIT 冷启动毛刺）→ **~435 ms 冷启**；加 `--kv-prefix-cache` 同屏复用 KV 前缀 → **~242–268 ms 热推理（提速 7×）**。
    3. **Linux/WSL2 进阶托管（Mode ③）**：`--compile` + 可选 `--quant-backend torchao-fp8`（6.7 px 最高精度，~476 ms）。
- **轻量级通用 Grounder (`OpenAIVisionGrounder`)**：[src/iris/grounders/openai_vision.py](../src/iris/grounders/openai_vision.py)，支持 `llama-server` (GGUF) / `vLLM` / `Ollama`，内置 `holo15`、`holo2`、`ui_venus`、`qwen_vl` 预设与多种坐标格式解析（基准对比证实 `MolmoPoint-8B` 17/17 远高于 `Holo1.5-3B` 11/17）。
- **4K 二阶段精定位与视觉缓存**：`ZoomInGrounder` + OpenCV `VisualPatchCache` / `CachingGrounder`。

### 1.4 视觉规划、有状态 Agent、同步门面与外部 Agent 接口
- `PydanticAIVisionProvider`（`see` / `extract` / `plan_step` / `verify_step`）+ 毫秒级像素变化预检（`compare_screenshots`）。
- `AsyncPrimitives` + `AsyncAgent`（`SlidingWindowMemory` 完整文字轨迹 + 滑动窗口截图，双模型 `Observe -> Plan -> Ground -> Act -> Diff & Verify` 闭环）。
- 同步门面（`Iris` / `Agent` / `iris.click / see / extract / expect / wait_for / act`）+ Typer CLI（含 `serve-molmo` / `quantize-molmo` / `trace list` / `trace view`）+ 外部 Agent Skill（`skills/iris-gui/SKILL.md`）。
- **Google Material Design 3 Trace Viewer (`src/iris/trace/`)**：
  - 每次运行自动产出 IDE 可直接预览的 **`summary.md`** 与 100% 离线零 CDN 的 **`report.html`**（Light/Dark 模式、5 卡片 KPI 面板、分阶段耗时条、Token/Thoughts 占比、Planner↔Grounder 偏差测量仪、交互式 Before/After 幕布对比滑块）。
  - Playwright 风格本地服务器（`uv run iris trace view`，默认端口 `9323`）：支持顶栏多 Run 实时切换与快速预览。

---

## 2. 下一步清晰行动计划

### 🥇 Step 1（立即可做）：完成首次 Git Commit + 导出 6.6GB 预量化 Molmo 权重 + 跑通真机双模型 `act()`
1. **固化基线**：当前仓库还没有首次提交（`git status` 全为未跟踪文件），建议先把现有全部里程碑代码与测试做一次干净的 `git commit`（注意 `.env` 已在 `.gitignore` 中排除）。
2. **导出预量化权重**（如本地尚未导出到 NTFS 盘）：
   ```bash
   uv run iris quantize-molmo --model-path "\\wsl.localhost\Ubuntu-24.04\home\rqliu\models\MolmoPoint-GUI-8B" --out "E:\models\MolmoPoint-GUI-8B-bnb4"
   ```
3. **配置 `.env` 并跑通真机 `agent.act()` 多步闭环**：复制 `.env.example` 为 `.env`，填入 `GEMINI_API_KEY`（或 `OPENAI_API_KEY`）与 `IRIS_MOLMO_MODEL_PATH`，启动 `uv run iris serve-molmo --no-cpu-offload --dual-path-int4`，编写并跑通多步桌面任务集成测试（例如在可控沙盒或记事本中全自动完成“定位 → 输入中文 → 点击提交 → 视觉断言成功”），审查 Trace 标注图。

### 🥈 Step 2：补齐面向日常使用与外部 Agent 的核心体验
1. **吸收 Skydive / Freefall 实用特性**：
   - `dry_run=True` 预演模式（完整执行 Planner + Grounder + Trace，不注入真实键鼠）。
   - 步骤间检测**人工动鼠接管 / 全局 `Esc` 中断**。
   - `PlannedAction` 增加 `reflection` 字段（反思上一步为什么没生效，减少多步卡死）。
   - 可选点击前透明屏幕红圈高亮提示（Win32 Overlay）。
2. **让 `IrisConfig` / CLI 原生支持 `OpenAIVisionGrounder`**：目前 `OpenAIVisionGrounder` 已可通过 Python SDK 使用，可补充 `IRIS_GROUNDER_KIND=molmo|openai` 配置项让 CLI 也能一键切换轻量化 GGUF/Ollama Grounder。

### 🥉 Step 3：生态扩展（MCP Server & 跨平台）
1. **MCP Server 封装**：把无状态原语（`screenshot` / `ground` / `click` / `type_text` / `press` / `see` / `extract`）封装为标准 MCP Server（`mcp` 已在环境依赖中），让 Claude Code / Antigravity 直接以原生 Tool 形式调用 Iris。
2. **语义经验库（Experience Memory）**：沉淀成功任务的规划轨迹，与 `VisualPatchCache` 组成“高层路径 + 底层坐标”双层低成本加速。
3. **跨平台 `Driver`**：扩展 `MacOSDriver` / `LinuxDriver` 及多显示器 / 单窗口作用域。
