# Iris 项目现状总结与下一阶段路线图（Session Handoff）

> 更新时间：2026-12-25
> 仓库路径：`e:\projects\iris`
> 质量门禁：`uv run ruff check .`（0 告警）、`uv run mypy src tests`（69 文件 `--strict` 零错误）、`uv run pytest -m "not integration"`（97/97 通过）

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

### ✅ 已完成：Step 1 & Step 2 & Step 3（Android ADB 优先）
- **Git 基线**：已建立 `main` 分支并遵循 Conventional Commits 规范提交。
- **Step 2（日常使用与外部 Agent 核心体验）**：
  - `dry_run=True` 预演模式（`IrisConfig.dry_run` / `agent.act(..., dry_run=True)` / CLI `--dry-run`），完整跑通 Planner + Grounder + Trace，不注入真实键鼠/触控。
  - `PlannedAction.reflection` + `TraceEvent.reflection`（失败/无变化反思与历史注入）。
  - `HumanInterruptError`：步骤间检测全局 `Esc` 中断与人工动鼠接管（桌面生效，触控设备自动跳过）。
  - 可选点击前 Win32 透明红圈高亮提示（`IRIS_DRIVER__HIGHLIGHT_CLICKS=true`）。
  - `IrisConfig` & CLI 原生支持 `OpenAIVisionGrounder`（`IRIS_GROUNDER_KIND=molmo|openai` / `--grounder-kind` / `--grounder-url` / `--grounder-model` / `--grounder-preset`）。
- **Step 3 优先项：Android ADB Driver (`src/iris/drivers/android.py`)**：
  - 零额外 Python 依赖，完整实现 `Driver` Protocol（`screencap -p` 截图与横竖屏自适应、`input tap` / 长按 / `input swipe` 拖拽与滚动、`input text` ASCII + ADBKeyboard `ADB_INPUT_B64` 中文输入、`input keyevent`/`keycombination` 含 `back`/`home`/`recent`）。
  - 已接入 SDK 与 CLI：`--driver android`、`--adb-serial`、`IRIS_DRIVER_KIND=android`、`iris doctor --driver android`。
- **Step 3：MCP Server 封装 (`src/iris/mcp_server.py`, `iris mcp`)**：
  - 基于 `mcp` 2.x `MCPServer`，暴露 19 个原生 MCP Tool（感知/定位/断言/提取 + 键鼠/长按 `iris_hold_key` + 应用生命周期 `iris_launch_app`/`iris_focus_window`/`iris_process_alive`/`iris_close_app` + 自主闭环 `iris_act`）。
  - 支持 `stdio`（默认）、`streamable-http`、`sse` 三种传输，并无缝支持 `--driver android`、`--grounder-kind openai` 与 `--dry-run`。
- **实测驱动的 QA 与性能升级**：
  - **4K 局部 ROI Diff (`diff.py`)**：在全屏降采样 Diff 基础上叠加点击点周围原生分辨率局部 ROI Diff，彻底修复 4K 屏下小区域变化（如计算器单数字更新）的 `screen_changed=False` 误判。
  - **可配 `IRIS_VISION_THINKING_BUDGET`**：支持直接控制 Gemini Thinking 预算（例如设为 `0` 砍掉 ~71% 思考 Token 损耗与显著降低规划延迟）。
  - **QA 断言语法**：支持 `agent.act(..., expect="...")` / CLI `--expect` / MCP `iris_expect` 与流式链式断言 `result.expect_succeeded()` / `result.expect_changed()`。

- **Step 3：语义经验库（Experience Memory，`src/iris/cache/experience.py`）**：
  - `ExperienceStore` Protocol + `LocalExperienceStore`（JSONL 持久化 + 中英双语词元/Bi-gram 相似度检索 + 按驱动隔离 + 成功次数累计），与 `VisualPatchCache` 组成“高层轨迹 + 底层坐标”双层低成本加速。
  - 已接入 `AsyncAgent.act()`、`Agent`、`IrisConfig.experience_dir`（`IRIS_EXPERIENCE_DIR`）与 CLI `--experience-dir`。

- **Windows 4K 截屏与视觉流水线极致优化（[src/iris/drivers/windows/capture.py](../src/iris/drivers/windows/capture.py)）**：
  - 零外部依赖纯 `ctypes` **DXGI Desktop Duplication** 后端（`IRIS_DRIVER__CAPTURE_BACKEND=auto|dxgi|gdi`，自动回退至持久化线程局部 `mss` GDI）：4K 截屏从 **92.3 ms → 17.6 ms（5.2×）**，且支持硬件加速/独占全屏 DirectX & Vulkan 游戏。
  - `Screenshot` 零拷贝 `_rgb_cache` + OpenCV `INTER_AREA`/`imencode` 加速：4K → 1024px JPEG 从 **59.4 ms → 4.2 ms（14.2×）**，4K ROI Diff 从 **40.1 ms → 4.0 ms（10.1×）**，单步纯本地视觉流水线合计压缩 **6.5×（284 ms → 43 ms）**。

- **文档与 AI Agent 可读性体系**：
  - 根目录新增 [AGENTS.md](../AGENTS.md)（仓库地图、架构不变量、质量门禁与避坑指南）与 [docs/ARCHITECTURE.md](./ARCHITECTURE.md)（分层架构 Mermaid 图、数据流图、7 个正交 Protocol 与扩展指南），全面更新 [README.md](../README.md) 与 [skills/iris-gui/SKILL.md](../skills/iris-gui/SKILL.md)。

### 🥇 下一步优先（Step 3 剩余项）
1. **其余跨平台 `Driver`**：扩展 `MacOSDriver` / `LinuxDriver` 及多显示器 / 单窗口作用域。
