# 竞品与架构调研：Iris vs. TryCua (`trycua/cua`)

> **调研日期**：2026-12-21  
> **对比基线**：Iris 本地代码（`src/iris/` v0.1.0，WindowsDriver + MolmoPoint 本地推理 + 双模型 `act()`） vs. TryCua 2026 年公开架构（`Cua Driver` / `Cua SDK` / `Lume` / `Cua Bench`）  
> **文档目的**：沉淀两者的产品定义差异、底层操作系统操控原理对比，以及对 Iris 后续演进（[ROADMAP.md](../ROADMAP.md)）可落地的借鉴与边界判断。

---

## 1. TL;DR：核心定义一样吗？

**不一样。两者核心交集很大，但在生态中所处的层级与“物种”不同，甚至具备上下游互补性：**

* **TryCua（`trycua/cua`）= Computer-Use Agent 的“云/虚拟化运行时基础设施底座”**（业界常类比为 *Docker / Kubernetes for Desktop Agents*）
  * **核心问题**：如何让任意 AI Agent 安全、并发、不打扰宿主机地操作一整台跨平台电脑。
  * **重心**：隔离沙盒（Lume VM / Docker / QEMU / Cua Cloud）、后台无打扰驱动（`Cua Driver`）、统一评测基准与数据飞轮（`Cua Bench`）、MCP 原生接入。
* **Iris = 面向开发者与本机的“纯视觉 GUI 自动化框架 + 极致本地 Grounding 引擎”**（更接近 *桌面端的 Playwright + Stagehand*）
  * **核心问题**：如何在**零 DOM / 零 A11y 依赖**的前提下，以极低延迟、极低成本、强类型工程体验，在真实高分屏桌面（如 4K 200% DPI Windows）上完成精准定位、操作、视觉断言与结构化提取。
  * **重心**：Playwright 风格语义原语（`click`/`see`/`extract(schema)`/`expect`/`wait_for`/`act`）、极致本地视觉推理栈（[GROUNDING_SERVING.md](../GROUNDING_SERVING.md)）、视觉缓存与像素 Diff 降本、离线可视化 Trace 调试。

---

## 2. 全维度架构与能力对比

| 维度 | TryCua (`trycua/cua`) | Iris (`e:\projects\iris`) | 差异与各自优势区 |
| :--- | :--- | :--- | :--- |
| **核心定位** | Computer-Use 基础设施（沙盒 VM + 后台驱动 + SDK + 评测平台） | 纯视觉 AI-Native GUI 自动化框架（Developer SDK + CLI/Skill + 本地 Grounding 引擎） | Cua 偏 **Infra / 平台**；Iris 偏 **视觉引擎 / 开发者工具** |
| **运行隔离与环境** | **强项**：`Lume`（Apple Silicon 近原生 VM）、Docker/QEMU 沙盒、`Cua Cloud`、`Cua Spaces` | **本机直连（Local-first）**：直接驱动宿主主屏，配左上角急停、UAC 预检与 `ConfirmationHook` | Cua 解决多开与强隔离；Iris 解决零虚拟化开销的本机即用 |
| **底层操控驱动** | **Cua Driver**：进程/窗口级后台操作，尽量不抢物理鼠键与焦点 | [WindowsDriver](../../src/iris/drivers/windows.py)：前台 Win32 `SendInput` + Per-Monitor DPI v2 + 原生中文 Unicode/剪贴板粘贴 | Cua 强在人机共存；Iris 强在 Windows 4K DPI 精度、中文输入与全软件兼容性 |
| **感知与定位路线** | **A11y Tree 优先 + 视觉兜底**（强调 *Computer-Use 2.0*：Shell/API + 控件树 + 视觉混用） | **纯视觉优先（Pure-Vision）**：统一 `[0.0, 1.0]` 归一化坐标 + 双模型分离（`VisionProvider` + `Grounder`） | Cua 遇标准原生应用更快；Iris 通吃 Canvas、游戏、自绘软件、远程桌面与暗色密集 IDE |
| **双模型组合与推理** | 支持 `grounder+planner` 复合字符串（如 `GTA1-7B+gpt-4o`），偏上层路由封装 | **强项**：自研本地 MolmoPoint 推理优化（离线 4-bit 预量化、DualPath INT4 免 Triton、KV-Prefix Cache 达 244 ms）+ `ZoomInGrounder` | Iris 在**本地视觉定位的精度、显存与延迟压榨**上远比 Cua 深入 |
| **低成本执行策略** | `only_n_most_recent_images`、`PromptCachingCallback`、`BudgetManagerCallback` | **强项**：OpenCV `VisualPatchCache` 零模型命中（失效自动清除）+ 毫秒级像素 Diff 预检跳过 VLM 验证 + `SlidingWindowMemory` | 两者互补：Iris 强在**视觉执行层省钱**，Cua 强在**LLM 对话层省钱与预算治理** |
| **开发者原语与类型** | 以 `Computer` 底层输入 + `ComputerAgent` 自主循环为主 | **强项**：`click`/`see`/`extract(schema)`/`expect`/`wait_for`/`act` 完整语义原语，6 个正交 `Protocol`（[protocols.py](../../src/iris/core/protocols.py)），`mypy --strict` | Iris 非常适合“确定性脚本 + 局部 AI 视觉”混合编程和 UI 自动化测试 |
| **可观测性与评测** | 生命周期 Callbacks（`TrajectorySaver`/`OtelCallback`）+ **`cua-bench`**（端到端任务评测 + 确定性验证 + 轨迹导出） | **强项（单次调试）**：离线 MD3 HTML Trace Viewer（`iris trace view`、Planner↔Grounder 偏差测距、幕布对比、Callsite 源码追踪）+ 本地 17 目标 Grounding 精度基准 | Iris 的**单次排障可视化**更优；Cua 的**端到端评测与数据飞轮**更成体系 |
| **外部 Agent 生态** | **MCP-Native**（直接接入 Claude Code / Cursor），提供 Python / TS / Rust 多语言 SDK | 已有 Typer CLI + Agent Skill（[SKILL.md](../../skills/iris-gui/SKILL.md)），MCP Server 位于路线图 Step 3 | Cua 通过 MCP 更早打通外部 Agent 生态 |

---

## 3. 底层机制拆解：双方如何操作电脑？

### 3.1 Iris 当前操控原理（前台全屏 + 纯视觉 + `SendInput`）

核心代码位于 [src/iris/drivers/windows.py](../../src/iris/drivers/windows.py)、[src/iris/drivers/_win32_types.py](../../src/iris/drivers/_win32_types.py) 与 [src/iris/core/geometry.py](../../src/iris/core/geometry.py)：

1. **“怎么看”屏幕（全屏物理像素截图）**
   * 启动时调用 `SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)`，保证高分屏缩放（如 4K 200% DPI）下截图坐标与物理像素 1:1 映射。
   * 通过 `mss` 截取**主显示器整屏**并转为 RGB `Screenshot`，**完全不读取 UIA / MSAA / DOM**。
   * 视觉定位输出统一 `[0.0, 1.0]` 归一化坐标，经 `normalized_to_display_pixel` → `pixel_to_win32_absolute` 映射至虚拟桌面 `[0, 65535]` 绝对坐标系。
2. **“怎么动”鼠键（64 位原生 Win32 `SendInput`）**
   * **鼠标**：使用 `MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK` 移动真实物理光标，再发 `LEFTDOWN/UP`、`WHEEL/HWHEEL` 或分段线性插值 `drag`。
   * **快捷键**：解析为 Win32 虚拟键码（VK，带 `KEYEVENTF_EXTENDEDKEY`），按顺序按下、逆序抬起。
   * **Unicode / 中文输入**：默认用 `KEYEVENTF_UNICODE` 逐 UTF-16 码元注入（不依赖当前输入法状态）；开启 `paste=True` 时暂存旧剪贴板 → 写入 UTF-16-LE → 发送 `Ctrl+V` → 还原原剪贴板。
3. **安全护栏**
   * 每次执行前用 `GetCursorPos` 校验左上角 Fail-Safe 急停；
   * 用 `WindowFromPoint` + `OpenProcessToken` 预检目标窗口是否处于 UAC 管理员提权状态，避免被 UIPI 静默吞掉输入。

### 3.2 TryCua 当前操控原理（`Cua Driver` 后台窗口驱动 + VM 沙盒）

> **架构演进备注**：TryCua 早期曾在 VM 内使用 `cua-computer` / `cua-computer-server`（类似传统的全屏截屏 + 全局输入模拟），目前官方已逐步废弃这些旧包，主力转向 **Cua Driver** + **Cua SDK** + 沙盒虚拟化。

`Cua Driver` 的核心设计目标是**后台无打扰执行（不移动用户真实鼠标、不抬起后台窗口、不抢占焦点）**：

1. **目标粒度：绑定 `PID` + `Window ID`**
   * 不针对整屏盲操，而是定位到具体进程与窗口句柄。
2. **“怎么看”屏幕（无障碍树为主 + 后台窗口截屏为辅）**
   * **结构化第一通道**：读取系统原生无障碍树——Windows **UI Automation (UIA/MSAA)**、macOS **Accessibility**、Linux **AT-SPI 2**，直接获取按钮、输入框的语义角色、文本与边界。
   * **窗口级后台截屏（不切前台也能截）**：
     * **Windows**：默认使用 **`PrintWindow` + GDI** 截取后台窗口；当 UWP / WinUI / DirectComposition 窗口返回黑帧时，自动切换至 **`Windows.Graphics.Capture (WGC)`**。
     * **macOS**：优先使用 **`ScreenCaptureKit`**（macOS 15+）与 SkyLight/CoreGraphics 按窗口采集。
   * 仅当无障碍树缺失（Canvas、游戏、自定义绘制界面）或需要视觉核对时，才退回像素坐标操作。
3. **“怎么动”鼠键（分 OS 多级路由，尽量不动物理光标）**
   * **macOS**：调用 Apple 私有框架 `SkyLight` 的 **`SLEventPostToPid`**，将事件直接注入目标进程的 WindowServer 通道——不移动物理鼠标、不切换 Space，并在视觉上绘制透明合成光标提示 Agent 意图。
   * **Windows（多级降级路由）**：由于 Windows 存在 Win32 / WPF / WinUI / UWP / Electron 等高度割裂的 UI 框架，按优先级路由：
     1. 优先走 **UIA 语义调用**（`Invoke` / `SetValue`，无需模拟鼠标）；
     2. 其次向窗口句柄 `HWND` 投递后台窗口消息 **`PostMessage`**；
     3. 仅当应用屏蔽后台消息（常见于 Electron / Chromium / 自绘程序 / 游戏）时，最终降级回 **`SendInput`**。
   * **Linux**：`AT-SPI 2` + `XTEST`（X11/XWayland）。
4. **沙盒隔离模式（Lume / Docker / QEMU）**
   * 在 Apple Silicon 上通过 **Lume**（基于 `Virtualization.framework`）或 Docker/QEMU 启动独立轻量虚拟机，Agent 独占虚拟机完整桌面，与宿主机彻底物理隔离。

### 3.3 两种操控路线的本质权衡

| 对比维度 | Iris（`mss` + 纯视觉 + `SendInput`） | Cua Driver（窗口捕获 + A11y + 后台注入） |
| :--- | :--- | :--- |
| **人机能否同时使用电脑** | 不能（会移动物理光标、抢夺前台焦点） | 大部分场景可以（后台静默执行） |
| **跨软件兼容性** | **极高**（Win32/Electron/Canvas/游戏/远程桌面通吃） | **依赖应用规范**（UIA 残缺或屏蔽 `PostMessage` 的应用仍需降级回 `SendInput`） |
| **工程与维护成本** | **低**（标准公开 Win32 API，代码不足 600 行） | **高**（macOS 依赖私有 SPI 有升级失效风险；Windows 需长期适配多套 UI 框架） |
| **操作被遮挡/后台窗口** | 不支持（目标必须可见） | 支持（`PrintWindow`/WGC + UIA/`PostMessage`） |

---

## 4. 值得 Iris 借鉴与学习的清单

按投入产出比与对 Iris 定位的契合度分为三层：

### P0：高价值、与 Iris 架构高度契合（优先落地）

1. **GUI + 工具/Shell 混编（借鉴 Computer-Use 2.0）**
   * **现状**：[types.py](../../src/iris/core/types.py) 中 `PlannedActionKind` 仅包含纯 GUI 动作。
   * **改进**：Iris 底层已使用 `pydantic-ai`，天然支持强类型 Tool Calling。建议允许 `AsyncAgent.act()` 注册自定义 Python 工具（或内置轻量工具如剪贴板读写、应用启停、文件检查），让 Planner 自主决定“何时点界面，何时直接调代码”，兼顾速度与可靠性。
2. **可组合 Lifecycle Hooks + 预算熔断 + Prompt Caching 友好化**
   * **借鉴点**：TryCua 的 `BudgetManagerCallback` / `PromptCachingCallback` / `SecurityCheckCallback` / `OtelCallback`。
   * **改进**：
     * 基于 Iris 已精确采集的 `TokenUsage`（含 `thoughts_tokens` / `image_tokens`），增加 `max_tokens` / `max_cost_usd` 预算熔断护栏；
     * 优化 [pydantic_ai.py](../../src/iris/vision/pydantic_ai.py) 的 `plan_step` 消息构造：目前每步把 `history` 拼进单条 User Prompt，会破坏模型侧前缀缓存；可演进为**稳定 System Prefix + 追加式多轮消息（仅在滑窗内保留最近 N 张截图）**，显著降低长任务成本与首字延迟。
3. **拉高 MCP Server 优先级 + 吸取安全教训**
   * **生态**：将 Iris 无状态原语（`screenshot` / `ground` / `click` / `type_text` / `press` / `see` / `extract`）尽早封装为标准 MCP Server，直接成为 Claude Code / Cursor / Antigravity 的高速本地视觉执行后端。
   * **安全**：TryCua 早期 `cua-computer-server`（`< 0.3.42`）曾爆出未鉴权远程代码执行漏洞（**CVE-2026-86121**）。Iris 的 `iris serve-molmo`（当指定 `--host 0.0.0.0`）以及未来的远程 Driver / HTTP MCP Server，凡监听非 `127.0.0.1` 地址时，应默认强制启用 Bearer Token 鉴权或显式危险开关。
4. **简洁的复合模型配置语法（`grounder+planner`）**
   * 借鉴 TryCua `model="grounder+planner"` 的直观配置方式，结合 [ROADMAP.md](../ROADMAP.md) Step 2 的 `IRIS_GROUNDER_KIND` 需求，让 CLI 与配置层一键组合本地 Molmo / GGUF Grounder 与任意云端 Planner。

### P1：中期演进方向

5. **渐进式缓解“抢鼠键/全屏干扰”，不硬磕全套 `PostMessage`**
   * **阶段 1（前台人机协同）**：落地 [ROADMAP.md](../ROADMAP.md) Step 2 的**人工动鼠检测自动暂停让权 + `Esc` 全局中断 + 点击前透明红圈高亮**。
   * **阶段 2（窗口作用域）**：在 `Driver` 层支持**单窗口模式**（基于 WGC / 窗口矩形裁剪与相对坐标映射），屏蔽桌面其他窗口干扰，同时提高小图标分辨率。
   * **阶段 3（可选 A11y 辅助，而非替代）**：对长文本/密集表格场景，可提供可选的 Windows UIA 只读文本摘要作为 `VisionProvider` 的廉价辅助上下文，同时保留纯视觉 Grounder 作为兜底与主力。
6. **从 Grounding 基准升级为“端到端任务评测 + 确定性验收”（借鉴 `cua-bench`）**
   * 在现有 `experiments/grounding_bench/`（17 目标像素精度基准）之外，补充 10–20 个本地多步桌面任务 + **确定性状态验收器**（校验文件产出、应用状态、剪贴板结果，而不是仅靠 VLM 自评）。
   * 标准化导出成功轨迹，直接为路线图中的**语义经验库（Experience Memory）**提供高质量数据来源。

### P2：明确“不要学”的边界（防止定位漂移）

* **不要重造 VM / 云沙盒基础设施（Lume / QEMU / Cua Cloud）**：
  虚拟化镜像维护、显卡直通与云算力托管是极重的基建赛道。Iris 的 `Driver` 已通过严格 `Protocol` 解耦（[protocols.py](../../src/iris/core/protocols.py)），未来若有强隔离或并发多开需求，只需实现一个 `CuaSandboxDriver` 或 `DockerVncDriver` **直接对接 TryCua 沙盒或容器即可**，让 Iris 继续保持轻盈、聚焦在“开发者语义原语 + 极致本地视觉引擎 + 一流 Trace 体验”的核心护城河上。

---

## 5. 相关代码与参考资料

* **Iris 内部参考**
  * 核心协议与数据结构：[src/iris/core/protocols.py](../../src/iris/core/protocols.py)、[src/iris/core/types.py](../../src/iris/core/types.py)、[src/iris/core/geometry.py](../../src/iris/core/geometry.py)
  * Windows 底层驱动：[src/iris/drivers/windows.py](../../src/iris/drivers/windows.py)、[src/iris/drivers/_win32_types.py](../../src/iris/drivers/_win32_types.py)
  * 执行引擎与视觉规划：[src/iris/engine/primitives.py](../../src/iris/engine/primitives.py)、[src/iris/engine/agent.py](../../src/iris/engine/agent.py)、[src/iris/vision/pydantic_ai.py](../../src/iris/vision/pydantic_ai.py)
  * 项目路线图与本地推理文档：[docs/ROADMAP.md](../ROADMAP.md)、[docs/GROUNDING_SERVING.md](../GROUNDING_SERVING.md)
* **外部参考**
  * TryCua 仓库与文档：`https://github.com/trycua/cua`、`https://cua.ai/docs`
  * 安全参考：CVE-2026-86121（早期 `cua-computer-server` 未鉴权 RCE 教训）
