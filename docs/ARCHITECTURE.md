# Joe Architecture Guide

Joe is designed as a **Local-First Visual Hand-Eye & Non-DOM QA Engine**: it separates high-level semantic planning from low-level visual coordinate grounding, OS/mobile/RDP execution, and isolated VM lifecycle control through 8 orthogonal `typing.Protocol` interfaces.

---

## 1. Layered Architecture

```mermaid
flowchart TB
    subgraph Entrypoints["Entrypoints (Humans & External AI Agents)"]
        SDK["Python SDK (Joe / Agent / AsyncAgent)"]
        CLI["Typer CLI (joe ...)"]
        MCP["MCP v2 Server (26 native tools)"]
    end

    subgraph Engine["Execution Engine (src/joe/engine/)"]
        Agent["AsyncAgent (Observe -> Plan -> Ground -> Act -> Verify)"]
        Prims["AsyncPrimitives (dry_run, Drift Guard, ROI Diff)"]
        Mem["SlidingWindowMemory"]
    end

    subgraph Intelligence["AI & 2-Tier Acceleration"]
        Vision["VisionProvider (pydantic-ai: Gemini / OpenAI / Anthropic)"]
        Exp["ExperienceStore (LocalExperienceStore: high-level trajectories)"]
        Grounder["Grounder (MolmoPoint-8B / OpenAIVision / ZoomIn)"]
        VCache["ActionCache (VisualPatchCache: OpenCV local coords)"]
    end

    subgraph Platform["Drivers & Observability"]
        Win["WindowsDriver (DXGI / GDI + SendInput + DPI v2)"]
        Lin["LinuxDriver (X11 / Wayland)"]
        Rdp["RDPDriver (Agentless TLS+NLA + UTF-16LE Unicode)"]
        Rem["RemoteWorkerDriver (joe worker HTTP)"]
        And["AndroidDriver (ADB screencap + tap/swipe + ADBKeyboard)"]
        Mach["MachineProvider (Hyper-V / VirtualBox + MachinePool)"]
        Proc["Process/Window Lifecycle (launch_app, focus_window, close_process)"]
        Trace["Tracer (Offline Material Design 3 HTML + Markdown Viewer)"]
    end

    SDK --> Agent & Prims & Mach
    CLI --> SDK
    MCP --> Prims & Agent & Proc & Mach
    Agent --> Prims & Mem & Vision & Exp
    Prims --> Grounder & Win & Lin & Rdp & Rem & And & Trace
    Grounder --> VCache
```

---

## 2. Autonomous `act()` Data Flow

```mermaid
sequenceDiagram
    participant U as Caller (SDK / CLI / MCP)
    participant A as AsyncAgent
    participant E as ExperienceStore
    participant V as VisionProvider (Planner)
    participant G as Grounder (+VisualPatchCache)
    participant D as Driver (Windows DXGI / Android ADB)
    participant T as LocalArtifactTracer

    U->>A: act(goal, expect="...", dry_run=False)
    A->>E: retrieve(goal, driver_name)
    loop Up to max_steps
        A->>D: check Esc / human mouse takeover
        A->>D: screenshot() -> before (cached RGB)
        A->>V: plan_step(goal + past experiences, before, history)
        V-->>A: PlannedAction (action, target_description, target_box, reflection)
        alt Dual-model mode
            A->>G: locate(before, target_description, hint=target_box.center)
            Note over A,G: Drift Guard falls back to hint if drift > max_grounder_drift_ratio
        end
        A->>D: execute action (skipped if dry_run=True)
        A->>D: screenshot() -> after
        A->>A: compare_screenshots(before, after, focus_point) [~4ms 4K ROI diff]
        A->>T: record(TraceEvent, before, after) -> PNG + HTML + summary.md
    end
    opt expect is set
        A->>V: see(fresh_screenshot, expect)
    end
    opt succeeded and not dry_run
        A->>E: store(distilled ExperienceRecord)
    end
```

---

## 3. The 8 Orthogonal Protocols (`src/joe/core/protocols.py`)

| Protocol | Responsibility | Built-in Implementations |
|---|---|---|
| `Driver` | Screen capture & input injection in `[0.0, 1.0]` space | `WindowsDriver` (DXGI/GDI), `LinuxDriver` (X11/Wayland), `RDPDriver` (Agentless RDP), `RemoteWorkerDriver` (`joe worker` HTTP), `AndroidDriver` (ADB) |
| `MachineProvider` | Agentless VM/sandbox lifecycle (start/stop/restart/snapshot/restore) | `HyperVMachineProvider` (Win Pro/Ent, no-UAC), `VirtualBoxMachineProvider` (Win Home/macOS/Linux) |
| `Grounder` | Natural-language target -> `NormalizedPoint` | `MolmoPointHttpGrounder`, `OpenAIVisionGrounder`, `ZoomInGrounder`, `CachingGrounder` |
| `ActionCache` | Zero-model local visual coordinate cache | `VisualPatchCache` (OpenCV), `NoOpActionCache` |
| `ExperienceStore` | High-level multi-step trajectory memory | `LocalExperienceStore` (JSONL EN+CJK), `NoOpExperienceStore` |
| `VisionProvider` | `see`, `extract`, `plan_step`, `verify_step` | `PydanticAIVisionProvider` (Gemini / OpenAI / Anthropic / local) |
| `Tracer` | Structured step logs & annotated visual artifacts | `LocalArtifactTracer` (MD3 HTML + `summary.md`), `NoOpTracer` |
| `ConfirmationHook` | Pre-action safety gate before mutating inputs | User-supplied callback (raises `ActionDeniedError` on deny) |

---

## 4. Performance Design (4K Windows Reference)

Measured on `3840×2160` (200% DPI, RTX 5080):

- **Capture**: Pure-`ctypes` **DXGI Desktop Duplication** (`d3d11.dll` + `dxgi.dll`) captures 4K desktop & fullscreen DirectX/Vulkan games in **~17.6 ms** (5.2× faster than GDI `mss` 92.3 ms), with automatic fallback to thread-local GDI `mss`.
- **Zero-Copy RGB Cache**: `Screenshot._rgb_cache` passes the captured NumPy RGB array directly from the driver into OpenCV `resize_jpeg()` (**4.2 ms**, 14.2× faster than PIL LANCZOS) and `compare_screenshots()` (**4.0 ms**, 10.1× faster than PIL BILINEAR).
- **4K Local ROI Diff**: `compare_screenshots(..., focus_point=...)` checks both a 640px downsampled full frame and a native-resolution `±360 px` window around the target point so tiny 4K UI changes (e.g., Calculator digits) are never missed.
- **Token Control**: `max_recent_screenshots=0` (text history + current frame only), `JOE_VISION_THINKING_BUDGET=0` (disables Gemini thinking tokens), and `LocalExperienceStore` + `VisualPatchCache` 2-tier caching.

---

## 5. How to Extend Joe

- **Add a new OS `Driver`** (e.g. macOS / Linux): implement `joe.core.protocols.Driver` in `src/joe/drivers/<os>.py` and register it in `create_driver()` in `src/joe/drivers/__init__.py`.
- **Add a new `Grounder`**: implement `async def locate(self, screenshot, target, *, hint=None) -> GroundingResult` and register it in `create_grounder()` in `src/joe/grounders/__init__.py`.
- **Add a new MCP tool**: register an `@server.tool(...)` async function in `create_mcp_server()` in `src/joe/mcp_server.py`.
