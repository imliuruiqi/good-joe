# Grounding Serving & Mode Selection Guide

Joe is opinionated about dedicated visual grounding: UI workflows are typically single-path, so even occasional coordinate misses from general-purpose VLMs break end-to-end tasks. Behind the `Grounder` protocol, Joe supports:
1. **`MolmoPoint-GUI-8B` (`joe serve-molmo` + `MolmoPointHttpGrounder`) — Default & Recommended**: Highest pixel-level accuracy (**17/17 = 100%**, **6.7–7.3 px** center error on Joe's 4K benchmark). Host locally or on a shared LAN GPU box (`--host 0.0.0.0`).
2. **OpenAI-Compatible Lightweight VLMs (`OpenAIVisionGrounder`) — Constrained-Hardware Fallback**: Connects to `llama-server` (GGUF), `vLLM`, or `Ollama` hosting `Holo1.5-3B`, `Holo2-4B`, `Holo-3.1`, `MAI-UI-2B`, `UI-Venus-1.5-2B`, or `Qwen-VL` when an 8B GPU host is unavailable.

---

## 0. Installing Local GPU Dependencies (`[molmo-local]`)

Joe's base package has **no PyTorch/CUDA dependencies**. When installing Joe (`good-joe`) in another project to host Molmo locally, follow the standard `transformers` pattern — install CUDA-enabled PyTorch matching your GPU first, then `good-joe[molmo-local]`:

```bash
# Standard pip / venv (Windows & Linux — pick your CUDA index from https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "good-joe[molmo-local]"

# Or with uv (auto-detects your GPU/CUDA backend):
uv pip install --torch-backend=auto "good-joe[molmo-local]"

# Inside the Joe source repository:
uv sync --extra molmo-local
```

> **Why install PyTorch first?** On Windows, standard PyPI distributes a **CPU-only** `torch` wheel (`torch.version.cuda is None`), and `[tool.uv.sources]` in Joe's repository does not carry over into built `.whl` metadata. `joe serve-molmo` checks both missing `[molmo-local]` packages (including `torchvision`) and CPU-only PyTorch at startup with actionable guidance.

---

## 1. One-Time Offline Pre-Quantization (Recommended)

The upstream `allenai/MolmoPoint-GUI-8B` checkpoint is stored in FP32 (~33 GB on disk) and takes ~35 s to load and quantize on the fly. Exporting a pre-quantized 4-bit NF4 + BF16 checkpoint once cuts disk size by **5x (33 GB → 6.6 GB)** and cuts startup time by **5.7x (35 s → ~6 s)** with zero accuracy loss (vision encoder, connector, pointing head, and `lm_head` stay in BF16):

```bash
uv run joe quantize-molmo \
  --model-path "/path/to/MolmoPoint-GUI-8B" \
  --out "/path/to/MolmoPoint-GUI-8B-bnb4"
```

`joe serve-molmo` automatically detects pre-quantized checkpoints and skips re-quantization on startup.

---

## 2. MolmoPoint Serving Profiles (`--profile` / `-P`)

All profiles run from the same `joe serve-molmo` server ([src/joe/serving/molmo.py](../src/joe/serving/molmo.py)) and include our verified zero-loss baseline optimizations (explicit `torch.bfloat16`, `float32_attention=False`, pre-fused `Molmo2Embedding` + `ExtendedLmHead`, `NoMorePointsStoppingCriteria` early stopping, and `max_crops=6`). Individual low-level flags (`--cpu-offload`, `--max-crops`, `--compile`, etc.) remain available under `Advanced Overrides` if you need to override a single parameter.

| Dimension | `balanced` | `fast` | `turbo` *(default)* | `fp8` *(Linux/WSL2 only)* |
|---|---|---|---|---|
| **CLI Flag** | `-P balanced` | `-P fast` | *(default)* / `-P turbo` | `-P fp8` |
| **OS Support** | Windows & Linux | Windows & Linux (**no Triton**) | Windows & Linux (**no Triton**) | **Linux / WSL2 only** (Triton + `torchao`) |
| **Enabled Extras** | bnb4 + BF16 + fused + early-stop | + `dual_path_int4` | + `dual_path_int4` + `kv_prefix_cache` | `torchao-fp8` + `torch.compile` |
| **Peak VRAM** | **~7.3 GB** | ~11.4 GB | ~11.4 GB | ~10.3 GB |
| **Disk / Load** | **6.6 GB / ~6.2 s** | **6.6 GB / ~6.5 s** | **6.6 GB / ~6.5 s** | 33 GB / ~22 s + ~50 s compile warmup |
| **Inference (RTX 5080)** | ~506 ms | **~435 ms** | **~435 ms cold / ~244 ms warm** | ~476 ms |
| **Accuracy (17 targets)** | 17/17 (7.3 px) | 17/17 (7.3 px) | 17/17 (2.5–6 px icons warm) | 17/17 (**6.7 px**) |

### How Each Optimization Works

- **① Low-VRAM Standard (`-P balanced`)**:
  - Runs 4-bit NF4 (`bitsandbytes`) on the 36 LLM blocks while keeping `vit`, `connector`, `build_vit_embedding`, `point_predictor`, and `lm_head` in BF16.
  - Pre-fuses `Molmo2Embedding` and `ExtendedLmHead` at load time (eliminating ~2.5 GB/token redundant GPU `torch.cat` copies) and stops decoding right at `no_more_points_token_id` (~9 tokens instead of 25–35).
- **② 16GB+ DualPath Turbo (`-P fast` / `-P turbo` default)**:
  - `--dual-path-int4` packs the 144 LLM linear layers into PyTorch's native CUDA TinyGEMM INT4 format (`aten._weight_int4pack_mm`) in ~0.95 s on startup (0 extra disk space, +~3.5 GB VRAM). At runtime, long visual prefills (`M > 16`) use `bnb4` cuBLAS GEMM (~1.05 ms/layer) while decode steps (`M <= 16`) route to TinyGEMM (~0.022 ms/layer, 2.4x faster than `bnb4`).
  - `--kv-prefix-cache` places the image before the prompt text so repeated queries on the **same screenshot** share 989/998 prefix tokens, resetting the KV cache in O(1) via `kv_cache.crop(prefix_len)` after each call (~244 ms warm latency).
- **③ Advanced Linux/WSL2 Hosting (`--compile`, optional `--quant-backend torchao-fp8`)**:
  - Compiles pure tensor submodules (`vit`, and LLM linear/MLP modules under `torchao-fp8`) with PyTorch Inductor/Triton while avoiding `DynamicCache` recompilation graph breaks.
  - Under `dual-path-int4`, Windows native (434.9 ms) and Linux `--compile` (433.4 ms) are virtually tied—so **most users do not need WSL2 for speed**.
  - The main reason to choose Mode ③ is **`--quant-backend torchao-fp8 --compile`** on a dedicated Linux GPU host when you want near-lossless 8-bit FP8 precision (**6.7 px** error on dense 4K CAD/IDE apps) or a shared remote grounding service (`--host 0.0.0.0`).

---

## 3. Which Profile Should You Choose?

- **8 GB – 12 GB GPU, or sharing a 16 GB GPU with games / IDEs / other local models**
  → Pass **`-P balanced`** *(~7.3 GB VRAM, ~506 ms)*:
  ```bash
  uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P balanced
  ```
- **16 GB+ GPU on Windows or Linux (recommended daily driver)**
  - Multi-element inspection / retries on the same screenshot (lowest latency) → **`turbo`** *(default, ~435 ms cold / ~244 ms warm)*:
    ```bash
    uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4"
    ```
  - Single-click workflows (screen changes after every click) → **`fast`** *(~435 ms, 7.3 px center accuracy)*:
    ```bash
    uv run joe serve-molmo -m "/path/to/MolmoPoint-GUI-8B-bnb4" -P fast
    ```
- **Dedicated Linux/WSL2 GPU server or maximum FP8 precision**
  → Use **`fp8`** (or `-P turbo --compile`) and bind `--host 0.0.0.0` (Windows Joe clients connect via `JOE_MOLMO_URL=http://<linux-ip>:8000`):
  ```bash
  # Lowest latency on Linux/WSL2 (6.6 GB checkpoint, ~433ms cold / ~244ms warm)
  uv run joe serve-molmo -m "/models/MolmoPoint-GUI-8B-bnb4" -P turbo --compile --host 0.0.0.0

  # Highest precision native FP8 + Triton compile (6.7px, ~476ms, requires `torchao`)
  uv run joe serve-molmo -m "/models/MolmoPoint-GUI-8B" -P fp8 --host 0.0.0.0
  ```

### Docker Compose (Linux / WSL2 / Dedicated LAN GPU Box)

With Docker and the NVIDIA Container Toolkit installed, you can host `joe serve-molmo` directly using [docker/molmo/compose.yml](../docker/molmo/compose.yml):

```bash
# Start with default profile (`turbo`) on port 8000 (0.0.0.0)
docker compose -f docker/molmo/compose.yml up -d

# Low-VRAM 8–12 GB GPU override
JOE_MOLMO_PROFILE=balanced docker compose -f docker/molmo/compose.yml up -d

# Optional one-time offline pre-quantization into ./docker/molmo/models/MolmoPoint-GUI-8B-bnb4
docker compose -f docker/molmo/compose.yml run --rm molmo \
  quantize-molmo -m allenai/MolmoPoint-GUI-8B -o /models/MolmoPoint-GUI-8B-bnb4
JOE_MOLMO_MODEL_PATH=/models/MolmoPoint-GUI-8B-bnb4 docker compose -f docker/molmo/compose.yml up -d
```

---

## 4. Using Lightweight OpenAI-Compatible Grounders (`OpenAIVisionGrounder`)

If you prefer a smaller 2B–4B model served via `llama-server` (GGUF), `vLLM`, or `Ollama`, instantiate `OpenAIVisionGrounder` directly (presets: `holo15`, `holo2`, `ui_venus`, `qwen_vl`):

```python
import joe

grounder = joe.OpenAIVisionGrounder(
    base_url="http://localhost:8080/v1",
    model="Hcompany/Holo1.5-3B",
    preset="holo15",
)
# Optional: wrap with ZoomInGrounder to boost small-icon accuracy on 4K/dense IDE screens
client = joe.Joe(grounder=joe.ZoomInGrounder(grounder))
client.click("the Save Changes button")
```

---

## 5. Preserved Benchmark Suite

All empirical RTX 5080 measurements, datasets (`standard_ui` + `dense_ide`, 17 targets), annotated visual outputs, and profiling scripts are preserved in [experiments/grounding_bench/](../experiments/grounding_bench/README.md).
