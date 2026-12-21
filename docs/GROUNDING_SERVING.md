# Grounding Serving & Mode Selection Guide

Iris decouples GUI visual grounding behind the `Grounder` protocol, supporting both:
1. **Local/Remote `MolmoPoint-GUI-8B` (`iris serve-molmo` + `MolmoPointHttpGrounder`)** — highest pixel-level accuracy on dense 4K / dark-mode IDE interfaces (17/17 = 100% on Iris's benchmark).
2. **OpenAI-Compatible Lightweight VLMs (`OpenAIVisionGrounder`)** — connects to `llama-server` (GGUF), `vLLM`, `Ollama`, or custom servers hosting `Holo1.5-3B`, `Holo2-4B`, `Holo-3.1`, `MAI-UI-2B`, `UI-Venus-1.5-2B`, or `Qwen-VL`.

---

## 1. One-Time Offline Pre-Quantization (Recommended)

The upstream `allenai/MolmoPoint-GUI-8B` checkpoint is stored in FP32 (~33 GB on disk) and takes ~35 s to load and quantize on the fly. Exporting a pre-quantized 4-bit NF4 + BF16 checkpoint once cuts disk size by **5x (33 GB → 6.6 GB)** and cuts startup time by **5.7x (35 s → ~6 s)** with zero accuracy loss (vision encoder, connector, pointing head, and `lm_head` stay in BF16):

```bash
uv run iris quantize-molmo \
  --model-path "E:\models\MolmoPoint-GUI-8B" \
  --out "E:\models\MolmoPoint-GUI-8B-bnb4"
```

`iris serve-molmo` automatically detects pre-quantized checkpoints and skips re-quantization on startup.

---

## 2. MolmoPoint Serving Modes: Core Differences

All three modes run from the same `iris serve-molmo` server ([src/iris/serving/molmo.py](../src/iris/serving/molmo.py)) and include our verified zero-loss baseline optimizations (explicit `torch.bfloat16`, `float32_attention=False`, pre-fused `Molmo2Embedding` + `ExtendedLmHead`, `NoMorePointsStoppingCriteria` early stopping, and `max_crops=6`).

| Dimension | ① Low-VRAM Standard (Default) | ② 16GB+ DualPath Turbo | ③ Advanced Linux/WSL2 Hosting |
|---|---|---|---|
| **CLI Flags** | `--no-cpu-offload` | `+ --dual-path-int4` (optional `+ --kv-prefix-cache`) | `+ --compile` (optional `+ --quant-backend torchao-fp8`) |
| **OS Support** | Windows native & Linux | Windows native & Linux (**no Triton required**) | **Linux / WSL2 only** (requires Triton + Python C headers) |
| **Peak VRAM** | **~7.3 GB** | ~11.4 GB | ~10.3 GB (`torchao-fp8`) / ~11.3 GB (`dual-path-int4`) |
| **Disk / Load** | **6.6 GB / ~6.2 s** | **6.6 GB / ~6.5 s** | FP8 reads full weights (~22 s) + **~50 s first compile warmup** |
| **Inference (RTX 5080)** | ~506 ms | **~435 ms cold / ~244 ms same-screen warm** | ~476 ms (`torchao-fp8`) / ~433 ms (`dual-path-int4`) |
| **Accuracy (17 targets)** | 17/17 (7.3 px mean) | 17/17 (7.3 px cold / 2.5–6 px on small icons warm) | 17/17 (**6.7 px** with `torchao-fp8`) |

### How Each Optimization Works

- **① Low-VRAM Standard (Default)**:
  - Runs 4-bit NF4 (`bitsandbytes`) on the 36 LLM blocks while keeping `vit`, `connector`, `build_vit_embedding`, `point_predictor`, and `lm_head` in BF16.
  - Pre-fuses `Molmo2Embedding` and `ExtendedLmHead` at load time (eliminating ~2.5 GB/token redundant GPU `torch.cat` copies) and stops decoding right at `no_more_points_token_id` (~9 tokens instead of 25–35).
- **② 16GB+ DualPath Turbo (`--dual-path-int4`, optional `--kv-prefix-cache`)**:
  - `--dual-path-int4` packs the 144 LLM linear layers into PyTorch's native CUDA TinyGEMM INT4 format (`aten._weight_int4pack_mm`) in ~0.95 s on startup (0 extra disk space, +~3.5 GB VRAM). At runtime, long visual prefills (`M > 16`) use `bnb4` cuBLAS GEMM (~1.05 ms/layer) while decode steps (`M <= 16`) route to TinyGEMM (~0.022 ms/layer, 2.4x faster than `bnb4`).
  - `--kv-prefix-cache` places the image before the prompt text so repeated queries on the **same screenshot** share 989/998 prefix tokens, resetting the KV cache in O(1) via `kv_cache.crop(prefix_len)` after each call (~244 ms warm latency).
- **③ Advanced Linux/WSL2 Hosting (`--compile`, optional `--quant-backend torchao-fp8`)**:
  - Compiles pure tensor submodules (`vit`, and LLM linear/MLP modules under `torchao-fp8`) with PyTorch Inductor/Triton while avoiding `DynamicCache` recompilation graph breaks.
  - Under `dual-path-int4`, Windows native (434.9 ms) and Linux `--compile` (433.4 ms) are virtually tied—so **most users do not need WSL2 for speed**.
  - The main reason to choose Mode ③ is **`--quant-backend torchao-fp8 --compile`** on a dedicated Linux GPU host when you want near-lossless 8-bit FP8 precision (**6.7 px** error on dense 4K CAD/IDE apps) or a shared remote grounding service (`--host 0.0.0.0`).

---

## 3. Which Mode Should You Choose?

- **8 GB – 12 GB GPU, or sharing a 16 GB GPU with games / IDEs / other local models**
  → Use **① Low-VRAM Standard**:
  ```bash
  uv run iris serve-molmo --model-path "E:\models\MolmoPoint-GUI-8B-bnb4" --no-cpu-offload
  ```
- **16 GB+ GPU on Windows or Linux (recommended daily driver)**
  → Use **② DualPath Turbo**:
  - Single-click workflows (screen changes after every click): use `--dual-path-int4` alone (~435 ms, keeps 7.3 px dead-center accuracy):
    ```bash
    uv run iris serve-molmo --model-path "E:\models\MolmoPoint-GUI-8B-bnb4" --no-cpu-offload --dual-path-int4
    ```
  - Multi-element inspection / retries on the same screenshot: also add `--kv-prefix-cache` (~244 ms warm):
    ```bash
    uv run iris serve-molmo --model-path "E:\models\MolmoPoint-GUI-8B-bnb4" --no-cpu-offload --dual-path-int4 --kv-prefix-cache
    ```
- **Dedicated Linux/WSL2 GPU server or maximum FP8 precision**
  → Use **③ Advanced Linux Hosting** (Windows Iris clients connect via `IRIS_MOLMO_URL=http://<linux-ip>:8000`):
  ```bash
  # DualPath + Triton compile (fast 6.6s load, ~433ms cold / ~268ms warm)
  uv run iris serve-molmo --model-path "/models/MolmoPoint-GUI-8B-bnb4" --host 0.0.0.0 --no-cpu-offload --dual-path-int4 --kv-prefix-cache --compile

  # Native FP8 + Triton compile (highest precision 6.7px, ~476ms, requires `torchao`)
  uv run iris serve-molmo --model-path "/models/MolmoPoint-GUI-8B" --host 0.0.0.0 --no-cpu-offload --quant-backend torchao-fp8 --compile
  ```

---

## 4. Using Lightweight OpenAI-Compatible Grounders (`OpenAIVisionGrounder`)

If you prefer a smaller 2B–4B model served via `llama-server` (GGUF), `vLLM`, or `Ollama`, instantiate `OpenAIVisionGrounder` directly (presets: `holo15`, `holo2`, `ui_venus`, `qwen_vl`):

```python
import iris

grounder = iris.OpenAIVisionGrounder(
    base_url="http://localhost:8080/v1",
    model="Hcompany/Holo1.5-3B",
    preset="holo15",
)
# Optional: wrap with ZoomInGrounder to boost small-icon accuracy on 4K/dense IDE screens
client = iris.Iris(grounder=iris.ZoomInGrounder(grounder))
client.click("the Save Changes button")
```

---

## 5. Preserved Benchmark Suite

All empirical RTX 5080 measurements, datasets (`standard_ui` + `dense_ide`, 17 targets), annotated visual outputs, and profiling scripts are preserved in [experiments/grounding_bench/](../experiments/grounding_bench/README.md).
