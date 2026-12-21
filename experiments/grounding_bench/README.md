# Iris Grounding Benchmark & MolmoPoint Optimization Lab

Preserved experiment suite for empirically profiling `MolmoPoint-GUI-8B` optimizations and comparing GUI grounding models on local GPU hardware (RTX 5080 16GB, CUDA 13.0, PyTorch 2.11).

See [docs/GROUNDING_SERVING.md](../../docs/GROUNDING_SERVING.md) for the production serving guide derived from these experiments.

---

## 1. Key Verified Findings (17 Targets: 8 Standard UI + 9 Dense Dark-Mode IDE)

| Configuration | Platform | Accuracy (17) | Mean Dist | Infer (ms) | Load (s) | Peak VRAM | Disk |
|---|---|---:|---:|---:|---:|---:|---:|
| MolmoPoint-8B baseline (`dtype="auto"`, bnb4, crops=48) | Win/Linux | 17/17 (100%) | 6.5 px | 1743.8 ms | 35.4 s | 13.72 GB | 33.0 GB |
| + `dtype=bfloat16` & `float32_attention=False` | Win/Linux | 17/17 (100%) | 6.5 px | 1168.1 ms | 25.3 s | 8.90 GB | 33.0 GB |
| + `max_crops=6` | Win/Linux | 17/17 (100%) | 7.3 px | 1083.9 ms | 25.8 s | 8.90 GB | 33.0 GB |
| + `NoMorePointsStoppingCriteria` (stops at ~9 tokens) | Win/Linux | 17/17 (100%) | 7.3 px | 571.0 ms | 27.9 s | 8.90 GB | 33.0 GB |
| **Mode ①: + Fused Emb/LM-Head + Pre-quantized ckpt** | **Win/Linux** | **17/17 (100%)** | **7.3 px** | **506.2 ms** | **6.16 s** | **7.34 GB** | **6.59 GB** |
| **Mode ②: + DualPath INT4 (`bnb4` prefill + TinyGEMM decode)** | **Win/Linux** | **17/17 (100%)** | **7.3 px** | **434.9 ms** | **6.53 s** | **11.40 GB** | **6.59 GB** |
| **Mode ② (warm): + O(1) KV-Prefix Cache (`kv.crop`)** | **Win/Linux** | **17/17 (100%)** | 18.3 px* | **242–268 ms** | **6.53 s** | **11.40 GB** | **6.59 GB** |
| **Mode ③ (Linux): `torchao` FP8 Dynamic + `torch.compile`** | **Linux only** | **17/17 (100%)** | **6.7 px** | **475.9 ms** | 22.8 s | **10.31 GB** | 33.0 GB |
| *Ref: `Hcompany/Holo1.5-3B` (BF16, 1024)* | *Win/Linux* | *11/17 (64.7%)* | *26.8 px* | *318.6 ms* | *8.89 s* | *7.58 GB* | *7.60 GB* |

> \* In warm KV-Prefix mode, small IDE targets (28×24 play icon, 20px status bar, 32×32 sidebar icons) stay within 2.5–6.4 px (bit-identical coordinates on live checks); only wide inputs/dropdowns shift within their boxes while staying 17/17 (100%) inside ground-truth boxes.

### Single-Layer GEMM/GEMV Microbenchmark (`12288 × 4096` on RTX 5080)

From `microbench_gemm.py` — the empirical foundation for `DualPathInt4Linear`:
- **Decode (`M = 1`)**: TinyGEMM INT4 = **0.022 ms** vs `bnb_nf4` = 0.052 ms (**2.4x faster**) vs BF16 = 0.117 ms (**5.3x faster**).
- **Short suffix (`M = 8`)**: TinyGEMM INT4 = **0.038 ms** vs `bnb_nf4` = 0.263 ms (**6.9x faster**).
- **Visual prefill (`M = 998`)**: `bnb_nf4` = **1.046 ms** vs TinyGEMM INT4 = 5.083 ms (**4.9x faster**).

---

## 2. Preserved Directory Layout

```text
experiments/grounding_bench/
├── README.md                    # This benchmark catalog & results summary
├── make_bench.py                # Deterministic generator for both 1920x1080 benchmarks
├── data/
│   ├── standard_ui.png          # 1920x1080 settings page (8 targets, incl. 26x26 checkbox & 40x40 X)
│   ├── standard_ui_gt.json      # Exact ground-truth bounding boxes for standard_ui.png
│   ├── dense_ide.png            # 1920x1080 dark-mode IDE (9 dense small targets)
│   └── dense_ide_gt.json        # Exact ground-truth bounding boxes for dense_ide.png
├── profile_molmo.py             # Per-module CUDA timing breakdown (ViT, prefill, decode, tokens)
├── microbench_gemm.py           # Single-layer M=1/8/998 kernel microbenchmark (BF16/bnb4/TinyGEMM)
├── bench_molmo_deep.py          # Sweep: dtype=bf16, float32_attention, max_crops, skip_modules
├── bench_molmo_turbo.py         # Early stopping & torchao eager tests
├── bench_molmo_kernels.py       # TorchAoConfig FP8/INT4 & offline bnb4 save/reload
├── bench_molmo_fused.py         # 6.59 GB pre-quantized + fused Embedding/LM-Head + early stop
├── bench_cache_reuse.py         # Image-first O(1) KV-Prefix cache verification
├── bench_linux_turbo.py         # Linux Triton torch.compile + FastLogitProcessor + torchao FP8
├── bench_native_int4.py         # Pure-PyTorch TinyGEMM INT4 end-to-end test
├── bench_dualpath_int4.py       # DualPath INT4 (bnb4 prefill + TinyGEMM decode) + KV crop()
├── bench_holo_both.py           # Hcompany/Holo1.5-3B (BF16) baseline on the same 17 targets
└── results/                     # Preserved raw JSON metrics & annotated verification PNGs
```

---

## 3. Reproducing the Benchmarks

```bash
# 1. Regenerate deterministic benchmark images & GT boxes (already saved under data/)
uv run python experiments/grounding_bench/make_bench.py

# 2. Run any benchmark script inside your CUDA environment (adjust MODEL_PATH/BNB4_DIR if needed)
python experiments/grounding_bench/bench_molmo_fused.py
python experiments/grounding_bench/bench_dualpath_int4.py
python experiments/grounding_bench/bench_holo_both.py
```
