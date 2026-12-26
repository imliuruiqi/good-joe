from pathlib import Path
"""Microbenchmark BF16 vs Native TinyGEMM INT4 vs bnb NF4 vs INT4-unpack-BF16 on RTX 5080."""

from __future__ import annotations

import sys
import time

import bitsandbytes as bnb
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_native_int4 import NativeInt4Linear

w = torch.randn(12288, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
lin4 = NativeInt4Linear.from_bf16_weight(w, group_size=128, inner_k_tiles=8)

# Also create simple nibble-packed uint8 for fast prefill dequant + cuBLAS BF16 GEMM
w_g = w.float().view(12288, 32, 128)
w_min, w_max = w_g.amin(-1), w_g.amax(-1)
scale = (w_max - w_min).clamp(min=1e-7) / 15.0
zero = w_min + 8.0 * scale
q_u8 = torch.clamp(torch.round((w_g - zero.unsqueeze(-1)) / scale.unsqueeze(-1)) + 8.0, 0, 15).view(12288, 4096).to(torch.uint8)
q_pack = ((q_u8[:, 0::2] << 4) | q_u8[:, 1::2]).contiguous()
scale_bf = scale.to(torch.bfloat16).unsqueeze(-1).contiguous()
zero_bf = zero.to(torch.bfloat16).unsqueeze(-1).contiguous()


def dequant_and_gemm(x: torch.Tensor) -> torch.Tensor:
    hi = (q_pack >> 4).to(torch.bfloat16)
    lo = (q_pack & 0x0F).to(torch.bfloat16)
    q = torch.stack([hi, lo], dim=-1).view(12288, 32, 128)
    w_bf = ((q - 8.0) * scale_bf + zero_bf).view(12288, 4096)
    return F.linear(x, w_bf)


compiled_dequant_gemm = torch.compile(dequant_and_gemm)


b4 = bnb.nn.Linear4bit(4096, 12288, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
b4.weight = bnb.nn.Params4bit(w.cpu(), requires_grad=False, quant_type="nf4").to("cuda")

for M in [1, 8, 998]:
    x = torch.randn(M, 4096, device="cuda", dtype=torch.bfloat16)
    for name, fn in [
        ("bf16", lambda: F.linear(x, w)),
        ("tinygemm_int4", lambda: lin4(x)),
        ("bnb_nf4", lambda: b4(x)),
        ("compiled_deq", lambda: compiled_dequant_gemm(x)),
    ]:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            fn()
        torch.cuda.synchronize()
        print(f"M={M:3d} {name:14s}: {(time.perf_counter() - t0) / 30 * 1000:.3f} ms", flush=True)
