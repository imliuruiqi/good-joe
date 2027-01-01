"""Low-level PyTorch/CUDA optimization kernels and helpers for local MolmoPoint serving."""

from __future__ import annotations

import gc
import importlib.util
import sys
from typing import Any

from joe.core.errors import GroundingError

_REQUIRED_LOCAL_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "accelerate",
    "einops",
    "fastapi",
    "uvicorn",
)

_PYTORCH_CUDA_INSTALL_HINT = (
    "Install CUDA-enabled PyTorch (`torch` + `torchvision`) for your GPU from "
    "https://pytorch.org/get-started/locally/ first, then install `good-joe[molmo-local]` "
    '(or with uv: `uv pip install --torch-backend=auto "good-joe[molmo-local]"`; '
    "inside the Joe repo: `uv sync --extra molmo-local`)."
)


def check_local_molmo_dependencies(*, require_bitsandbytes: bool = True) -> None:
    """Verify optional `[molmo-local]` packages are installed, raising `GroundingError` if not."""
    required = list(_REQUIRED_LOCAL_PACKAGES)
    if require_bitsandbytes:
        required.append("bitsandbytes")

    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        joined = ", ".join(missing)
        raise GroundingError(
            f"Missing optional dependencies for native Molmo serving ({joined}). "
            f"{_PYTORCH_CUDA_INSTALL_HINT}"
        )


def ensure_cuda_available(context: str, *, allow_no_4bit_hint: bool = False) -> None:
    """Verify a CUDA-capable PyTorch runtime is available, with actionable remediation hints."""
    import torch

    if torch.cuda.is_available():
        return

    torch_ver = getattr(torch, "__version__", "unknown")
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    fallback_note = " Or pass `--no-4bit` to run unquantized on CPU." if allow_no_4bit_hint else ""
    if cuda_ver is None:
        raise GroundingError(
            f"{context} requires CUDA, but CPU-only PyTorch ({torch_ver}) is installed "
            f"(`torch.version.cuda` is None). {_PYTORCH_CUDA_INSTALL_HINT}{fallback_note}"
        )
    raise GroundingError(
        f"{context} requires CUDA, but `torch.cuda.is_available()` is False "
        f"(PyTorch {torch_ver}, built for CUDA {cuda_ver}). "
        f"Check your NVIDIA driver / GPU visibility.{fallback_note}"
    )


def _fuse_molmo_embeddings_and_lm_head(model: Any) -> None:
    """Pre-concatenate split embedding & lm_head weights once at load time.

    MolmoPoint's `Molmo2Embedding.forward` and `ExtendedLmHead.__call__` each run
    `torch.cat([base, new], dim=0)` on every decode step (~1.25 GB each = 2.5 GB/token
    in BF16). Pre-concatenating them once cuts peak VRAM by ~1.56 GB and speeds up
    decode with bit-identical outputs.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    class _FusedMolmo2Embedding(nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.embedding(x, self.weight)

    class _FusedExtendedLmHead(nn.Module):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)

        def forward(self, hidden_states: torch.Tensor, slice_indices: Any = None) -> torch.Tensor:
            if slice_indices is not None:
                hidden_states = hidden_states[:, slice_indices, :]
            return F.linear(hidden_states, self.weight)

    inner_model = getattr(model, "model", None)
    transformer = getattr(inner_model, "transformer", None)
    wte = getattr(transformer, "wte", None)
    if (
        transformer is not None
        and wte is not None
        and hasattr(wte, "embedding")
        and hasattr(wte, "new_embedding")
    ):
        fused_wte = torch.cat([wte.embedding.data, wte.new_embedding.data], dim=0).contiguous()
        transformer.wte = _FusedMolmo2Embedding(fused_wte)
        del wte

    lm_head = getattr(model, "lm_head", None)
    if (
        lm_head is not None
        and hasattr(lm_head, "output_embeddings")
        and hasattr(lm_head, "new_output_embeddings")
    ):
        fused_lm = torch.cat(
            [lm_head.output_embeddings.data, lm_head.new_output_embeddings.data], dim=0
        ).contiguous()
        model.lm_head = _FusedExtendedLmHead(fused_lm)
        del lm_head

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_no_more_points_stopping_criteria(model: Any, inputs: dict[str, Any]) -> Any:
    """Build a StoppingCriteriaList stopping right at `no_more_points_token_id`.

    All `<POINT_p><POINT_s><POINT_l><id>` triples precede `no_more_points_token_id`;
    the trailing echoed description (`...label...</point><|im_end|>`) is unused by
    `extract_image_points()`, so stopping here cuts ~65-75% of decode steps with
    bit-identical coordinates.
    """
    if "image_token_pooling" not in inputs:
        return None
    inner_model = getattr(model, "model", None)
    build_bounds = getattr(inner_model, "build_token_bounds", None)
    if not callable(build_bounds):
        return None
    bounds = build_bounds(inputs["image_token_pooling"])
    stop_id = int(getattr(bounds, "no_more_points_token_id", -1))
    if stop_id < 0:
        return None

    from transformers import StoppingCriteria, StoppingCriteriaList

    class _NoMorePointsStoppingCriteria(StoppingCriteria):
        def __call__(
            self,
            input_ids: Any,
            scores: Any,
            **kwargs: Any,
        ) -> Any:
            _ = (scores, kwargs)
            return input_ids[:, -1] == stop_id

    return StoppingCriteriaList([_NoMorePointsStoppingCriteria()])


def _upgrade_bnb4_to_dualpath_int4(model: Any) -> int:
    """Upgrade `bnb.nn.Linear4bit` LLM layers to DualPath INT4 (bnb4 prefill + TinyGEMM decode).

    On PyTorch CUDA builds exposing `aten._weight_int4pack_mm`, packs quantized LLM weights
    once on GPU (~0.95s, +3.5 GB VRAM, 0 extra disk space):
    - `M <= 16` (Decode & short KV-cached suffix): CUDA TinyGEMM (~0.022 ms/layer, 2.4x faster)
    - `M >  16` (Full visual prefill):             bitsandbytes NF4 cuBLAS GEMM (~1.05 ms/layer)
    """
    import torch
    import torch.nn as nn

    if not (
        hasattr(torch.ops.aten, "_convert_weight_to_int4pack")
        and hasattr(torch.ops.aten, "_weight_int4pack_mm")
    ):
        return 0

    try:
        import bitsandbytes as bnb
        import bitsandbytes.functional as bnb_f
    except ImportError:
        return 0

    bnb_linear4bit = getattr(bnb.nn, "Linear4bit", None)
    if bnb_linear4bit is None:
        return 0

    class _DualPathInt4Linear(nn.Module):
        def __init__(
            self,
            bnb_linear: Any,
            *,
            group_size: int = 128,
            inner_k_tiles: int = 8,
            decode_max_m: int = 32,
        ) -> None:
            super().__init__()
            self.bnb_linear = bnb_linear
            self.in_features = int(bnb_linear.in_features)
            self.out_features = int(bnb_linear.out_features)
            self.group_size = group_size
            self.decode_max_m = decode_max_m

            w_fp32 = bnb_f.dequantize_4bit(
                bnb_linear.weight.data, bnb_linear.weight.quant_state
            ).to(torch.float32)
            n_groups = self.in_features // group_size
            w_g = w_fp32.view(self.out_features, n_groups, group_size)
            w_min = w_g.amin(dim=-1)
            w_max = w_g.amax(dim=-1)
            scale = (w_max - w_min).clamp(min=1e-7) / 15.0
            zero = w_min + 8.0 * scale
            q = torch.clamp(
                torch.round((w_g - zero.unsqueeze(-1)) / scale.unsqueeze(-1)) + 8.0, 0, 15
            )
            q_u8 = q.view(self.out_features, self.in_features).to(torch.uint8).contiguous()
            q_packed_u8 = ((q_u8[:, 0::2] << 4) | q_u8[:, 1::2]).contiguous()
            w_packed = torch.ops.aten._convert_weight_to_int4pack(q_packed_u8, inner_k_tiles)
            sz = torch.stack([scale.t(), zero.t()], dim=-1).to(torch.bfloat16).contiguous()

            self.register_buffer("w_packed", w_packed, persistent=False)
            self.register_buffer("scales_and_zeros", sz, persistent=False)
            self.bias = bnb_linear.bias
            del w_fp32, w_g, w_min, w_max, scale, zero, q, q_u8, q_packed_u8

        def forward(self, x: Any) -> Any:
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            if x_2d.shape[0] <= self.decode_max_m:
                out = torch.ops.aten._weight_int4pack_mm(
                    x_2d.to(torch.bfloat16),
                    self.w_packed,
                    self.group_size,
                    self.scales_and_zeros,
                )
                if self.bias is not None:
                    out = out + self.bias
                return out.reshape(*orig_shape[:-1], self.out_features)
            return self.bnb_linear(x)

    upgraded = 0
    for name, mod in list(model.named_modules()):
        if (
            name.startswith("model.transformer.blocks.")
            and isinstance(mod, bnb_linear4bit)
            and mod.in_features % 128 == 0
            and mod.out_features % 8 == 0
        ):
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], _DualPathInt4Linear(mod))
            upgraded += 1

    if upgraded:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return upgraded


def _apply_linux_torch_compile(model: Any, *, compile_llm_linears: bool) -> None:
    """Compile pure tensor submodules with PyTorch Inductor/Triton (Linux/WSL2 only)."""
    if str(sys.platform) != "linux":
        raise GroundingError(
            "`compile_model=True` (--compile) requires Linux/WSL2 with Triton and C headers. "
            "On Windows native, use `--dual-path-int4` and/or `--kv-prefix-cache` instead, "
            "or host the MolmoPoint server on Linux/WSL2."
        )
    if importlib.util.find_spec("triton") is None:
        raise GroundingError(
            "`compile_model=True` (--compile) requires `triton`, which is not installed."
        )
    import torch

    torch._dynamo.config.cache_size_limit = 64
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "vit"):
        inner.vit = torch.compile(inner.vit, mode="default", dynamic=True)
    if compile_llm_linears and inner is not None and hasattr(inner, "transformer"):
        for blk in inner.transformer.blocks:
            blk.mlp = torch.compile(blk.mlp, mode="default", dynamic=True)
            blk.self_attn.att_proj = torch.compile(
                blk.self_attn.att_proj, mode="default", dynamic=True
            )
            blk.self_attn.attn_out = torch.compile(
                blk.self_attn.attn_out, mode="default", dynamic=True
            )


def _read_gpu_vram_stats() -> tuple[str | None, float | None, float | None, float | None]:
    """Return `(gpu_name, allocated_gb, reserved_gb, peak_gb)` when CUDA is available."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None, None, None
        gb = 1024.0**3
        name = str(torch.cuda.get_device_name(0))
        alloc = round(torch.cuda.memory_allocated() / gb, 2)
        resv = round(torch.cuda.memory_reserved() / gb, 2)
        peak = round(torch.cuda.max_memory_allocated() / gb, 2)
        return name, alloc, resv, peak
    except Exception:
        return None, None, None, None
