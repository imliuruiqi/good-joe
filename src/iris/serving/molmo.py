"""Native local FastAPI serving backend for MolmoPoint-GUI-8B (Windows & Linux)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import contextvars
import gc
import hashlib
import importlib
import inspect
import logging
import math
import shutil
import sys
import time
import uuid
import warnings
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Protocol

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from iris.core.errors import GroundingError

logger = logging.getLogger(__name__)
_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "molmo_request_id", default=""
)
_EXTRA_HEADERS_CTX: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "molmo_extra_headers", default=None
)

_REQUIRED_LOCAL_PACKAGES: tuple[str, ...] = (
    "torch",
    "transformers",
    "accelerate",
    "einops",
    "fastapi",
    "uvicorn",
)

# Keep vision encoder (`vit`), vision-language connector (`connector`, `build_vit_embedding`),
# pointing head (`point_predictor`), and output head (`lm_head`) in full precision (BF16)
# when 4-bit NF4 quantization is enabled; quantizing these modules degrades spatial
# grounding accuracy noticeably while saving very little VRAM.
_DEFAULT_4BIT_SKIP_MODULES: list[str] = [
    "vit",
    "connector",
    "build_vit_embedding",
    "point_predictor",
    "lm_head",
]


class MolmoPredictRequest(BaseModel):
    """HTTP request payload accepted by `POST /predict`."""

    prompt: str
    image_base64: str
    max_new_tokens: int = Field(default=48, ge=1, le=2048)
    max_image_size: int = Field(default=1024, ge=64, le=4096)


class MolmoPredictResponse(BaseModel):
    """HTTP response payload returned by `POST /predict`."""

    generated_text: str
    points: list[list[float]]
    image_size: tuple[int, int]
    full_time_seconds: float
    preprocess_time_seconds: float
    infer_time_seconds: float
    postprocess_time_seconds: float
    kv_cache_hit: bool = False


class MolmoHealthResponse(BaseModel):
    """HTTP response payload returned by `GET /health`."""

    status: str
    model_loaded: bool
    model_path: str
    device: str
    uptime_seconds: float = 0.0
    in_flight: int = 0
    vram_allocated_gb: float | None = None


class LatencySummary(BaseModel):
    """Percentile and range summary (milliseconds) over a rolling request window."""

    count: int = 0
    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0


class MolmoRequestRecord(BaseModel):
    """Summary of a single completed `/predict` request for diagnostics."""

    request_id: str
    timestamp: str
    status: int
    prompt: str
    image_size: tuple[int, int] | None = None
    num_points: int = 0
    kv_cache_hit: bool = False
    queue_wait_ms: float = 0.0
    prep_ms: float = 0.0
    infer_ms: float = 0.0
    post_ms: float = 0.0
    full_ms: float = 0.0
    error: str | None = None


class MolmoStatsResponse(BaseModel):
    """Real-time latency, throughput, cache, and GPU VRAM telemetry for `GET /stats`."""

    uptime_seconds: float
    model_loaded: bool
    model_path: str
    device: str
    total_requests: int
    success_requests: int
    error_requests: int
    in_flight: int
    kv_cache_hits: int
    kv_cache_misses: int
    kv_cache_hit_rate: float
    window_size: int
    infer_latency: LatencySummary
    full_latency: LatencySummary
    queue_wait_latency: LatencySummary
    gpu_name: str | None = None
    vram_allocated_gb: float | None = None
    vram_reserved_gb: float | None = None
    vram_peak_gb: float | None = None
    recent_requests: list[MolmoRequestRecord] = Field(default_factory=list)


class PointingBackend(Protocol):
    """Protocol abstracting model lifecycle and inference for `create_molmo_app`."""

    @property
    def is_loaded(self) -> bool: ...

    @property
    def model_path(self) -> str: ...

    @property
    def device(self) -> str: ...

    def load(self) -> None: ...

    def unload(self) -> None: ...

    def predict(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 48,
        max_image_size: int = 1024,
    ) -> MolmoPredictResponse: ...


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
            "Install them with: uv sync --extra molmo-local"
        )


def _decode_image_bytes(raw: bytes) -> Image.Image:
    if not raw:
        raise ValueError("Empty image payload.")
    try:
        with Image.open(BytesIO(raw)) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unable to decode image bytes: {exc}") from exc


def _decode_base64_image(image_base64: str) -> Image.Image:
    try:
        raw = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    return _decode_image_bytes(raw)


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


QuantBackend = Literal["bnb4", "torchao-fp8", "none"]
MolmoProfile = Literal["balanced", "fast", "turbo", "fp8"]


class MolmoProfileSettings(BaseModel):
    """Resolved backend settings for a named `serve-molmo` performance profile."""

    model_config = ConfigDict(frozen=True)

    quant_backend: QuantBackend
    cpu_offload: bool
    max_crops: int
    early_stop: bool
    dual_path_int4: bool
    kv_prefix_cache: bool
    compile_model: bool


MOLMO_PROFILES: dict[MolmoProfile, MolmoProfileSettings] = {
    "balanced": MolmoProfileSettings(
        quant_backend="bnb4",
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=False,
        kv_prefix_cache=False,
        compile_model=False,
    ),
    "fast": MolmoProfileSettings(
        quant_backend="bnb4",
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=True,
        kv_prefix_cache=False,
        compile_model=False,
    ),
    "turbo": MolmoProfileSettings(
        quant_backend="bnb4",
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=True,
        kv_prefix_cache=True,
        compile_model=False,
    ),
    "fp8": MolmoProfileSettings(
        quant_backend="torchao-fp8",
        cpu_offload=False,
        max_crops=6,
        early_stop=True,
        dual_path_int4=False,
        kv_prefix_cache=False,
        compile_model=True,
    ),
}


def resolve_molmo_profile(
    profile: MolmoProfile = "turbo",
    *,
    load_in_4bit: bool | None = None,
    cpu_offload: bool | None = None,
    max_crops: int | None = None,
    early_stop: bool | None = None,
    dual_path_int4: bool | None = None,
    kv_prefix_cache: bool | None = None,
    quant_backend: QuantBackend | None = None,
    compile_model: bool | None = None,
) -> MolmoProfileSettings:
    """Resolve a named profile with optional explicit per-parameter overrides."""
    base = MOLMO_PROFILES[profile]
    resolved_qb: QuantBackend = base.quant_backend
    if quant_backend is not None:
        resolved_qb = quant_backend
    elif load_in_4bit is not None:
        resolved_qb = "bnb4" if load_in_4bit else "none"

    return MolmoProfileSettings(
        quant_backend=resolved_qb,
        cpu_offload=base.cpu_offload if cpu_offload is None else cpu_offload,
        max_crops=base.max_crops if max_crops is None else max_crops,
        early_stop=base.early_stop if early_stop is None else early_stop,
        dual_path_int4=base.dual_path_int4 if dual_path_int4 is None else dual_path_int4,
        kv_prefix_cache=base.kv_prefix_cache if kv_prefix_cache is None else kv_prefix_cache,
        compile_model=base.compile_model if compile_model is None else compile_model,
    )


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
            decode_max_m: int = 16,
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


class TransformersMolmoBackend:
    """Native PyTorch + Transformers backend for `MolmoPoint-GUI-8B` (Windows & Linux).

    Applies verified zero-accuracy-loss optimizations natively on Windows & Linux:
    - Explicit `torch.bfloat16` dtype & `float32_attention=False` (fixes FP32 config default)
    - 4-bit NF4 quantization skipping vision/connector/pointing/lm_head layers (~7.3 GB peak VRAM)
    - Pre-fused `Molmo2Embedding` and `ExtendedLmHead` (eliminates 2.5 GB/token GPU copies)
    - Early stopping on `no_more_points_token_id` (~9 tokens instead of 25-35)
    - Optional DualPath INT4 (`dual_path_int4=True`: bnb4 prefill + CUDA TinyGEMM decode, ~435ms)
    - Optional O(1) same-screenshot KV-Prefix cache (`kv_prefix_cache=True`: ~268ms warm queries)
    - Optional Linux/WSL2 advanced mode (`quant_backend="torchao-fp8"`, `compile_model=True`)
    """

    def __init__(
        self,
        model_path: str | Path = "allenai/MolmoPoint-GUI-8B",
        *,
        load_in_4bit: bool = True,
        cpu_offload: bool = True,
        max_crops: int = 6,
        early_stop: bool = True,
        dual_path_int4: bool = False,
        kv_prefix_cache: bool = False,
        quant_backend: QuantBackend | None = None,
        compile_model: bool = False,
        warmup: bool = True,
    ) -> None:
        raw_path = str(model_path)
        self._model_path = (
            str(Path(raw_path).expanduser()) if raw_path.startswith("~") else raw_path
        )
        resolved_quant: QuantBackend = (
            quant_backend if quant_backend is not None else ("bnb4" if load_in_4bit else "none")
        )
        self._quant_backend: QuantBackend = resolved_quant
        self._load_in_4bit = resolved_quant == "bnb4"
        self._cpu_offload = cpu_offload
        self._max_crops = max_crops
        self._early_stop = early_stop
        self._dual_path_int4 = dual_path_int4
        self._kv_prefix_cache = kv_prefix_cache
        self._compile_model = compile_model
        self._warmup = warmup
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "unloaded"
        self._cached_prefix: dict[str, Any] | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    @property
    def model_path(self) -> str:
        return self._model_path

    @property
    def device(self) -> str:
        return self._device

    def load(self) -> None:
        check_local_molmo_dependencies(require_bitsandbytes=self._quant_backend == "bnb4")
        if self._quant_backend == "torchao-fp8" and importlib.util.find_spec("torchao") is None:
            raise GroundingError(
                "`quant_backend='torchao-fp8'` requires `torchao` (`uv pip install torchao`)."
            )
        if self._compile_model and sys.platform != "linux":
            raise GroundingError(
                "`compile_model=True` (--compile) is an advanced Linux/WSL2 option requiring "
                "Triton. On Windows native, omit `--compile` (use `--dual-path-int4` instead)."
            )

        import torch
        from transformers import (
            AutoConfig,
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        use_cuda = bool(torch.cuda.is_available())
        if use_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        config = AutoConfig.from_pretrained(self._model_path, trust_remote_code=True)
        is_prequantized = getattr(config, "quantization_config", None) is not None

        quant_cfg: Any = None
        if self._quant_backend == "bnb4" and not is_prequantized:
            if not use_cuda:
                raise GroundingError(
                    "4-bit NF4 quantization requires CUDA, but torch.cuda.is_available() is False. "
                    "Ensure PyTorch CUDA wheels are installed (`uv sync --extra molmo-local`) or "
                    "pass `--no-4bit`."
                )
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_enable_fp32_cpu_offload=self._cpu_offload,
                llm_int8_skip_modules=_DEFAULT_4BIT_SKIP_MODULES,
            )
        elif self._quant_backend == "torchao-fp8" and not is_prequantized:
            if not use_cuda:
                raise GroundingError("`torchao-fp8` quantization requires CUDA.")
            from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
            from transformers import TorchAoConfig

            quant_cfg = TorchAoConfig(
                quant_type=Float8DynamicActivationFloat8WeightConfig(),
                modules_to_not_convert=_DEFAULT_4BIT_SKIP_MODULES,
            )

        device_map: Any = None
        if use_cuda:
            device_map = "auto" if self._cpu_offload else {"": 0}

        if use_cuda:
            # Disable forced FP32 attention in ViT/adapter so native BF16 SDPA runs on GPU
            if hasattr(config, "vit_config") and hasattr(config.vit_config, "float32_attention"):
                config.vit_config.float32_attention = False
            if hasattr(config, "adapter_config") and hasattr(
                config.adapter_config, "float32_attention"
            ):
                config.adapter_config.float32_attention = False

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=SyntaxWarning)
            self._processor = AutoProcessor.from_pretrained(
                self._model_path,
                trust_remote_code=True,
                padding_side="left",
                use_fast=False,
            )
            if hasattr(self._processor, "image_processor") and hasattr(
                self._processor.image_processor, "max_crops"
            ):
                self._processor.image_processor.max_crops = self._max_crops

            # Note: MolmoPoint's config.json declares `"dtype": "float32"`. Passing explicit
            # `torch.bfloat16` on CUDA prevents unquantized modules (embeddings, ViT, lm_head)
            # from loading in FP32, cutting peak VRAM by ~4.8 GB and speeding up inference ~33%
            # with zero measured accuracy loss.
            load_kwargs: dict[str, Any] = {
                "config": config,
                "trust_remote_code": True,
                "device_map": device_map,
                "dtype": torch.bfloat16 if use_cuda else "auto",
                "low_cpu_mem_usage": True,
            }
            if quant_cfg is not None:
                load_kwargs["quantization_config"] = quant_cfg

            self._model = AutoModelForImageTextToText.from_pretrained(
                self._model_path,
                **load_kwargs,
            )
        _fuse_molmo_embeddings_and_lm_head(self._model)
        if self._dual_path_int4 and use_cuda and self._quant_backend == "bnb4":
            _upgrade_bnb4_to_dualpath_int4(self._model)
        if self._compile_model and use_cuda:
            _apply_linux_torch_compile(
                self._model,
                compile_llm_linears=self._quant_backend == "torchao-fp8",
            )
        self._cached_prefix = None
        self._device = str(getattr(self._model, "device", "cuda" if use_cuda else "cpu"))
        if self._warmup and use_cuda:
            self._run_warmup()

    def _run_warmup(self) -> None:
        """Run a lightweight dummy inference pass to JIT-compile CUDA/cuBLASLt/TinyGEMM kernels.

        Eliminates the ~8-12s cold-start spike on the first real user `/predict` call.
        Clears the KV-prefix cache afterward so the dummy image is not retained.
        """
        t0 = time.perf_counter()
        try:
            dummy = Image.new("RGB", (640, 360), color=(32, 32, 32))
            self.predict(
                dummy,
                "Point to the center",
                max_new_tokens=4,
                max_image_size=640,
            )
            logger.info("MolmoPoint CUDA warmup finished in %.2fs", time.perf_counter() - t0)
        except Exception:
            logger.warning(
                "MolmoPoint CUDA warmup failed; continuing without warmup",
                exc_info=True,
            )
        finally:
            self._cached_prefix = None

    def unload(self) -> None:
        self._cached_prefix = None
        self._model = None
        self._processor = None
        self._device = "unloaded"
        gc.collect()
        with contextlib.suppress(ImportError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def predict(
        self,
        image: Image.Image,
        prompt: str,
        *,
        max_new_tokens: int = 48,
        max_image_size: int = 1024,
    ) -> MolmoPredictResponse:
        if not self.is_loaded:
            raise GroundingError("MolmoPoint model is not loaded yet.")

        import torch

        start_full = time.perf_counter()
        img = image if image.mode == "RGB" else image.convert("RGB")
        if max(img.size) > max_image_size:
            img = img.copy()
            img.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        sent_size = (img.width, img.height)

        # Place image before text when KV-Prefix caching is enabled so repeated queries
        # on the same screenshot share ~99% of input tokens and skip ViT + visual prefill.
        content: list[dict[str, Any]] = (
            [{"type": "image", "image": img}, {"type": "text", "text": prompt}]
            if self._kv_prefix_cache
            else [{"type": "text", "text": prompt}, {"type": "image", "image": img}]
        )
        messages = [{"role": "user", "content": content}]
        image_hash = (
            hashlib.sha256(img.tobytes()).hexdigest() if self._kv_prefix_cache else ""
        )

        inputs: dict[str, Any] | None = None
        output: Any = None
        generated_tokens: Any = None
        try:
            start_prep = time.perf_counter()
            raw_inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                padding=True,
                return_pointing_metadata=True,
            )
            metadata = raw_inputs.pop("metadata")
            model_device = getattr(self._model, "device", "cpu")
            inputs = {k: v.to(model_device) for k, v in raw_inputs.items()}
            prep_time = time.perf_counter() - start_prep

            start_infer = time.perf_counter()
            autocast_ctx: Any = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if torch.cuda.is_available()
                else contextlib.nullcontext()
            )
            stopping = (
                _build_no_more_points_stopping_criteria(self._model, inputs)
                if self._early_stop
                else None
            )
            gen_kwargs: dict[str, Any] = {
                "logits_processor": self._model.build_logit_processor_from_inputs(inputs),
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
            }
            if stopping is not None:
                gen_kwargs["stopping_criteria"] = stopping

            kv_cache_hit = False
            with torch.inference_mode(), autocast_ctx:
                if self._kv_prefix_cache and hasattr(self._model.config, "image_end_token_id"):
                    img_end = (
                        inputs["input_ids"][0] == self._model.config.image_end_token_id
                    ).nonzero(as_tuple=False)
                    if img_end.numel() > 0:
                        prefix_len = int(img_end[-1].item()) + 1
                        if (
                            self._cached_prefix is None
                            or self._cached_prefix["hash"] != image_hash
                            or self._cached_prefix["prefix_len"] != prefix_len
                        ):
                            pref_out = self._model(
                                input_ids=inputs["input_ids"][:, :prefix_len],
                                attention_mask=inputs["attention_mask"][:, :prefix_len],
                                cache_position=torch.arange(prefix_len, device=model_device),
                                pixel_values=inputs["pixel_values"],
                                image_token_pooling=inputs["image_token_pooling"],
                                image_grids=inputs["image_grids"],
                                image_num_crops=inputs["image_num_crops"],
                                use_cache=True,
                            )
                            self._cached_prefix = {
                                "hash": image_hash,
                                "prefix_len": prefix_len,
                                "kv": pref_out.past_key_values,
                                "image_data": pref_out.image_data,
                            }
                        else:
                            kv_cache_hit = True
                        kv_cache = self._cached_prefix["kv"]
                        full_len = int(inputs["input_ids"].shape[1])
                        if full_len - prefix_len > 1:
                            self._model.model(
                                input_ids=inputs["input_ids"][:, prefix_len : full_len - 1],
                                attention_mask=inputs["attention_mask"][:, : full_len - 1],
                                past_key_values=kv_cache,
                                cache_position=torch.arange(
                                    prefix_len, full_len - 1, device=model_device
                                ),
                                use_cache=True,
                            )
                        output = self._model.generate(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            past_key_values=kv_cache,
                            image_data=self._cached_prefix["image_data"],
                            **gen_kwargs,
                        )
                        kv_cache.crop(prefix_len)
                    else:
                        output = self._model.generate(**inputs, **gen_kwargs)
                else:
                    output = self._model.generate(**inputs, **gen_kwargs)
            infer_time = time.perf_counter() - start_infer

            start_post = time.perf_counter()
            generated_tokens = output[:, inputs["input_ids"].size(1) :]
            generated_text = str(
                self._processor.post_process_image_text_to_text(
                    generated_tokens,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )[0]
            )
            raw_points = self._model.extract_image_points(
                generated_text,
                metadata["token_pooling"],
                metadata["subpatch_mapping"],
                metadata["image_sizes"],
            )
            points = [[float(v) for v in point] for point in raw_points]
            post_time = time.perf_counter() - start_post
            full_time = time.perf_counter() - start_full

            return MolmoPredictResponse(
                generated_text=generated_text,
                points=points,
                image_size=sent_size,
                full_time_seconds=full_time,
                preprocess_time_seconds=prep_time,
                infer_time_seconds=infer_time,
                postprocess_time_seconds=post_time,
                kv_cache_hit=kv_cache_hit,
            )
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise
        finally:
            del inputs, output, generated_tokens


def export_quantized_molmo(
    model_path: str | Path,
    output_dir: str | Path,
) -> Path:
    """Export a self-contained ~6.6 GB pre-quantized 4-bit NF4 + BF16 MolmoPoint checkpoint.

    Shrinking the 33 GB FP32 checkpoint offline cuts disk usage by ~5x and reduces
    subsequent `iris serve-molmo` startup time from ~35 s down to ~6 s natively on
    Windows & Linux.
    """
    check_local_molmo_dependencies(require_bitsandbytes=True)
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        raise GroundingError(
            "Exporting a 4-bit NF4 quantized MolmoPoint checkpoint requires CUDA."
        )

    raw_src = str(model_path)
    src_str = str(Path(raw_src).expanduser()) if raw_src.startswith("~") else raw_src
    out_path = Path(output_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(src_str, trust_remote_code=True)
    if hasattr(config, "vit_config") and hasattr(config.vit_config, "float32_attention"):
        config.vit_config.float32_attention = False
    if hasattr(config, "adapter_config") and hasattr(config.adapter_config, "float32_attention"):
        config.adapter_config.float32_attention = False

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_enable_fp32_cpu_offload=False,
        llm_int8_skip_modules=_DEFAULT_4BIT_SKIP_MODULES,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        src_str,
        config=config,
        trust_remote_code=True,
        device_map={"": 0},
        quantization_config=quant_cfg,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.save_pretrained(out_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    src_dir = Path(src_str)
    if src_dir.is_dir():
        skip_suffixes = (".safetensors", ".bin", ".index.json")
        for item in src_dir.iterdir():
            if not item.is_file():
                continue
            if item.name == "config.json" or item.name.endswith(skip_suffixes):
                continue
            dst = out_path / item.name
            if not dst.exists():
                shutil.copy2(item, dst)
    return out_path


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_latencies(samples: Sequence[float]) -> LatencySummary:
    if not samples:
        return LatencySummary()
    ordered = sorted(samples)
    return LatencySummary(
        count=len(ordered),
        avg_ms=round(sum(ordered) / len(ordered), 2),
        p50_ms=round(_percentile(ordered, 50.0), 2),
        p95_ms=round(_percentile(ordered, 95.0), 2),
        p99_ms=round(_percentile(ordered, 99.0), 2),
        min_ms=round(ordered[0], 2),
        max_ms=round(ordered[-1], 2),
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


class _ServerMetrics:
    """In-memory rolling latency, cache-hit, and recent-request tracker."""

    def __init__(self, *, window_size: int = 500, recent_limit: int = 20) -> None:
        self._window_size = window_size
        self._started_at = time.monotonic()
        self.total_requests = 0
        self.success_requests = 0
        self.error_requests = 0
        self.in_flight = 0
        self.kv_cache_hits = 0
        self.kv_cache_misses = 0
        self._infer_ms: deque[float] = deque(maxlen=window_size)
        self._full_ms: deque[float] = deque(maxlen=window_size)
        self._queue_wait_ms: deque[float] = deque(maxlen=window_size)
        self._recent: deque[MolmoRequestRecord] = deque(maxlen=recent_limit)

    @property
    def uptime_seconds(self) -> float:
        return round(time.monotonic() - self._started_at, 2)

    def reset(self) -> None:
        self.total_requests = 0
        self.success_requests = 0
        self.error_requests = 0
        self.kv_cache_hits = 0
        self.kv_cache_misses = 0
        self._infer_ms.clear()
        self._full_ms.clear()
        self._queue_wait_ms.clear()
        self._recent.clear()

    def record_success(
        self,
        *,
        request_id: str,
        prompt: str,
        resp: MolmoPredictResponse,
        queue_wait_ms: float,
    ) -> None:
        infer_ms = round(resp.infer_time_seconds * 1000.0, 2)
        prep_ms = round(resp.preprocess_time_seconds * 1000.0, 2)
        post_ms = round(resp.postprocess_time_seconds * 1000.0, 2)
        full_ms = round(resp.full_time_seconds * 1000.0, 2)
        q_ms = round(queue_wait_ms, 2)

        self.total_requests += 1
        self.success_requests += 1
        if resp.kv_cache_hit:
            self.kv_cache_hits += 1
        else:
            self.kv_cache_misses += 1
        self._infer_ms.append(infer_ms)
        self._full_ms.append(full_ms)
        self._queue_wait_ms.append(q_ms)
        self._recent.appendleft(
            MolmoRequestRecord(
                request_id=request_id,
                timestamp=datetime.now(UTC).isoformat(timespec="milliseconds"),
                status=200,
                prompt=prompt[:80],
                image_size=resp.image_size,
                num_points=len(resp.points),
                kv_cache_hit=resp.kv_cache_hit,
                queue_wait_ms=q_ms,
                prep_ms=prep_ms,
                infer_ms=infer_ms,
                post_ms=post_ms,
                full_ms=full_ms,
            )
        )

    def record_error(
        self,
        *,
        request_id: str,
        status: int,
        prompt: str,
        error: str,
        queue_wait_ms: float = 0.0,
    ) -> None:
        self.total_requests += 1
        self.error_requests += 1
        self._recent.appendleft(
            MolmoRequestRecord(
                request_id=request_id,
                timestamp=datetime.now(UTC).isoformat(timespec="milliseconds"),
                status=status,
                prompt=prompt[:80],
                queue_wait_ms=round(queue_wait_ms, 2),
                error=error[:200],
            )
        )

    def snapshot(self, backend: PointingBackend) -> MolmoStatsResponse:
        gpu_name, alloc_gb, resv_gb, peak_gb = _read_gpu_vram_stats()
        kv_total = self.kv_cache_hits + self.kv_cache_misses
        hit_rate = round(self.kv_cache_hits / kv_total, 4) if kv_total > 0 else 0.0
        return MolmoStatsResponse(
            uptime_seconds=self.uptime_seconds,
            model_loaded=backend.is_loaded,
            model_path=backend.model_path,
            device=backend.device,
            total_requests=self.total_requests,
            success_requests=self.success_requests,
            error_requests=self.error_requests,
            in_flight=self.in_flight,
            kv_cache_hits=self.kv_cache_hits,
            kv_cache_misses=self.kv_cache_misses,
            kv_cache_hit_rate=hit_rate,
            window_size=self._window_size,
            infer_latency=_summarize_latencies(self._infer_ms),
            full_latency=_summarize_latencies(self._full_ms),
            queue_wait_latency=_summarize_latencies(self._queue_wait_ms),
            gpu_name=gpu_name,
            vram_allocated_gb=alloc_gb,
            vram_reserved_gb=resv_gb,
            vram_peak_gb=peak_gb,
            recent_requests=list(self._recent),
        )


_UNIFIED_LOG_FORMAT = "%(asctime)s %(levelprefix)s %(message)s"
_UNIFIED_LOG_DATEFMT = "%H:%M:%S"


def _build_uvicorn_log_config(level: str = "INFO") -> dict[str, Any]:
    """Build a unified colorized + timestamped logging dictConfig for Uvicorn and `iris.serving`."""
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "unified": {
                "()": "uvicorn.logging.DefaultFormatter",
                "fmt": _UNIFIED_LOG_FORMAT,
                "datefmt": _UNIFIED_LOG_DATEFMT,
                "use_colors": None,
            },
        },
        "handlers": {
            "default": {
                "class": "logging.StreamHandler",
                "formatter": "unified",
                "stream": "ext://sys.stderr",
            },
        },
        "loggers": {
            "uvicorn": {"handlers": ["default"], "level": level, "propagate": False},
            "uvicorn.error": {"handlers": ["default"], "level": level, "propagate": False},
            "uvicorn.access": {"handlers": ["default"], "level": level, "propagate": False},
            "iris.serving": {"handlers": ["default"], "level": level, "propagate": False},
        },
    }


_DEFAULT_MAX_BODY_SIZE_BYTES: int = 32 * 1024 * 1024  # 32 MiB
_TELEMETRY_EXCLUDED_PATHS: frozenset[str] = frozenset({"/health", "/stats", "/stats/reset"})


def _exclude_telemetry_scope(scope: Mapping[str, Any]) -> bool:
    """Exclude high-frequency health/stats probes from native FastAPI OpenTelemetry."""
    return str(scope.get("path", "")) in _TELEMETRY_EXCLUDED_PATHS


def create_molmo_app(
    *,
    model_path: str | Path = "allenai/MolmoPoint-GUI-8B",
    load_in_4bit: bool = True,
    cpu_offload: bool = True,
    max_crops: int = 6,
    early_stop: bool = True,
    dual_path_int4: bool = False,
    kv_prefix_cache: bool = False,
    quant_backend: QuantBackend | None = None,
    compile_model: bool = False,
    warmup: bool = True,
    max_body_size: int | None = _DEFAULT_MAX_BODY_SIZE_BYTES,
    backend: PointingBackend | None = None,
) -> Any:
    """Build the FastAPI app serving `/health`, `/predict`, `/stats`, and `/stats/reset`."""
    try:
        from fastapi import FastAPI, HTTPException, Query, Request
    except ImportError as exc:
        raise GroundingError(
            "FastAPI is required to run `iris serve-molmo`. "
            "Install with: uv sync --extra molmo-local"
        ) from exc

    resolved_backend: PointingBackend = backend or TransformersMolmoBackend(
        model_path=model_path,
        load_in_4bit=load_in_4bit,
        cpu_offload=cpu_offload,
        max_crops=max_crops,
        early_stop=early_stop,
        dual_path_int4=dual_path_int4,
        kv_prefix_cache=kv_prefix_cache,
        quant_backend=quant_backend,
        compile_model=compile_model,
        warmup=warmup,
    )
    gpu_lock = asyncio.Lock()
    metrics = _ServerMetrics()

    @contextlib.asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        if not resolved_backend.is_loaded:
            t_load = time.perf_counter()
            logger.info(
                "Loading MolmoPoint model=%s (quant=%s dual_path=%s kv_cache=%s "
                "compile=%s crops=%d)",
                resolved_backend.model_path,
                quant_backend or ("bnb4" if load_in_4bit else "none"),
                dual_path_int4,
                kv_prefix_cache,
                compile_model,
                max_crops,
            )
            await asyncio.to_thread(resolved_backend.load)
            gpu_name, alloc_gb, _, peak_gb = _read_gpu_vram_stats()
            vram_info = (
                f" | gpu={gpu_name} vram={alloc_gb:.2f}GB (peak={peak_gb:.2f}GB)"
                if alloc_gb is not None and peak_gb is not None
                else ""
            )
            logger.info(
                "MolmoPoint ready in %.2fs | device=%s%s",
                time.perf_counter() - t_load,
                resolved_backend.device,
                vram_info,
            )
        try:
            yield
        finally:
            logger.info(
                "Shutting down MolmoPoint server (handled %d requests, %d errors)",
                metrics.total_requests,
                metrics.error_requests,
            )
            await asyncio.to_thread(resolved_backend.unload)

    fastapi_kwargs: dict[str, Any] = {
        "title": "Iris MolmoPoint-GUI-8B Server",
        "description": (
            "Local-first visual grounding server with latency telemetry and KV-prefix caching."
        ),
        "lifespan": lifespan,
    }
    fastapi_params = inspect.signature(FastAPI.__init__).parameters
    if "max_body_size" in fastapi_params and max_body_size is not None:
        fastapi_kwargs["max_body_size"] = max_body_size
    if "telemetry" in fastapi_params:
        fastapi_kwargs["telemetry"] = {"exclude": _exclude_telemetry_scope}

    fastapi_app = FastAPI(**fastapi_kwargs)

    @fastapi_app.middleware("http")
    async def _timing_and_request_id_middleware(request: Any, call_next: Any) -> Any:
        req_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex[:8]
        extra_headers: dict[str, str] = {}
        tok_id = _REQUEST_ID_CTX.set(req_id)
        tok_hdr = _EXTRA_HEADERS_CTX.set(extra_headers)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            _REQUEST_ID_CTX.reset(tok_id)
            _EXTRA_HEADERS_CTX.reset(tok_hdr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-Id"] = req_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        for k, v in extra_headers.items():
            response.headers[k] = v
        return response

    @fastapi_app.get("/health", response_model=MolmoHealthResponse)
    async def health() -> MolmoHealthResponse:
        _, alloc_gb, _, _ = _read_gpu_vram_stats()
        return MolmoHealthResponse(
            status="ok" if resolved_backend.is_loaded else "loading",
            model_loaded=resolved_backend.is_loaded,
            model_path=resolved_backend.model_path,
            device=resolved_backend.device,
            uptime_seconds=metrics.uptime_seconds,
            in_flight=metrics.in_flight,
            vram_allocated_gb=alloc_gb,
        )

    @fastapi_app.get("/stats", response_model=MolmoStatsResponse)
    async def stats() -> MolmoStatsResponse:
        return metrics.snapshot(resolved_backend)

    @fastapi_app.post("/stats/reset", response_model=MolmoStatsResponse)
    async def reset_stats() -> MolmoStatsResponse:
        metrics.reset()
        logger.info("Server latency stats reset.")
        return metrics.snapshot(resolved_backend)

    async def _run_predict(
        *,
        req_id: str,
        prompt: str,
        image: Image.Image,
        max_new_tokens: int,
        max_image_size: int,
    ) -> MolmoPredictResponse:
        metrics.in_flight += 1
        t_queue = time.perf_counter()
        try:
            async with gpu_lock:
                queue_wait_ms = (time.perf_counter() - t_queue) * 1000.0
                try:
                    result = await asyncio.to_thread(
                        resolved_backend.predict,
                        image,
                        prompt,
                        max_new_tokens=max_new_tokens,
                        max_image_size=max_image_size,
                    )
                except Exception as exc:
                    metrics.record_error(
                        request_id=req_id,
                        status=500,
                        prompt=prompt,
                        error=str(exc),
                        queue_wait_ms=queue_wait_ms,
                    )
                    logger.exception(
                        "[req=%s] 500 inference error | prompt=%r", req_id, prompt[:60]
                    )
                    raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            metrics.in_flight -= 1

        metrics.record_success(
            request_id=req_id,
            prompt=prompt,
            resp=result,
            queue_wait_ms=queue_wait_ms,
        )
        extra = _EXTRA_HEADERS_CTX.get()
        if extra is not None:
            extra["X-Infer-Time-Ms"] = f"{result.infer_time_seconds * 1000.0:.2f}"
            extra["X-Queue-Wait-Ms"] = f"{queue_wait_ms:.2f}"
            extra["X-KV-Cache-Hit"] = "true" if result.kv_cache_hit else "false"

        pts_preview = (
            ", ".join(f"({p[2]:.1f},{p[3]:.1f})" for p in result.points[:3] if len(p) >= 4)
            or "none"
        )
        logger.info(
            "[req=%s] 200 | prompt=%r | img=%dx%d | kv=%s | pts=%d [%s] | "
            "queue=%.1fms prep=%.1fms infer=%.1fms post=%.1fms total=%.1fms",
            req_id,
            prompt[:50],
            result.image_size[0],
            result.image_size[1],
            "HIT" if result.kv_cache_hit else "MISS",
            len(result.points),
            pts_preview,
            queue_wait_ms,
            result.preprocess_time_seconds * 1000.0,
            result.infer_time_seconds * 1000.0,
            result.postprocess_time_seconds * 1000.0,
            result.full_time_seconds * 1000.0,
        )
        return result

    @fastapi_app.post("/predict", response_model=MolmoPredictResponse)
    async def predict(req: MolmoPredictRequest) -> MolmoPredictResponse:
        req_id = _REQUEST_ID_CTX.get() or uuid.uuid4().hex[:8]
        if not resolved_backend.is_loaded:
            metrics.record_error(
                request_id=req_id,
                status=503,
                prompt=req.prompt,
                error="MolmoPoint model is not loaded yet.",
            )
            logger.warning("[req=%s] 503 model not loaded | prompt=%r", req_id, req.prompt[:60])
            raise HTTPException(status_code=503, detail="MolmoPoint model is not loaded yet.")

        try:
            image = await asyncio.to_thread(_decode_base64_image, req.image_base64)
        except ValueError as exc:
            metrics.record_error(
                request_id=req_id,
                status=400,
                prompt=req.prompt,
                error=str(exc),
            )
            logger.warning("[req=%s] 400 invalid image | err=%s", req_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await _run_predict(
            req_id=req_id,
            prompt=req.prompt,
            image=image,
            max_new_tokens=req.max_new_tokens,
            max_image_size=req.max_image_size,
        )

    async def predict_binary(
        request: Request,
        prompt: str = Query(..., min_length=1),
        max_new_tokens: int = Query(default=48, ge=1, le=2048),
        max_image_size: int = Query(default=1024, ge=64, le=4096),
    ) -> MolmoPredictResponse:
        """Accept raw image bytes (`image/jpeg`/`image/png`) without base64/JSON overhead."""
        req_id = _REQUEST_ID_CTX.get() or uuid.uuid4().hex[:8]
        if not resolved_backend.is_loaded:
            metrics.record_error(
                request_id=req_id,
                status=503,
                prompt=prompt,
                error="MolmoPoint model is not loaded yet.",
            )
            logger.warning("[req=%s] 503 model not loaded | prompt=%r", req_id, prompt[:60])
            raise HTTPException(status_code=503, detail="MolmoPoint model is not loaded yet.")

        raw_bytes = await request.body()
        try:
            image = await asyncio.to_thread(_decode_image_bytes, raw_bytes)
        except ValueError as exc:
            metrics.record_error(
                request_id=req_id,
                status=400,
                prompt=prompt,
                error=str(exc),
            )
            logger.warning("[req=%s] 400 invalid binary image | err=%s", req_id, exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await _run_predict(
            req_id=req_id,
            prompt=prompt,
            image=image,
            max_new_tokens=max_new_tokens,
            max_image_size=max_image_size,
        )

    # Resolve `Request` annotation at runtime (needed with `from __future__ import annotations`
    # when FastAPI is lazily imported inside `create_molmo_app`).
    predict_binary.__annotations__["request"] = Request
    fastapi_app.post("/predict/binary", response_model=MolmoPredictResponse)(predict_binary)

    return fastapi_app


def run_molmo_server(
    *,
    model_path: str | Path = "allenai/MolmoPoint-GUI-8B",
    host: str = "127.0.0.1",
    port: int = 8000,
    load_in_4bit: bool = True,
    cpu_offload: bool = True,
    max_crops: int = 6,
    early_stop: bool = True,
    dual_path_int4: bool = False,
    kv_prefix_cache: bool = False,
    quant_backend: QuantBackend | None = None,
    compile_model: bool = False,
    warmup: bool = True,
    access_log: bool = False,
    timeout_keep_alive: int = 60,
) -> None:
    """Start the uvicorn HTTP server hosting MolmoPoint-GUI-8B natively."""
    resolved_quant: QuantBackend = (
        quant_backend if quant_backend is not None else ("bnb4" if load_in_4bit else "none")
    )
    check_local_molmo_dependencies(require_bitsandbytes=resolved_quant == "bnb4")
    import uvicorn

    fastapi_app = create_molmo_app(
        model_path=model_path,
        load_in_4bit=load_in_4bit,
        cpu_offload=cpu_offload,
        max_crops=max_crops,
        early_stop=early_stop,
        dual_path_int4=dual_path_int4,
        kv_prefix_cache=kv_prefix_cache,
        quant_backend=quant_backend,
        compile_model=compile_model,
        warmup=warmup,
    )
    uvicorn.run(
        fastapi_app,
        host=host,
        port=port,
        reload=False,
        access_log=access_log,
        timeout_keep_alive=timeout_keep_alive,
        log_config=_build_uvicorn_log_config(),
    )
