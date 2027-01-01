"""Pydantic schemas, backend Protocol, image decoders, and profiles for MolmoPoint serving."""

from __future__ import annotations

import base64
import binascii
from io import BytesIO
from typing import Literal, Protocol

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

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
    image_hash: str | None = None


class MolmoPrefillResponse(BaseModel):
    """HTTP response payload returned by `POST /prefill/binary`."""

    image_hash: str
    image_size: tuple[int, int]
    prefix_len: int
    kv_cache_hit: bool = False
    prefill_time_seconds: float


class MolmoCachedPredictRequest(BaseModel):
    """HTTP request payload accepted by `POST /predict/cached` (zero image upload)."""

    image_hash: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=48, ge=1, le=2048)


class MolmoBatchPredictRequest(BaseModel):
    """HTTP request payload accepted by `POST /predict/batch`."""

    prompts: list[str] = Field(..., min_length=1, max_length=16)
    image_base64: str | None = None
    image_hash: str | None = None
    max_new_tokens: int = Field(default=48, ge=1, le=2048)
    max_image_size: int = Field(default=1024, ge=64, le=4096)


class MolmoBatchItemResponse(BaseModel):
    """Single prompt output within `MolmoBatchPredictResponse`."""

    prompt: str
    generated_text: str
    points: list[list[float]]


class MolmoBatchPredictResponse(BaseModel):
    """HTTP response payload returned by `POST /predict/batch` and `/predict/batch/binary`."""

    results: list[MolmoBatchItemResponse]
    image_size: tuple[int, int]
    full_time_seconds: float
    preprocess_time_seconds: float
    infer_time_seconds: float
    postprocess_time_seconds: float
    kv_cache_hit: bool = False
    image_hash: str | None = None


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


def decode_image_bytes(raw: bytes) -> Image.Image:
    """Decode raw PNG/JPEG bytes into an RGB PIL image."""
    if not raw:
        raise ValueError("Empty image payload.")
    try:
        with Image.open(BytesIO(raw)) as opened:
            return opened.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unable to decode image bytes: {exc}") from exc


def decode_base64_image(image_base64: str) -> Image.Image:
    """Decode a validated base64 image string into an RGB PIL image."""
    try:
        raw = base64.b64decode(image_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    return decode_image_bytes(raw)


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
