"""Native local FastAPI serving backend for MolmoPoint-GUI-8B (Windows & Linux)."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import logging
import sys as sys
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    from fastapi import FastAPI

from iris.core.errors import GroundingError
from iris.serving.molmo_backend import (
    TransformersMolmoBackend as TransformersMolmoBackend,
)
from iris.serving.molmo_backend import (
    export_quantized_molmo as export_quantized_molmo,
)
from iris.serving.molmo_kernels import (
    _apply_linux_torch_compile as _apply_linux_torch_compile,
)
from iris.serving.molmo_kernels import (
    _build_no_more_points_stopping_criteria as _build_no_more_points_stopping_criteria,
)
from iris.serving.molmo_kernels import (
    _fuse_molmo_embeddings_and_lm_head as _fuse_molmo_embeddings_and_lm_head,
)
from iris.serving.molmo_kernels import (
    _read_gpu_vram_stats as _read_gpu_vram_stats,
)
from iris.serving.molmo_kernels import (
    _upgrade_bnb4_to_dualpath_int4 as _upgrade_bnb4_to_dualpath_int4,
)
from iris.serving.molmo_kernels import (
    check_local_molmo_dependencies as check_local_molmo_dependencies,
)
from iris.serving.molmo_metrics import (
    _percentile as _percentile,
)
from iris.serving.molmo_metrics import (
    _ServerMetrics as _ServerMetrics,
)
from iris.serving.molmo_metrics import (
    _summarize_latencies as _summarize_latencies,
)
from iris.serving.molmo_schemas import (
    _DEFAULT_4BIT_SKIP_MODULES as _DEFAULT_4BIT_SKIP_MODULES,
)
from iris.serving.molmo_schemas import (
    MOLMO_PROFILES as MOLMO_PROFILES,
)
from iris.serving.molmo_schemas import (
    LatencySummary as LatencySummary,
)
from iris.serving.molmo_schemas import (
    MolmoHealthResponse as MolmoHealthResponse,
)
from iris.serving.molmo_schemas import (
    MolmoPredictRequest as MolmoPredictRequest,
)
from iris.serving.molmo_schemas import (
    MolmoPredictResponse as MolmoPredictResponse,
)
from iris.serving.molmo_schemas import (
    MolmoProfile as MolmoProfile,
)
from iris.serving.molmo_schemas import (
    MolmoProfileSettings as MolmoProfileSettings,
)
from iris.serving.molmo_schemas import (
    MolmoRequestRecord as MolmoRequestRecord,
)
from iris.serving.molmo_schemas import (
    MolmoStatsResponse as MolmoStatsResponse,
)
from iris.serving.molmo_schemas import (
    PointingBackend as PointingBackend,
)
from iris.serving.molmo_schemas import (
    QuantBackend as QuantBackend,
)
from iris.serving.molmo_schemas import (
    decode_base64_image as _decode_base64_image,
)
from iris.serving.molmo_schemas import (
    decode_image_bytes as _decode_image_bytes,
)
from iris.serving.molmo_schemas import (
    resolve_molmo_profile as resolve_molmo_profile,
)

logger = logging.getLogger(__name__)
_REQUEST_ID_CTX: contextvars.ContextVar[str] = contextvars.ContextVar(
    "molmo_request_id", default=""
)
_EXTRA_HEADERS_CTX: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "molmo_extra_headers", default=None
)

_UNIFIED_LOG_FORMAT = "%(asctime)s %(levelprefix)s %(message)s"
_UNIFIED_LOG_DATEFMT = "%H:%M:%S"
_DEFAULT_MAX_BODY_SIZE_BYTES: int = 32 * 1024 * 1024  # 32 MiB
_TELEMETRY_EXCLUDED_PATHS: frozenset[str] = frozenset({"/health", "/stats", "/stats/reset"})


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


def _exclude_telemetry_scope(scope: Mapping[str, Any]) -> bool:
    """Exclude high-frequency health/stats probes from native FastAPI OpenTelemetry."""
    return str(scope.get("path", "")) in _TELEMETRY_EXCLUDED_PATHS


def _build_lifespan(
    resolved_backend: PointingBackend,
    metrics: _ServerMetrics,
    *,
    quant_label: str,
    dual_path_int4: bool,
    kv_prefix_cache: bool,
    compile_model: bool,
    max_crops: int,
) -> Any:
    @contextlib.asynccontextmanager
    async def lifespan(_app: Any) -> AsyncIterator[None]:
        if not resolved_backend.is_loaded:
            t_load = time.perf_counter()
            logger.info(
                "Loading MolmoPoint model=%s (quant=%s dual_path=%s kv_cache=%s "
                "compile=%s crops=%d)",
                resolved_backend.model_path,
                quant_label,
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

    return lifespan


def _register_molmo_middleware(fastapi_app: FastAPI) -> None:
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


def _register_molmo_routes(
    fastapi_app: FastAPI,
    resolved_backend: PointingBackend,
    metrics: _ServerMetrics,
    gpu_lock: asyncio.Lock,
) -> None:
    from fastapi import HTTPException, Query, Request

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

    def _ensure_loaded_or_503(req_id: str, prompt: str) -> None:
        if not resolved_backend.is_loaded:
            metrics.record_error(
                request_id=req_id,
                status=503,
                prompt=prompt,
                error="MolmoPoint model is not loaded yet.",
            )
            logger.warning("[req=%s] 503 model not loaded | prompt=%r", req_id, prompt[:60])
            raise HTTPException(status_code=503, detail="MolmoPoint model is not loaded yet.")

    @fastapi_app.post("/predict", response_model=MolmoPredictResponse)
    async def predict(req: MolmoPredictRequest) -> MolmoPredictResponse:
        req_id = _REQUEST_ID_CTX.get() or uuid.uuid4().hex[:8]
        _ensure_loaded_or_503(req_id, req.prompt)
        try:
            image = await asyncio.to_thread(_decode_base64_image, req.image_base64)
        except ValueError as exc:
            metrics.record_error(
                request_id=req_id, status=400, prompt=req.prompt, error=str(exc)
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
        _ensure_loaded_or_503(req_id, prompt)
        raw_bytes = await request.body()
        try:
            image = await asyncio.to_thread(_decode_image_bytes, raw_bytes)
        except ValueError as exc:
            metrics.record_error(request_id=req_id, status=400, prompt=prompt, error=str(exc))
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
    # when FastAPI is lazily imported inside route registration).
    predict_binary.__annotations__["request"] = Request
    fastapi_app.post("/predict/binary", response_model=MolmoPredictResponse)(predict_binary)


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
        from fastapi import FastAPI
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
    lifespan = _build_lifespan(
        resolved_backend,
        metrics,
        quant_label=quant_backend or ("bnb4" if load_in_4bit else "none"),
        dual_path_int4=dual_path_int4,
        kv_prefix_cache=kv_prefix_cache,
        compile_model=compile_model,
        max_crops=max_crops,
    )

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
    _register_molmo_middleware(fastapi_app)
    _register_molmo_routes(fastapi_app, resolved_backend, metrics, gpu_lock)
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
