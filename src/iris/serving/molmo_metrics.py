"""In-memory rolling latency, cache-hit, and recent-request telemetry for Molmo serving."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime

from iris.serving.molmo_kernels import _read_gpu_vram_stats
from iris.serving.molmo_schemas import (
    LatencySummary,
    MolmoPredictResponse,
    MolmoRequestRecord,
    MolmoStatsResponse,
    PointingBackend,
)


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
