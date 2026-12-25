"""HTTP grounder adapter for locally or remotely served MolmoPoint-GUI-8B."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import math
import time
from typing import Any

import httpx

from iris.core.errors import GroundingError
from iris.core.geometry import pixel_to_normalized
from iris.core.types import GroundingResult, NormalizedPoint, Screenshot


def _select_best_point(
    candidates: list[NormalizedPoint],
    hint: NormalizedPoint | None,
) -> NormalizedPoint:
    if hint is None or len(candidates) == 1:
        return candidates[0]
    return min(
        candidates,
        key=lambda pt: math.hypot(pt.x - hint.x, pt.y - hint.y),
    )


class MolmoPointHttpGrounder:
    """Grounder client for the MolmoPoint-GUI-8B FastAPI `/predict` endpoint.

    Pre-resizes screenshots client-side so that:
    1. HTTP base64 payload stays small and fast.
    2. Returned pixel coordinates are guaranteed to lie in the exact `sent_size` space,
       allowing exact conversion to Iris `[0.0, 1.0]` normalized coordinates.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        max_image_size: int = 1024,
        max_new_tokens: int = 48,
        timeout_s: float = 120.0,
        jpeg_quality: int = 90,
        prompt_template: str = "Point to {target}",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._max_image_size = max_image_size
        self._max_new_tokens = max_new_tokens
        self._timeout_s = timeout_s
        self._jpeg_quality = jpeg_quality
        self._prompt_template = prompt_template
        self._external_client = client
        self._owned_client: httpx.AsyncClient | None = None
        self._owned_loop: asyncio.AbstractEventLoop | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        loop = asyncio.get_running_loop()
        if (
            self._owned_client is None
            or self._owned_client.is_closed
            or self._owned_loop is not loop
        ):
            self._owned_client = httpx.AsyncClient(timeout=self._timeout_s)
            self._owned_loop = loop
        return self._owned_client

    async def aclose(self) -> None:
        """Close the internally managed HTTP connection pool, if any."""
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
        self._owned_client = None
        self._owned_loop = None

    async def health_check(self) -> bool:
        """Return True if the remote MolmoPoint HTTP server is reachable and ready."""
        health_url = f"{self._base_url}/health"
        fallback_url = f"{self._base_url}/openapi.json"

        async def _probe(client: httpx.AsyncClient) -> bool:
            resp = await client.get(health_url, timeout=5.0)
            if resp.status_code == 200:
                with contextlib.suppress(ValueError):
                    data = resp.json()
                    if isinstance(data, dict) and "model_loaded" in data:
                        return bool(data["model_loaded"])
                return True
            if resp.status_code == 404:
                fallback = await client.get(fallback_url, timeout=5.0)
                return fallback.status_code < 500
            return False

        try:
            return await _probe(self._get_client())
        except httpx.HTTPError:
            return False

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        start = time.perf_counter()
        image_bytes, sent_size = screenshot.resize_jpeg(
            max_size=self._max_image_size,
            quality=self._jpeg_quality,
        )
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = self._prompt_template.format(target=target)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "image_base64": image_b64,
            "max_new_tokens": self._max_new_tokens,
            "max_image_size": self._max_image_size,
        }

        url = f"{self._base_url}/predict"
        try:
            resp = await self._get_client().post(url, json=payload, timeout=self._timeout_s)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
        except httpx.HTTPError as exc:
            raise GroundingError(
                f"MolmoPoint server request to {url} failed for target {target!r}: {exc}"
            ) from exc
        except ValueError as exc:
            raise GroundingError(
                f"MolmoPoint server returned non-JSON response for target {target!r}: {exc}"
            ) from exc

        raw_points = data.get("points")
        if not isinstance(raw_points, list) or not raw_points:
            raise GroundingError(
                f"MolmoPoint returned no points for target {target!r} "
                f"(generated_text={data.get('generated_text')!r})."
            )

        candidates: list[NormalizedPoint] = []
        for entry in raw_points:
            if not isinstance(entry, list) or len(entry) < 4:
                continue
            raw_x = float(entry[2])
            raw_y = float(entry[3])
            if math.isnan(raw_x) or math.isnan(raw_y):
                continue
            candidates.append(pixel_to_normalized((raw_x, raw_y), sent_size, clamp=True))

        if not candidates:
            raise GroundingError(
                f"MolmoPoint points were malformed or NaN for target {target!r}: {raw_points!r}"
            )

        chosen = _select_best_point(candidates, hint)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        raw_text = data.get("generated_text")
        return GroundingResult(
            point=chosen,
            confidence=None,
            source="model",
            raw_text=str(raw_text) if raw_text is not None else None,
            latency_ms=elapsed_ms,
        )
