"""HTTP grounder adapter for locally or remotely served MolmoPoint-GUI-8B."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import math
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from iris.core.errors import GroundingError
from iris.core.geometry import pixel_to_normalized
from iris.core.types import GroundingResult, NormalizedPoint, Screenshot


def _normalize_local_http_url(base_url: str) -> str:
    """Rewrite `http://localhost` to `http://127.0.0.1` to avoid Windows IPv6 fallback delay."""
    cleaned = base_url.rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme == "http" and parsed.hostname == "localhost":
        netloc = f"127.0.0.1:{parsed.port}" if parsed.port is not None else "127.0.0.1"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return cleaned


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
        base_url: str = "http://127.0.0.1:8000",
        *,
        max_image_size: int = 1024,
        max_new_tokens: int = 48,
        timeout_s: float = 120.0,
        jpeg_quality: int = 90,
        prompt_template: str = "Point to {target}",
        binary_transport: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = _normalize_local_http_url(base_url)
        self._max_image_size = max_image_size
        self._max_new_tokens = max_new_tokens
        self._timeout_s = timeout_s
        self._jpeg_quality = jpeg_quality
        self._prompt_template = prompt_template
        self._use_binary = binary_transport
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
            # Skip loading OS/certifi SSL CA store (~480ms on Windows) for plain HTTP endpoints.
            verify_ssl = not self._base_url.startswith("http://")
            self._owned_client = httpx.AsyncClient(timeout=self._timeout_s, verify=verify_ssl)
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
        prompt = self._prompt_template.format(target=target)
        client = self._get_client()
        url = (
            f"{self._base_url}/predict/binary"
            if self._use_binary
            else f"{self._base_url}/predict"
        )
        try:
            if self._use_binary:
                resp = await client.post(
                    url,
                    params={
                        "prompt": prompt,
                        "max_new_tokens": self._max_new_tokens,
                        "max_image_size": self._max_image_size,
                    },
                    content=image_bytes,
                    headers={"Content-Type": "image/jpeg"},
                    timeout=self._timeout_s,
                )
                if resp.status_code in (404, 405):
                    # Older server without `/predict/binary`: fall back to JSON+base64.
                    self._use_binary = False
                    url = f"{self._base_url}/predict"
                    resp = await self._post_json(client, url, prompt, image_bytes)
            else:
                resp = await self._post_json(client, url, prompt, image_bytes)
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

    async def _post_json(
        self,
        client: httpx.AsyncClient,
        url: str,
        prompt: str,
        image_bytes: bytes,
    ) -> httpx.Response:
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "prompt": prompt,
            "image_base64": image_b64,
            "max_new_tokens": self._max_new_tokens,
            "max_image_size": self._max_image_size,
        }
        return await client.post(url, json=payload, timeout=self._timeout_s)
