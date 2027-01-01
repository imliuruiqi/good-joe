"""HTTP grounder adapter for locally or remotely served MolmoPoint-GUI-8B."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from joe.core.errors import GroundingError
from joe.core.geometry import pixel_to_normalized
from joe.core.types import GroundingResult, NormalizedPoint, PixelSize, Screenshot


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
       allowing exact conversion to Joe `[0.0, 1.0]` normalized coordinates.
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
        self._supports_prefetch = binary_transport
        self._supports_cached_predict = True
        self._supports_batch = True
        self._prefetched: OrderedDict[str, tuple[str, PixelSize]] = OrderedDict()
        self._external_client = client
        self._owned_client: httpx.AsyncClient | None = None
        self._owned_loop: asyncio.AbstractEventLoop | None = None

    def _remember_prefetched(
        self, jpeg_key: str, server_hash: str, sent_size: PixelSize
    ) -> None:
        self._prefetched[jpeg_key] = (server_hash, sent_size)
        self._prefetched.move_to_end(jpeg_key)
        while len(self._prefetched) > 8:
            self._prefetched.popitem(last=False)

    async def prefetch(self, screenshot: Screenshot) -> str | None:
        """Speculatively pre-encode `screenshot` on the MolmoPoint server (best-effort)."""
        if not self._supports_prefetch:
            return None
        image_bytes, sent_size = screenshot.resize_jpeg(
            max_size=self._max_image_size,
            quality=self._jpeg_quality,
        )
        jpeg_key = hashlib.sha256(image_bytes).hexdigest()
        existing = self._prefetched.get(jpeg_key)
        if existing is not None:
            self._prefetched.move_to_end(jpeg_key)
            return existing[0]

        client = self._get_client()
        url = f"{self._base_url}/prefill/binary"
        try:
            resp = await client.post(
                url,
                params={"max_image_size": self._max_image_size},
                content=image_bytes,
                headers={"Content-Type": "image/jpeg"},
                timeout=self._timeout_s,
            )
            if resp.status_code in (404, 405, 501):
                self._supports_prefetch = False
                return None
            if resp.status_code != 200:
                return None
            data: dict[str, Any] = resp.json()
            server_hash = data.get("image_hash")
            if isinstance(server_hash, str) and server_hash:
                self._remember_prefetched(jpeg_key, server_hash, sent_size)
                return server_hash
            return None
        except (httpx.HTTPError, ValueError):
            return None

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

    async def _try_cached_predict(
        self,
        *,
        client: httpx.AsyncClient,
        jpeg_key: str,
        prompt: str,
        target: str,
    ) -> dict[str, Any] | None:
        if not self._supports_cached_predict:
            return None
        cached_entry = self._prefetched.get(jpeg_key)
        if cached_entry is None:
            return None
        server_hash, _ = cached_entry
        cached_url = f"{self._base_url}/predict/cached"
        try:
            resp = await client.post(
                cached_url,
                json={
                    "image_hash": server_hash,
                    "prompt": prompt,
                    "max_new_tokens": self._max_new_tokens,
                },
                timeout=self._timeout_s,
            )
            if resp.status_code == 200:
                return dict(resp.json())
            if resp.status_code == 404:
                self._prefetched.pop(jpeg_key, None)
                return None
            if resp.status_code in (405, 501):
                self._supports_cached_predict = False
                return None
            resp.raise_for_status()
            return None
        except httpx.HTTPError as exc:
            raise GroundingError(
                f"MolmoPoint server request to {cached_url} failed for target {target!r}: {exc}"
            ) from exc
        except ValueError as exc:
            raise GroundingError(
                f"MolmoPoint server returned non-JSON response for target {target!r}: {exc}"
            ) from exc

    async def _post_image_predict(
        self,
        *,
        client: httpx.AsyncClient,
        prompt: str,
        target: str,
        image_bytes: bytes,
    ) -> dict[str, Any]:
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
            return dict(resp.json())
        except httpx.HTTPError as exc:
            raise GroundingError(
                f"MolmoPoint server request to {url} failed for target {target!r}: {exc}"
            ) from exc
        except ValueError as exc:
            raise GroundingError(
                f"MolmoPoint server returned non-JSON response for target {target!r}: {exc}"
            ) from exc

    @staticmethod
    def _parse_locate_result(
        *,
        data: dict[str, Any],
        target: str,
        sent_size: PixelSize,
        hint: NormalizedPoint | None,
        elapsed_ms: float,
    ) -> GroundingResult:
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
        raw_text = data.get("generated_text")
        return GroundingResult(
            point=chosen,
            confidence=None,
            source="model",
            raw_text=str(raw_text) if raw_text is not None else None,
            latency_ms=elapsed_ms,
        )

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
        jpeg_key = hashlib.sha256(image_bytes).hexdigest()
        prompt = self._prompt_template.format(target=target)
        client = self._get_client()

        data = await self._try_cached_predict(
            client=client, jpeg_key=jpeg_key, prompt=prompt, target=target
        )
        if data is None:
            data = await self._post_image_predict(
                client=client, prompt=prompt, target=target, image_bytes=image_bytes
            )
            resp_hash = data.get("image_hash")
            if isinstance(resp_hash, str) and resp_hash:
                self._remember_prefetched(jpeg_key, resp_hash, sent_size)

        return self._parse_locate_result(
            data=data,
            target=target,
            sent_size=sent_size,
            hint=hint,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )

    async def _try_cached_batch(
        self,
        *,
        client: httpx.AsyncClient,
        jpeg_key: str,
        prompts: list[str],
    ) -> tuple[dict[str, Any] | None, bool]:
        if not self._supports_cached_predict:
            return None, True
        cached_entry = self._prefetched.get(jpeg_key)
        if cached_entry is None:
            return None, True
        server_hash, _ = cached_entry
        url = f"{self._base_url}/predict/batch"
        resp = await client.post(
            url,
            json={
                "prompts": prompts,
                "image_hash": server_hash,
                "max_new_tokens": self._max_new_tokens,
            },
            timeout=self._timeout_s,
        )
        if resp.status_code == 200:
            return dict(resp.json()), True
        if resp.status_code == 404:
            self._prefetched.pop(jpeg_key, None)
            return None, True
        if resp.status_code in (405, 501):
            self._supports_batch = False
            return None, False
        resp.raise_for_status()
        return None, True

    async def locate_batch(
        self,
        screenshot: Screenshot,
        targets: Sequence[str],
        *,
        hints: Sequence[NormalizedPoint | None] | None = None,
    ) -> list[GroundingResult]:
        """Locate multiple targets on the same `screenshot` in one batched server call."""
        target_list = list(targets)
        hint_list: list[NormalizedPoint | None] = (
            list(hints) if hints is not None else [None] * len(target_list)
        )
        if len(target_list) <= 1 or not self._supports_batch:
            return [
                await self.locate(screenshot, t, hint=h)
                for t, h in zip(target_list, hint_list, strict=True)
            ]

        start = time.perf_counter()
        image_bytes, sent_size = screenshot.resize_jpeg(
            max_size=self._max_image_size,
            quality=self._jpeg_quality,
        )
        jpeg_key = hashlib.sha256(image_bytes).hexdigest()
        prompts = [self._prompt_template.format(target=t) for t in target_list]
        client = self._get_client()

        data: dict[str, Any] | None = None
        try:
            data, batch_supported = await self._try_cached_batch(
                client=client, jpeg_key=jpeg_key, prompts=prompts
            )
            if not batch_supported:
                return [
                    await self.locate(screenshot, t, hint=h)
                    for t, h in zip(target_list, hint_list, strict=True)
                ]
            if data is None:
                url = f"{self._base_url}/predict/batch/binary"
                resp = await client.post(
                    url,
                    params={
                        "prompt": prompts,
                        "max_new_tokens": self._max_new_tokens,
                        "max_image_size": self._max_image_size,
                    },
                    content=image_bytes,
                    headers={"Content-Type": "image/jpeg"},
                    timeout=self._timeout_s,
                )
                if resp.status_code in (404, 405, 501):
                    self._supports_batch = False
                    return [
                        await self.locate(screenshot, t, hint=h)
                        for t, h in zip(target_list, hint_list, strict=True)
                    ]
                resp.raise_for_status()
                data = dict(resp.json())
                resp_hash = data.get("image_hash")
                if isinstance(resp_hash, str) and resp_hash:
                    self._remember_prefetched(jpeg_key, resp_hash, sent_size)
        except (httpx.HTTPError, ValueError) as exc:
            raise GroundingError(
                f"MolmoPoint batch request failed for {len(target_list)} targets: {exc}"
            ) from exc

        raw_results = data.get("results")
        if not isinstance(raw_results, list) or len(raw_results) != len(target_list):
            raise GroundingError("MolmoPoint batch server returned mismatched result count.")

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        per_item_ms = elapsed_ms / max(1, len(target_list))
        return [
            self._parse_locate_result(
                data=item_data,
                target=t,
                sent_size=sent_size,
                hint=h,
                elapsed_ms=per_item_ms,
            )
            for item_data, t, h in zip(raw_results, target_list, hint_list, strict=True)
        ]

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
