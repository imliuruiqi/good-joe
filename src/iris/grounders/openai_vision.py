"""OpenAI-compatible Vision Grounder for Holo1.5/2/3.1, UI-Venus, MAI-UI, Qwen-VL, and llama.cpp."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import re
import time
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from iris.core.errors import GroundingError
from iris.core.geometry import clamp01, pixel_to_normalized
from iris.core.types import GroundingResult, NormalizedPoint, Screenshot

GroundingPreset = Literal["holo15", "holo2", "ui_venus", "qwen_vl"]
CoordScale = Literal["pixel", "norm1000", "norm1"]

_PRESET_DEFAULTS: dict[GroundingPreset, tuple[str, CoordScale]] = {
    "holo15": (
        "Localize an element on the GUI image according to my instructions and output "
        "a click position as Click(x, y) with x num pixels from the left edge and y num "
        "pixels from the top edge.\n{target}",
        "pixel",
    ),
    "holo2": (
        "Localize an element on the GUI image according to the provided target and "
        'output a click position as JSON {{"x": x, "y": y}}.\nTarget: {target}',
        "norm1000",
    ),
    "ui_venus": (
        "Output the center point of the position corresponding to the following instruction: "
        "{target}",
        "norm1000",
    ),
    "qwen_vl": (
        "Locate the UI element described below and output its center coordinates as "
        'JSON {{"x": x, "y": y}} in a 0-1000 normalized coordinate system.\nTarget: {target}',
        "norm1000",
    ),
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_XY_RE = re.compile(
    r'"x"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?).*?"y"\s*:\s*(-?[0-9]+(?:\.[0-9]+)?)',
    re.DOTALL,
)
_BBOX_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,'
    r'\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*\]'
)
_PAIR_RE = re.compile(
    r"[\(\[]\s*(-?[0-9]+(?:\.[0-9]+)?)\s*,\s*(-?[0-9]+(?:\.[0-9]+)?)\s*[\)\]]"
)


def parse_grounding_xy(text: str) -> tuple[float, float] | None:
    """Extract `(x, y)` coordinates from common VLM grounding response formats."""
    cleaned = _THINK_RE.sub("", text).strip()

    # 1. Explicit JSON {"x": ..., "y": ...}
    match_xy = _JSON_XY_RE.search(cleaned)
    if match_xy:
        return float(match_xy.group(1)), float(match_xy.group(2))

    # 2. Bounding box {"bbox_2d": [x1, y1, x2, y2]} -> center point
    match_bbox = _BBOX_RE.search(cleaned)
    if match_bbox:
        x1, y1, x2, y2 = (float(match_bbox.group(i)) for i in range(1, 5))
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    # 3. Click(x, y) / (x, y) / [x, y]
    match_pair = _PAIR_RE.search(cleaned)
    if match_pair:
        return float(match_pair.group(1)), float(match_pair.group(2))

    # 4. Try plain JSON object fallback
    with contextlib.suppress(ValueError, TypeError):
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "x" in parsed and "y" in parsed:
            return float(parsed["x"]), float(parsed["y"])
        if isinstance(parsed, list) and len(parsed) == 2:
            return float(parsed[0]), float(parsed[1])

    return None


def _normalize_local_http_url(base_url: str) -> str:
    """Rewrite `http://localhost` to `http://127.0.0.1` to avoid Windows IPv6 fallback delay."""
    cleaned = base_url.rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.scheme == "http" and parsed.hostname == "localhost":
        netloc = f"127.0.0.1:{parsed.port}" if parsed.port is not None else "127.0.0.1"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return cleaned


def _chat_completions_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped
    if stripped.endswith("/v1"):
        return f"{stripped}/chat/completions"
    return f"{stripped}/v1/chat/completions"


def _models_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/v1"):
        return f"{stripped}/models"
    return f"{stripped}/v1/models"


class OpenAIVisionGrounder:
    """Grounder client for any OpenAI-compatible Vision Chat Completions endpoint.

    Works seamlessly with local `llama-server` (llama.cpp GGUF on Windows), `vLLM`,
    `Ollama`, or local Transformers servers hosting lightweight GUI models such as
    `Holo1.5-3B`, `Holo2-4B`, `Holo-3.1-0.8B/4B`, `MAI-UI-2B`, and `UI-Venus-1.5-2B`.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080/v1",
        *,
        model: str = "Hcompany/Holo1.5-3B",
        preset: GroundingPreset = "holo15",
        coord_scale: CoordScale | None = None,
        prompt_template: str | None = None,
        api_key: str | None = None,
        max_image_size: int = 1024,
        max_tokens: int = 48,
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        jpeg_quality: int = 90,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        default_prompt, default_scale = _PRESET_DEFAULTS[preset]
        self._base_url = _normalize_local_http_url(base_url)
        self._model = model
        self._preset = preset
        self._prompt_template = prompt_template or default_prompt
        self._coord_scale: CoordScale = coord_scale or default_scale
        self._api_key = api_key
        self._max_image_size = max_image_size
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._timeout_s = timeout_s
        self._jpeg_quality = jpeg_quality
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

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def health_check(self) -> bool:
        """Return True if the OpenAI-compatible server responds on `/v1/models` or `/health`."""
        models_url = _models_url(self._base_url)
        health_url = f"{self._base_url.removesuffix('/v1')}/health"

        async def _probe(client: httpx.AsyncClient) -> bool:
            resp = await client.get(models_url, headers=self._headers(), timeout=5.0)
            if resp.status_code == 200:
                return True
            fallback = await client.get(health_url, headers=self._headers(), timeout=5.0)
            return fallback.status_code == 200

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
        _ = hint
        start = time.perf_counter()
        image_bytes, sent_size = screenshot.resize_jpeg(
            max_size=self._max_image_size,
            quality=self._jpeg_quality,
        )
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = self._prompt_template.format(target=target)

        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }

        url = _chat_completions_url(self._base_url)
        try:
            resp = await self._get_client().post(
                url, json=payload, headers=self._headers(), timeout=self._timeout_s
            )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
        except httpx.HTTPError as exc:
            raise GroundingError(
                f"OpenAI vision grounder request to {url} failed for target {target!r}: {exc}"
            ) from exc
        except ValueError as exc:
            raise GroundingError(
                f"OpenAI vision grounder returned non-JSON response for target {target!r}: {exc}"
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GroundingError(
                f"OpenAI vision grounder returned no choices for target {target!r}: {data!r}"
            )
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        content = str(message.get("content", "")).strip()

        xy = parse_grounding_xy(content)
        if xy is None:
            raise GroundingError(
                f"Could not parse coordinates for target {target!r} from response: {content!r}"
            )

        raw_x, raw_y = xy
        if raw_x < 0 or raw_y < 0:
            raise GroundingError(
                f"Target {target!r} reported as not found/infeasible (coords={xy!r})."
            )

        if self._coord_scale == "pixel":
            point = pixel_to_normalized((raw_x, raw_y), sent_size, clamp=True)
        elif self._coord_scale == "norm1000":
            point = NormalizedPoint(
                x=clamp01(raw_x / 1000.0),
                y=clamp01(raw_y / 1000.0),
            )
        else:
            point = NormalizedPoint(x=clamp01(raw_x), y=clamp01(raw_y))

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GroundingResult(
            point=point,
            confidence=None,
            source="model",
            raw_text=content,
            latency_ms=elapsed_ms,
        )
