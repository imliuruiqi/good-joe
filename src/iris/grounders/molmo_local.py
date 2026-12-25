"""In-process local MolmoPoint-GUI-8B grounder (zero HTTP/JSON overhead)."""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import cv2
from PIL import Image

from iris.core.config import MolmoProfileKind
from iris.core.errors import GroundingError
from iris.core.geometry import pixel_to_normalized
from iris.core.types import GroundingResult, NormalizedPoint, PixelSize, Screenshot
from iris.grounders.molmo import _select_best_point
from iris.serving.molmo import (
    PointingBackend,
    TransformersMolmoBackend,
    check_local_molmo_dependencies,
    resolve_molmo_profile,
)


def _local_path_exists(raw: str) -> bool:
    return Path(raw).expanduser().exists()


def _resize_pil_fast(screenshot: Screenshot, *, max_size: int) -> tuple[Image.Image, PixelSize]:
    """Resize `screenshot` with OpenCV `INTER_AREA` directly to an RGB PIL Image (no JPEG)."""
    rgb = screenshot.to_rgb_array()
    h, w = rgb.shape[:2]
    if w > max_size or h > max_size:
        if w >= h:
            new_w, new_h = max_size, max(1, round(h * (max_size / float(w))))
        else:
            new_h, new_w = max_size, max(1, round(w * (max_size / float(h))))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        new_w, new_h = w, h
        resized = rgb
    return Image.fromarray(resized, mode="RGB"), PixelSize(width=new_w, height=new_h)


class LocalMolmoGrounder:
    """In-process `Grounder` backed directly by `TransformersMolmoBackend`.

    Best suited for long-lived single-process deployments (e.g., `iris mcp` or a standalone
    Python daemon) where avoiding a separate `iris serve-molmo` process is preferred.
    For short-lived CLI commands or multi-client setups, prefer `MolmoPointHttpGrounder`
    with a resident `iris serve-molmo` server so the ~10 GB GPU model stays warm and shared.
    """

    def __init__(
        self,
        model_path: str | Path = "allenai/MolmoPoint-GUI-8B",
        *,
        profile: MolmoProfileKind = "turbo",
        max_image_size: int = 1024,
        max_new_tokens: int = 48,
        prompt_template: str = "Point to {target}",
        warmup: bool = True,
        backend: PointingBackend | None = None,
    ) -> None:
        settings = resolve_molmo_profile(profile)
        self._require_bnb = settings.quant_backend == "bnb4"
        self._backend: PointingBackend = backend or TransformersMolmoBackend(
            model_path=model_path,
            load_in_4bit=settings.quant_backend == "bnb4",
            cpu_offload=settings.cpu_offload,
            max_crops=settings.max_crops,
            early_stop=settings.early_stop,
            dual_path_int4=settings.dual_path_int4,
            kv_prefix_cache=settings.kv_prefix_cache,
            quant_backend=settings.quant_backend,
            compile_model=settings.compile_model,
            warmup=warmup,
        )
        self._max_image_size = max_image_size
        self._max_new_tokens = max_new_tokens
        self._prompt_template = prompt_template
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def load(self) -> None:
        """Eagerly load the MolmoPoint model onto GPU/CPU."""
        if not self._backend.is_loaded:
            self._backend.load()

    def close(self) -> None:
        """Unload the in-process model and release GPU VRAM."""
        if self._backend.is_loaded:
            self._backend.unload()

    async def aclose(self) -> None:
        """Async counterpart to `close()`, releasing GPU VRAM."""
        if self._backend.is_loaded:
            await asyncio.to_thread(self._backend.unload)

    async def health_check(self) -> bool:
        """Return True if the model is loaded or local dependencies/path are ready."""
        if self._backend.is_loaded:
            return True
        try:
            check_local_molmo_dependencies(require_bitsandbytes=self._require_bnb)
        except GroundingError:
            return False
        raw = self._backend.model_path
        # If it looks like a local filesystem path (drive letter or path prefix), verify it exists.
        if Path(raw).is_absolute() or raw.startswith((".", "~")):
            return await asyncio.to_thread(_local_path_exists, raw)
        return True

    async def locate(
        self,
        screenshot: Screenshot,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
    ) -> GroundingResult:
        start = time.perf_counter()
        prompt = self._prompt_template.format(target=target)
        resized_img, sent_size = _resize_pil_fast(screenshot, max_size=self._max_image_size)

        async with self._get_lock():
            if not self._backend.is_loaded:
                await asyncio.to_thread(self._backend.load)
            resp = await asyncio.to_thread(
                self._backend.predict,
                resized_img,
                prompt,
                max_new_tokens=self._max_new_tokens,
                max_image_size=self._max_image_size,
            )

        if not resp.points:
            raise GroundingError(
                f"Local MolmoPoint returned no points for target {target!r} "
                f"(generated_text={resp.generated_text!r})."
            )

        candidates: list[NormalizedPoint] = []
        for entry in resp.points:
            if len(entry) < 4:
                continue
            raw_x = float(entry[2])
            raw_y = float(entry[3])
            if math.isnan(raw_x) or math.isnan(raw_y):
                continue
            candidates.append(pixel_to_normalized((raw_x, raw_y), sent_size, clamp=True))

        if not candidates:
            raise GroundingError(
                f"Local MolmoPoint points were malformed or NaN for target {target!r}: "
                f"{resp.points!r}"
            )

        chosen = _select_best_point(candidates, hint)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GroundingResult(
            point=chosen,
            confidence=None,
            source="model",
            raw_text=resp.generated_text or None,
            latency_ms=elapsed_ms,
        )
