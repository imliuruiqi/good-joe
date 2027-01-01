"""In-process local MolmoPoint-GUI-8B grounder (zero HTTP/JSON overhead)."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
from PIL import Image

from joe.core.config import MolmoProfileKind
from joe.core.errors import GroundingError
from joe.core.geometry import pixel_to_normalized
from joe.core.types import GroundingResult, NormalizedPoint, PixelSize, Screenshot
from joe.grounders.molmo import _select_best_point
from joe.serving.molmo import (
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

    Best suited for long-lived single-process deployments (e.g., `joe mcp` or a standalone
    Python daemon) where avoiding a separate `joe serve-molmo` process is preferred.
    For short-lived CLI commands or multi-client setups, prefer `MolmoPointHttpGrounder`
    with a resident `joe serve-molmo` server so the ~10 GB GPU model stays warm and shared.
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

    async def prefetch(self, screenshot: Screenshot) -> str | None:
        """Speculatively pre-encode `screenshot` into the in-process KV-prefix cache."""
        prefill_fn = getattr(self._backend, "prefill_image", None)
        if not callable(prefill_fn):
            return None
        resized_img, _ = _resize_pil_fast(screenshot, max_size=self._max_image_size)
        try:
            async with self._get_lock():
                if not self._backend.is_loaded:
                    await asyncio.to_thread(self._backend.load)
                resp = await asyncio.to_thread(
                    prefill_fn,
                    resized_img,
                    max_image_size=self._max_image_size,
                )
            image_hash = getattr(resp, "image_hash", None)
            return str(image_hash) if isinstance(image_hash, str) and image_hash else None
        except Exception:
            return None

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

    async def locate_batch(
        self,
        screenshot: Screenshot,
        targets: Sequence[str],
        *,
        hints: Sequence[NormalizedPoint | None] | None = None,
    ) -> list[GroundingResult]:
        """Locate multiple targets on the same `screenshot` in one batched GPU decode pass."""
        target_list = list(targets)
        hint_list: list[NormalizedPoint | None] = (
            list(hints) if hints is not None else [None] * len(target_list)
        )
        batch_fn = getattr(self._backend, "predict_batch", None)
        if len(target_list) <= 1 or not callable(batch_fn):
            return [
                await self.locate(screenshot, t, hint=h)
                for t, h in zip(target_list, hint_list, strict=True)
            ]

        start = time.perf_counter()
        prompts = [self._prompt_template.format(target=t) for t in target_list]
        resized_img, sent_size = _resize_pil_fast(screenshot, max_size=self._max_image_size)
        async with self._get_lock():
            if not self._backend.is_loaded:
                await asyncio.to_thread(self._backend.load)
            resp = await asyncio.to_thread(
                batch_fn,
                resized_img,
                prompts,
                max_new_tokens=self._max_new_tokens,
                max_image_size=self._max_image_size,
            )

        if resp is None or len(resp.results) != len(target_list):
            raise GroundingError("Local MolmoPoint batch prediction returned incomplete results.")

        per_item_ms = ((time.perf_counter() - start) * 1000.0) / len(target_list)
        out: list[GroundingResult] = []
        for item, target, hint in zip(resp.results, target_list, hint_list, strict=True):
            candidates: list[NormalizedPoint] = []
            for entry in item.points:
                if len(entry) < 4:
                    continue
                raw_x, raw_y = float(entry[2]), float(entry[3])
                if math.isnan(raw_x) or math.isnan(raw_y):
                    continue
                candidates.append(pixel_to_normalized((raw_x, raw_y), sent_size, clamp=True))
            if not candidates:
                raise GroundingError(
                    f"Local MolmoPoint batch returned no valid points for target {target!r} "
                    f"(generated_text={item.generated_text!r})."
                )
            out.append(
                GroundingResult(
                    point=_select_best_point(candidates, hint),
                    confidence=None,
                    source="model",
                    raw_text=item.generated_text or None,
                    latency_ms=per_item_ms,
                )
            )
        return out
