"""Local visual template-matching cache for accelerating repeated GUI actions."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from iris.core.config import CacheConfig
from iris.core.geometry import normalized_to_pixel, pixel_to_normalized
from iris.core.types import GroundingResult, NormalizedPoint, PixelPoint, Screenshot


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    key: str
    point: NormalizedPoint
    offset_x: int
    offset_y: int
    patch_rgb: NDArray[np.uint8]


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.strip().lower().encode("utf-8")).hexdigest()[:24]


class VisualPatchCache:
    """Caches `(target_description -> last normalized point + local visual patch)`.

    On lookup, performs fast normalized cross-correlation (`cv2.TM_CCOEFF_NORMED`) within
    a configurable margin around the previously observed coordinate. Returns a `GroundingResult`
    with `source="cache"` when similarity meets the configured threshold, avoiding model calls.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        *,
        config: CacheConfig | None = None,
    ) -> None:
        base_cfg = config or CacheConfig(enabled=True)
        if cache_dir is not None:
            base_cfg = base_cfg.model_copy(update={"cache_dir": Path(cache_dir), "enabled": True})
        self._config = base_cfg
        self._cache_dir: Path | None = self._config.cache_dir if self._config.enabled else None
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: dict[str, _CacheEntry] = {}

    def _entry_paths(self, key_hash: str) -> tuple[Path, Path]:
        assert self._cache_dir is not None
        return (
            self._cache_dir / f"{key_hash}.json",
            self._cache_dir / f"{key_hash}.png",
        )

    def _load_from_disk(self, key: str) -> _CacheEntry | None:
        if self._cache_dir is None:
            return None
        key_hash = _hash_key(key)
        meta_path, img_path = self._entry_paths(key_hash)
        if not (meta_path.exists() and img_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            with Image.open(img_path) as img:
                patch_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            entry = _CacheEntry(
                key=key,
                point=NormalizedPoint(x=float(meta["x"]), y=float(meta["y"])),
                offset_x=int(meta["offset_x"]),
                offset_y=int(meta["offset_y"]),
                patch_rgb=patch_rgb,
            )
            self._memory[key_hash] = entry
            return entry
        except (OSError, ValueError, KeyError):
            return None

    def _save_to_disk(self, key_hash: str, entry: _CacheEntry) -> None:
        if self._cache_dir is None:
            return
        meta_path, img_path = self._entry_paths(key_hash)
        meta = {
            "key": entry.key,
            "x": entry.point.x,
            "y": entry.point.y,
            "offset_x": entry.offset_x,
            "offset_y": entry.offset_y,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        Image.fromarray(entry.patch_rgb, mode="RGB").save(img_path, format="PNG")

    def _store_sync(self, screenshot: Screenshot, key: str, point: NormalizedPoint) -> None:
        rgb = screenshot.to_rgb_array()
        height, width = rgb.shape[:2]
        px = normalized_to_pixel(point, screenshot.size)
        radius = self._config.patch_radius_px

        x1 = max(0, px.x - radius)
        y1 = max(0, px.y - radius)
        x2 = min(width, px.x + radius + 1)
        y2 = min(height, px.y + radius + 1)

        patch = rgb[y1:y2, x1:x2].copy()
        if patch.shape[0] < 4 or patch.shape[1] < 4:
            return

        # Skip storing completely flat/uniform patches that cannot be reliably template-matched
        if float(np.std(patch)) < 1.0:
            return

        entry = _CacheEntry(
            key=key,
            point=point,
            offset_x=px.x - x1,
            offset_y=px.y - y1,
            patch_rgb=patch,
        )
        key_hash = _hash_key(key)
        self._memory[key_hash] = entry
        self._save_to_disk(key_hash, entry)

    def _lookup_sync(self, screenshot: Screenshot, key: str) -> GroundingResult | None:
        start = time.perf_counter()
        key_hash = _hash_key(key)
        entry = self._memory.get(key_hash)
        if entry is None:
            entry = self._load_from_disk(key)
        if entry is None:
            return None

        rgb = screenshot.to_rgb_array()
        scr_h, scr_w = rgb.shape[:2]
        patch_h, patch_w = entry.patch_rgb.shape[:2]
        if patch_h > scr_h or patch_w > scr_w:
            return None

        last_px = normalized_to_pixel(entry.point, screenshot.size)
        margin_x = max(patch_w, round(scr_w * self._config.search_margin_ratio))
        margin_y = max(patch_h, round(scr_h * self._config.search_margin_ratio))

        rx1 = max(0, last_px.x - margin_x)
        ry1 = max(0, last_px.y - margin_y)
        rx2 = min(scr_w, last_px.x + margin_x)
        ry2 = min(scr_h, last_px.y + margin_y)

        if (rx2 - rx1) < patch_w or (ry2 - ry1) < patch_h:
            rx1, ry1, rx2, ry2 = 0, 0, scr_w, scr_h

        roi = rgb[ry1:ry2, rx1:rx2]
        # Skip degenerate flat search regions
        if float(np.std(roi)) < 1.0:
            return None

        result = cv2.matchTemplate(roi, entry.patch_rgb, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        score = float(max_val)
        if score < self._config.similarity_threshold:
            return None

        matched_x = rx1 + int(max_loc[0]) + entry.offset_x
        matched_y = ry1 + int(max_loc[1]) + entry.offset_y
        matched_norm = pixel_to_normalized(
            PixelPoint(x=matched_x, y=matched_y),
            screenshot.size,
            clamp=True,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return GroundingResult(
            point=matched_norm,
            confidence=min(1.0, max(0.0, score)),
            source="cache",
            latency_ms=elapsed_ms,
        )

    def _invalidate_sync(self, key: str) -> None:
        key_hash = _hash_key(key)
        self._memory.pop(key_hash, None)
        if self._cache_dir is not None:
            meta_path, img_path = self._entry_paths(key_hash)
            meta_path.unlink(missing_ok=True)
            img_path.unlink(missing_ok=True)

    async def lookup(
        self,
        screenshot: Screenshot,
        key: str,
    ) -> GroundingResult | None:
        return await asyncio.to_thread(self._lookup_sync, screenshot, key)

    async def store(
        self,
        screenshot: Screenshot,
        key: str,
        point: NormalizedPoint,
    ) -> None:
        await asyncio.to_thread(self._store_sync, screenshot, key, point)

    async def invalidate(self, key: str) -> None:
        await asyncio.to_thread(self._invalidate_sync, key)
