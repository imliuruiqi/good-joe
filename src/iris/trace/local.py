"""Local filesystem visual tracer saving clean raw & annotated PNGs, JSONL, HTML, and summary."""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PIL import Image

from iris.core.types import Screenshot, TraceEvent
from iris.trace.annotate import annotate_screenshot as annotate_screenshot
from iris.trace.viewer import generate_markdown_summary, generate_trace_report

_SLUG_STRIP_RE = re.compile(r"[^a-zA-Z0-9\u4e00-\u9fff]+")


def make_run_name(hint: str | None = None, *, max_slug_len: int = 40) -> str:
    """Build a human-readable local-timestamped run directory name.

    Example: `make_run_name("calculate 5 + 5 and get the answer")`
    -> `"20261225_220810_calculate-5-5-and-get-the-answer"`.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not hint:
        return f"run_{ts}"
    slug = _SLUG_STRIP_RE.sub("-", hint.strip().lower()).strip("-")
    if not slug:
        return f"run_{ts}"
    if len(slug) > max_slug_len:
        slug = slug[:max_slug_len].rstrip("-")
    return f"{ts}_{slug}"


class LocalArtifactTracer:
    """Writes `trace.jsonl`, clean raw & annotated PNGs, `report.html`, and `summary.md`."""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        run_name: str | None = None,
        run_hint: str | None = None,
        save_raw_screenshots: bool = True,
        auto_html_report: bool = True,
        max_image_size: int | None = None,
        async_writes: bool = False,
    ) -> None:
        base = Path(output_dir)
        resolved_name = run_name or make_run_name(run_hint)
        self._run_dir = base / resolved_name
        self._save_raw = save_raw_screenshots
        self._auto_html = auto_html_report
        self._max_image_size = max_image_size
        self._async_writes = async_writes
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="iris-trace")
            if async_writes
            else None
        )
        self._pending: list[Future[None]] = []
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._events_path = self._run_dir / "trace.jsonl"

    def _prepare_image_for_disk(self, image: Image.Image) -> Image.Image:
        if self._max_image_size is None or max(image.size) <= self._max_image_size:
            return image
        resized = image.copy()
        resized.thumbnail((self._max_image_size, self._max_image_size), Image.Resampling.BILINEAR)
        return resized

    def flush_sync(self) -> None:
        """Wait for any background trace writes to complete."""
        for fut in self._pending:
            fut.result()
        self._pending.clear()

    async def flush(self) -> None:
        """Asynchronously wait for any background trace writes to complete."""
        if self._pending:
            await asyncio.to_thread(self.flush_sync)

    def close(self) -> None:
        """Flush pending writes and shut down the background writer thread."""
        self.flush_sync()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    @property
    def run_dir(self) -> Path:
        """Directory containing this run's JSONL log, report.html, and annotated screenshots."""
        return self._run_dir

    @property
    def events_path(self) -> Path:
        """Path to the `trace.jsonl` event stream."""
        return self._events_path

    @property
    def report_path(self) -> Path:
        """Path to the interactive `report.html` trace viewer."""
        return self._run_dir / "report.html"

    @property
    def summary_path(self) -> Path:
        """Path to the IDE-readable `summary.md` report."""
        return self._run_dir / "summary.md"

    def _record_sync(
        self,
        event: TraceEvent,
        *,
        screenshot: Screenshot | None,
        after_screenshot: Screenshot | None,
    ) -> None:
        safe_kind = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in event.kind)
        prefix = f"step_{event.step:04d}_{safe_kind}"
        artifacts: dict[str, str] = {}

        if screenshot is not None:
            annotated = annotate_screenshot(
                screenshot,
                point=event.point,
                planner_point=event.planner_point,
                box=event.box,
                label=None,
                succeeded=event.succeeded,
            )
            annotated_path = self._run_dir / f"{prefix}.png"
            self._prepare_image_for_disk(annotated).save(
                annotated_path, format="PNG", compress_level=1
            )
            artifacts["annotated_screenshot"] = annotated_path.name

            if self._save_raw:
                raw_path = self._run_dir / f"{prefix}_raw.png"
                self._prepare_image_for_disk(screenshot.image).save(
                    raw_path, format="PNG", compress_level=1
                )
                artifacts["raw_screenshot"] = raw_path.name

        if after_screenshot is not None:
            after_path = self._run_dir / f"{prefix}_after.png"
            self._prepare_image_for_disk(after_screenshot.image).save(
                after_path, format="PNG", compress_level=1
            )
            artifacts["after_screenshot"] = after_path.name

        enriched = event.model_copy(
            update={"metadata": {**event.metadata, "artifacts": artifacts}}
        )
        with self._events_path.open("a", encoding="utf-8") as handle:
            handle.write(enriched.model_dump_json() + "\n")

        if self._auto_html:
            generate_trace_report(self._run_dir)
            generate_markdown_summary(self._run_dir)

    async def record(
        self,
        event: TraceEvent,
        *,
        screenshot: Screenshot | None = None,
        after_screenshot: Screenshot | None = None,
    ) -> None:
        if self._executor is not None:
            self._pending = [f for f in self._pending if not f.done()]
            self._pending.append(
                self._executor.submit(
                    self._record_sync,
                    event,
                    screenshot=screenshot,
                    after_screenshot=after_screenshot,
                )
            )
            return
        await asyncio.to_thread(
            self._record_sync,
            event,
            screenshot=screenshot,
            after_screenshot=after_screenshot,
        )
