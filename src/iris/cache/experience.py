"""Local-first semantic experience memory for reusing verified multi-step trajectories."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from pathlib import Path

from iris.core.types import ExperienceRecord, ExperienceStep, StepRecord

_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_goal(text: str) -> set[str]:
    """Extract normalized word tokens and CJK unigrams/bigrams for bilingual matching."""
    lower = text.lower()
    tokens: set[str] = set(_WORD_RE.findall(lower))
    for run in _CJK_RUN_RE.findall(lower):
        for ch in run:
            tokens.add(ch)
        for idx in range(len(run) - 1):
            tokens.add(run[idx : idx + 2])
    return tokens


def compute_goal_similarity(a: str, b: str) -> float:
    """Compute Jaccard + overlap similarity in `[0.0, 1.0]` between two goal descriptions."""
    ta = tokenize_goal(a)
    tb = tokenize_goal(b)
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    if inter == 0:
        return 0.0
    union = len(ta | tb)
    jaccard = inter / float(union)
    overlap = inter / float(min(len(ta), len(tb)))
    return 0.6 * jaccard + 0.4 * overlap


def distill_experience_steps(records: Sequence[StepRecord]) -> list[ExperienceStep]:
    """Convert executed `StepRecord`s into compact `ExperienceStep`s (skipping failed steps)."""
    distilled: list[ExperienceStep] = []
    for rec in records:
        if rec.plan is None or not rec.result.succeeded:
            continue
        if rec.plan.action in ("finish", "fail"):
            continue
        distilled.append(
            ExperienceStep(
                action=rec.plan.action,
                target_description=rec.plan.target_description,
                keys=list(rec.plan.keys),
                scroll_delta_y=rec.plan.scroll_delta_y,
                expected_outcome=rec.plan.expected_outcome,
            )
        )
    return distilled


def format_experiences_for_prompt(experiences: Sequence[ExperienceRecord]) -> str:
    """Format retrieved past experiences into a compact, token-efficient planner hint."""
    if not experiences:
        return ""
    blocks: list[str] = [
        "Relevant past successful trajectories (use as guidance, verify on screen):"
    ]
    for idx, exp in enumerate(experiences, start=1):
        step_parts: list[str] = []
        for s_idx, step in enumerate(exp.steps, start=1):
            if step.action == "press" and step.keys:
                desc = f"press({'+'.join(step.keys)})"
            elif step.action == "scroll":
                desc = f"scroll({step.scroll_delta_y})"
            elif step.target_description:
                desc = f"{step.action}({step.target_description!r})"
            else:
                desc = step.action
            step_parts.append(f"{s_idx}. {desc}")
        steps_str = " -> ".join(step_parts) if step_parts else "(no actions)"
        blocks.append(f"- Past Goal #{idx} ({exp.goal!r}, x{exp.success_count}): {steps_str}")
    return "\n".join(blocks)


class NoOpExperienceStore:
    """Null-object `ExperienceStore` used when semantic experience memory is disabled."""

    async def retrieve(
        self,
        goal: str,
        *,
        limit: int = 2,
        driver_name: str | None = None,
    ) -> list[ExperienceRecord]:
        _ = (goal, limit, driver_name)
        return []

    async def store(self, record: ExperienceRecord) -> None:
        _ = record

    async def clear(self) -> None:
        return None


class LocalExperienceStore:
    """Disk-backed JSONL semantic experience memory with bilingual EN/CJK retrieval."""

    def __init__(
        self,
        experience_dir: Path | str = Path(".iris_experience"),
        *,
        min_similarity: float = 0.28,
        max_records: int = 200,
    ) -> None:
        self._dir = Path(experience_dir)
        self._file = self._dir / "experiences.jsonl"
        self._min_similarity = min_similarity
        self._max_records = max_records

    @property
    def store_path(self) -> Path:
        return self._file

    def _load_sync(self) -> list[ExperienceRecord]:
        if not self._file.exists():
            return []
        records: list[ExperienceRecord] = []
        for line in self._file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(ExperienceRecord.model_validate_json(stripped))
            except Exception:
                continue
        return records

    def _save_sync(self, records: Sequence[ExperienceRecord]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        trimmed = list(records)[-self._max_records :]
        payload = "\n".join(rec.model_dump_json() for rec in trimmed)
        self._file.write_text(payload + ("\n" if payload else ""), encoding="utf-8")

    def _retrieve_sync(
        self,
        goal: str,
        *,
        limit: int,
        driver_name: str | None,
    ) -> list[ExperienceRecord]:
        if limit <= 0:
            return []
        scored: list[tuple[float, int, ExperienceRecord]] = []
        for rec in self._load_sync():
            if driver_name and rec.driver_name != "unknown" and rec.driver_name != driver_name:
                continue
            score = compute_goal_similarity(goal, rec.goal)
            if score >= self._min_similarity:
                scored.append((score, rec.success_count, rec))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:limit]]

    def _store_sync(self, record: ExperienceRecord) -> None:
        if not record.steps:
            return
        records = self._load_sync()
        norm_goal = record.goal.strip().lower()
        updated = False
        new_records: list[ExperienceRecord] = []
        for existing in records:
            if (
                existing.goal.strip().lower() == norm_goal
                and existing.driver_name == record.driver_name
            ):
                new_records.append(
                    record.model_copy(update={"success_count": existing.success_count + 1})
                )
                updated = True
            else:
                new_records.append(existing)
        if not updated:
            new_records.append(record)
        self._save_sync(new_records)

    def _clear_sync(self) -> None:
        if self._file.exists():
            self._file.unlink()

    async def retrieve(
        self,
        goal: str,
        *,
        limit: int = 2,
        driver_name: str | None = None,
    ) -> list[ExperienceRecord]:
        return await asyncio.to_thread(
            self._retrieve_sync, goal, limit=limit, driver_name=driver_name
        )

    async def store(self, record: ExperienceRecord) -> None:
        await asyncio.to_thread(self._store_sync, record)

    async def clear(self) -> None:
        await asyncio.to_thread(self._clear_sync)
