"""Dependency-assembly factories for `AsyncPrimitives` and `AsyncAgent`."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from iris.cache.experience import LocalExperienceStore
from iris.cache.visual import VisualPatchCache
from iris.core.config import IrisConfig
from iris.core.protocols import (
    ActionCache,
    ConfirmationHook,
    Driver,
    ExperienceStore,
    Grounder,
    Tracer,
    VisionProvider,
)
from iris.drivers import create_driver
from iris.engine.agent import AsyncAgent
from iris.engine.memory import SlidingWindowMemory
from iris.engine.primitives import AsyncPrimitives
from iris.grounders import create_grounder
from iris.grounders.cached import CachingGrounder
from iris.trace.local import LocalArtifactTracer

if TYPE_CHECKING:
    from pydantic_ai.models import Model


def _resolve_vision(
    vision: VisionProvider | str | Model | None,
    *,
    thinking_budget: int | None,
) -> VisionProvider | None:
    if vision is None:
        return None
    if isinstance(vision, str) or not hasattr(vision, "plan_step"):
        from iris.vision.pydantic_ai import PydanticAIVisionProvider

        return PydanticAIVisionProvider(vision, thinking_budget=thinking_budget)
    return cast("VisionProvider", vision)


def build_primitives(
    *,
    driver: Driver | None = None,
    grounder: Grounder | str | None = None,
    vision: VisionProvider | str | Model | None = None,
    cache: ActionCache | Path | str | None = None,
    tracer: Tracer | Path | str | None = None,
    trace_run_name: str | None = None,
    confirmation_hook: ConfirmationHook | None = None,
    config: IrisConfig | None = None,
) -> AsyncPrimitives:
    """Assemble an `AsyncPrimitives` instance from ergonomic configs or explicit Protocols."""
    resolved_config = config or IrisConfig()
    resolved_driver = driver or create_driver(
        resolved_config.driver_kind,
        config=resolved_config.driver,
        adb_serial=resolved_config.adb_serial,
        adb_path=resolved_config.adb_path,
        adb_server_port=resolved_config.adb_server_port,
        rdp=resolved_config.rdp,
        remote=resolved_config.remote,
    )

    resolved_grounder: Grounder | None = (
        create_grounder(resolved_config, base_url=grounder)
        if isinstance(grounder, str)
        else grounder
    )
    resolved_cache: ActionCache | None = (
        VisualPatchCache(cache_dir=cache) if isinstance(cache, (str, Path)) else cache
    )
    if resolved_grounder is not None and resolved_cache is not None:
        resolved_grounder = CachingGrounder(resolved_grounder, resolved_cache)

    resolved_vision = _resolve_vision(
        vision,
        thinking_budget=resolved_config.vision_thinking_budget,
    )
    resolved_tracer: Tracer | None = (
        LocalArtifactTracer(
            tracer,
            run_name=trace_run_name,
            max_image_size=resolved_config.trace.max_image_size,
            async_writes=resolved_config.trace.async_writes,
        )
        if isinstance(tracer, (str, Path))
        else tracer
    )

    return AsyncPrimitives(
        driver=resolved_driver,
        grounder=resolved_grounder,
        vision=resolved_vision,
        tracer=resolved_tracer,
        confirmation_hook=confirmation_hook,
        config=resolved_config,
    )


def build_agent(
    *,
    driver: Driver | None = None,
    grounder: Grounder | str | None = None,
    vision: VisionProvider | str | Model | None = None,
    cache: ActionCache | Path | str | None = None,
    tracer: Tracer | Path | str | None = None,
    trace_run_name: str | None = None,
    experience: ExperienceStore | Path | str | None = None,
    confirmation_hook: ConfirmationHook | None = None,
    config: IrisConfig | None = None,
    memory: SlidingWindowMemory | None = None,
) -> AsyncAgent:
    """Assemble an `AsyncAgent` from ergonomic configs or explicit Protocols."""
    primitives = build_primitives(
        driver=driver,
        grounder=grounder,
        vision=vision,
        cache=cache,
        tracer=tracer,
        trace_run_name=trace_run_name,
        confirmation_hook=confirmation_hook,
        config=config,
    )
    resolved_exp: ExperienceStore | None = (
        LocalExperienceStore(experience) if isinstance(experience, (str, Path)) else experience
    )
    return AsyncAgent(
        driver=primitives.driver,
        grounder=primitives.grounder,
        vision=primitives.vision,
        tracer=primitives.tracer,
        confirmation_hook=confirmation_hook,
        config=primitives.config,
        memory=memory,
        experience_store=resolved_exp,
    )
