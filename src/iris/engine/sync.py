"""Synchronous facades (`Iris`, `Agent`) and module-level stateless API."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import time
from collections.abc import Callable, Coroutine, Iterator, Sequence
from pathlib import Path
from typing import Any, Self

from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_ai.models import Model

from iris.cache.experience import LocalExperienceStore
from iris.cache.visual import VisualPatchCache
from iris.core.config import IrisConfig
from iris.core.errors import IrisError
from iris.core.protocols import (
    ActionCache,
    ConfirmationHook,
    Driver,
    ExperienceStore,
    Grounder,
    Tracer,
    VisionProvider,
)
from iris.core.types import (
    ActionResult,
    GroundingResult,
    MouseButton,
    NormalizedPoint,
    Screenshot,
    StepRecord,
    TaskResult,
)
from iris.drivers import (
    close_process,
    create_driver,
    focus_window,
    get_window_rect,
    is_process_running,
    launch_app,
)
from iris.engine.agent import AsyncAgent
from iris.engine.memory import SlidingWindowMemory
from iris.engine.primitives import AsyncPrimitives
from iris.grounders import create_grounder
from iris.grounders.cached import CachingGrounder
from iris.trace.local import LocalArtifactTracer
from iris.vision.pydantic_ai import PydanticAIVisionProvider


def run_sync[TResult](coro: Coroutine[Any, Any, TResult]) -> TResult:
    """Execute an async coroutine synchronously, guarding against active event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise IrisError(
        "Cannot call synchronous Iris API inside a running asyncio event loop. "
        "Use `AsyncPrimitives` / `AsyncAgent` with `await` instead."
    )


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

    resolved_vision: VisionProvider | None = (
        PydanticAIVisionProvider(
            vision,
            thinking_budget=resolved_config.vision_thinking_budget,
        )
        if isinstance(vision, (str, Model))
        else vision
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


class _SyncEngineBase[TEngine: (AsyncPrimitives, AsyncAgent)]:
    """Shared synchronous primitive forwarding methods for `Iris` and `Agent`."""

    _async: TEngine

    def screenshot(self) -> Screenshot:
        return run_sync(self._async.screenshot())

    def ground(
        self,
        target: str,
        *,
        hint: NormalizedPoint | None = None,
        screenshot: Screenshot | None = None,
    ) -> GroundingResult:
        return run_sync(self._async.ground(target, hint=hint, screenshot=screenshot))

    def _bind(self, result: ActionResult) -> ActionResult:
        return result.bind_expect(self.expect)

    def click(
        self,
        target: str | NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        hint: NormalizedPoint | None = None,
        verify_change: bool = False,
    ) -> ActionResult:
        return self._bind(
            run_sync(
                self._async.click(
                    target, button=button, clicks=clicks, hint=hint, verify_change=verify_change
                )
            )
        )

    def double_click(
        self,
        target: str | NormalizedPoint,
        *,
        hint: NormalizedPoint | None = None,
        verify_change: bool = False,
    ) -> ActionResult:
        return self._bind(
            run_sync(self._async.double_click(target, hint=hint, verify_change=verify_change))
        )

    def right_click(
        self,
        target: str | NormalizedPoint,
        *,
        hint: NormalizedPoint | None = None,
        verify_change: bool = False,
    ) -> ActionResult:
        return self._bind(
            run_sync(self._async.right_click(target, hint=hint, verify_change=verify_change))
        )

    def drag(
        self,
        start: str | NormalizedPoint,
        end: str | NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> ActionResult:
        return self._bind(
            run_sync(self._async.drag(start, end, button=button, duration_s=duration_s))
        )

    def scroll(
        self,
        delta_y: int,
        *,
        target: str | NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> ActionResult:
        return self._bind(
            run_sync(self._async.scroll(delta_y, target=target, delta_x=delta_x))
        )

    def type_text(
        self,
        text: str,
        *,
        target: str | NormalizedPoint | None = None,
        paste: bool = False,
        clear: bool = False,
        press_enter: bool = False,
        interval_s: float = 0.0,
    ) -> ActionResult:
        return self._bind(
            run_sync(
                self._async.type_text(
                    text,
                    target=target,
                    paste=paste,
                    clear=clear,
                    press_enter=press_enter,
                    interval_s=interval_s,
                )
            )
        )

    def type(
        self,
        text: str,
        *,
        target: str | NormalizedPoint | None = None,
        paste: bool = False,
        clear: bool = False,
        enter: bool = False,
        interval_s: float = 0.0,
    ) -> ActionResult:
        """Concise alias for `type_text(..., press_enter=enter)`."""
        return self.type_text(
            text,
            target=target,
            paste=paste,
            clear=clear,
            press_enter=enter,
            interval_s=interval_s,
        )

    def press(self, keys: str | Sequence[str]) -> ActionResult:
        return self._bind(run_sync(self._async.press(keys)))

    def hold_key(self, key: str, duration_s: float = 0.5) -> ActionResult:
        return self._bind(run_sync(self._async.hold_key(key, duration_s)))

    def wait(self, seconds: float) -> ActionResult:
        return self._bind(run_sync(self._async.wait(seconds)))

    @contextlib.contextmanager
    def app(
        self,
        target: str,
        *,
        args: Sequence[str] = (),
        process: str | None = None,
        title: str | None = None,
        timeout_s: float = 10.0,
        close: bool = True,
        force_close: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Optional lifecycle helper: launch an app/game, wait until ready, and close on exit."""
        launched = launch_app(target, args=args)
        deadline = time.monotonic() + max(0.0, timeout_s)
        if title is not None or process is not None:
            while time.monotonic() < deadline:
                title_ready = title is None or get_window_rect(title) is not None
                proc_ready = process is None or is_process_running(process)
                if title_ready and proc_ready:
                    if title is not None:
                        focus_window(title)
                    break
                time.sleep(0.25)
        try:
            yield launched
        finally:
            if close and process:
                close_process(process, force=force_close)

    @property
    def trace_run_dir(self) -> Path | None:
        """Return the active trace directory if using `LocalArtifactTracer`."""
        engine = self._async
        tracer = engine.tracer if isinstance(engine, AsyncPrimitives) else engine.primitives.tracer
        return tracer.run_dir if isinstance(tracer, LocalArtifactTracer) else None

    def see(self, condition: str, *, screenshot: Screenshot | None = None) -> bool:
        return run_sync(self._async.see(condition, screenshot=screenshot))

    def extract[TModel: BaseModel](
        self,
        prompt: str,
        *,
        schema: builtins.type[TModel],
        screenshot: Screenshot | None = None,
    ) -> TModel:
        return run_sync(self._async.extract(prompt, schema=schema, screenshot=screenshot))

    def expect(self, condition: str, *, screenshot: Screenshot | None = None) -> None:
        run_sync(self._async.expect(condition, screenshot=screenshot))

    def wait_for(
        self,
        condition: str,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float | None = None,
    ) -> None:
        run_sync(
            self._async.wait_for(
                condition, timeout_s=timeout_s, poll_interval_s=poll_interval_s
            )
        )

    def close(self) -> None:
        """Release underlying driver handles and flush any pending trace artifacts."""
        engine = self._async
        driver = engine.driver if isinstance(engine, AsyncPrimitives) else engine.primitives.driver
        tracer = engine.tracer if isinstance(engine, AsyncPrimitives) else engine.primitives.tracer
        close_driver = getattr(driver, "close", None)
        if callable(close_driver):
            close_driver()
        close_tracer = getattr(tracer, "close", None)
        if callable(close_tracer):
            close_tracer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class Iris(_SyncEngineBase[AsyncPrimitives]):
    """Synchronous ergonomic facade wrapping stateless `AsyncPrimitives`."""

    def __init__(
        self,
        *,
        driver: Driver | None = None,
        grounder: Grounder | str | None = None,
        vision: VisionProvider | str | Model | None = None,
        cache: ActionCache | Path | str | None = None,
        tracer: Tracer | Path | str | None = None,
        trace_run_name: str | None = None,
        confirmation_hook: ConfirmationHook | None = None,
        config: IrisConfig | None = None,
    ) -> None:
        self._async = build_primitives(
            driver=driver,
            grounder=grounder,
            vision=vision,
            cache=cache,
            tracer=tracer,
            trace_run_name=trace_run_name,
            confirmation_hook=confirmation_hook,
            config=config,
        )

    @property
    def async_engine(self) -> AsyncPrimitives:
        """Access the underlying async primitives engine."""
        return self._async


class Agent(_SyncEngineBase[AsyncAgent]):
    """Synchronous stateful GUI agent preserving action history across calls."""

    def __init__(
        self,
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
    ) -> None:
        self._async = build_agent(
            driver=driver,
            grounder=grounder,
            vision=vision,
            cache=cache,
            tracer=tracer,
            trace_run_name=trace_run_name,
            experience=experience,
            confirmation_hook=confirmation_hook,
            config=config,
            memory=memory,
        )

    @property
    def async_agent(self) -> AsyncAgent:
        return self._async

    @property
    def history(self) -> tuple[StepRecord, ...]:
        return self._async.history

    def reset_history(self) -> None:
        self._async.reset_history()

    def act(
        self,
        goal: str,
        *,
        max_steps: int = 15,
        max_consecutive_failures: int = 3,
        raise_on_max_steps: bool = False,
        dry_run: bool | None = None,
        expect: str | None = None,
        output_schema: type[BaseModel] | None = None,
        on_step: Callable[[StepRecord], None] | None = None,
    ) -> TaskResult:
        res = run_sync(
            self._async.act(
                goal,
                max_steps=max_steps,
                max_consecutive_failures=max_consecutive_failures,
                raise_on_max_steps=raise_on_max_steps,
                dry_run=dry_run,
                expect=expect,
                output_schema=output_schema,
                on_step=on_step,
            )
        )
        return res.bind_expect(self.expect)

    @classmethod
    def from_env(
        cls,
        *,
        run_name: str | None = None,
        driver: Driver | None = None,
        grounder: Grounder | str | None = None,
        use_grounder: bool = True,
        vision: VisionProvider | str | Model | None = None,
        cache: ActionCache | Path | str | None = None,
        tracer: Tracer | Path | str | None = None,
        experience: ExperienceStore | Path | str | None = None,
        dry_run: bool | None = None,
        config: IrisConfig | None = None,
    ) -> Agent:
        """Create a stateful `Agent` pre-configured from `.env` and `IRIS_*` env vars."""
        load_dotenv(Path.cwd() / ".env")
        cfg = config or IrisConfig()
        if dry_run is not None and dry_run != cfg.dry_run:
            cfg = cfg.model_copy(update={"dry_run": dry_run})
        resolved_grounder: Grounder | str | None = (
            grounder
            if grounder is not None
            else (create_grounder(cfg) if use_grounder else None)
        )
        return cls(
            driver=driver,
            grounder=resolved_grounder,
            vision=vision if vision is not None else cfg.vision_model,
            cache=cache if cache is not None else (cfg.cache_dir if use_grounder else None),
            tracer=tracer if tracer is not None else cfg.trace_dir,
            trace_run_name=run_name,
            experience=experience if experience is not None else cfg.experience_dir,
            config=cfg,
        )


def open_session(
    *,
    run_name: str | None = None,
    driver: Driver | None = None,
    grounder: Grounder | str | None = None,
    use_grounder: bool = True,
    vision: VisionProvider | str | Model | None = None,
    cache: ActionCache | Path | str | None = None,
    tracer: Tracer | Path | str | None = None,
    experience: ExperienceStore | Path | str | None = None,
    dry_run: bool | None = None,
    config: IrisConfig | None = None,
) -> Agent:
    """Open a managed stateful `Agent` session (use with `with iris.open() as agent:`)."""
    return Agent.from_env(
        run_name=run_name,
        driver=driver,
        grounder=grounder,
        use_grounder=use_grounder,
        vision=vision,
        cache=cache,
        tracer=tracer,
        experience=experience,
        dry_run=dry_run,
        config=config,
    )


# ---------------------------------------------------------------------------
# Module-level stateless session helpers
# ---------------------------------------------------------------------------

_default_session: Iris | None = None


def configure(
    *,
    driver: Driver | None = None,
    grounder: Grounder | str | None = None,
    vision: VisionProvider | str | Model | None = None,
    cache: ActionCache | Path | str | None = None,
    tracer: Tracer | Path | str | None = None,
    confirmation_hook: ConfirmationHook | None = None,
    config: IrisConfig | None = None,
) -> Iris:
    """Configure and replace the module-level stateless Iris session."""
    global _default_session
    _default_session = Iris(
        driver=driver,
        grounder=grounder,
        vision=vision,
        cache=cache,
        tracer=tracer,
        confirmation_hook=confirmation_hook,
        config=config,
    )
    return _default_session


def get_default_session() -> Iris:
    """Return the lazily constructed module-level session backed by `IrisConfig` settings."""
    global _default_session
    if _default_session is None:
        # Export non-IRIS provider keys (e.g. GEMINI_API_KEY / OPENAI_API_KEY) from `.env`
        load_dotenv(Path.cwd() / ".env")
        cfg = IrisConfig()
        _default_session = Iris(
            grounder=create_grounder(cfg),
            vision=cfg.vision_model,
            cache=cfg.cache_dir,
            tracer=cfg.trace_dir,
            config=cfg,
        )
    return _default_session


def screenshot() -> Screenshot:
    return get_default_session().screenshot()


def ground(target: str, *, hint: NormalizedPoint | None = None) -> GroundingResult:
    return get_default_session().ground(target, hint=hint)


def click(
    target: str | NormalizedPoint,
    *,
    button: MouseButton = "left",
    clicks: int = 1,
    hint: NormalizedPoint | None = None,
    verify_change: bool = False,
) -> ActionResult:
    return get_default_session().click(
        target, button=button, clicks=clicks, hint=hint, verify_change=verify_change
    )


def double_click(
    target: str | NormalizedPoint,
    *,
    hint: NormalizedPoint | None = None,
    verify_change: bool = False,
) -> ActionResult:
    return get_default_session().double_click(target, hint=hint, verify_change=verify_change)


def right_click(
    target: str | NormalizedPoint,
    *,
    hint: NormalizedPoint | None = None,
    verify_change: bool = False,
) -> ActionResult:
    return get_default_session().right_click(target, hint=hint, verify_change=verify_change)


def drag(
    start: str | NormalizedPoint,
    end: str | NormalizedPoint,
    *,
    button: MouseButton = "left",
    duration_s: float = 0.25,
) -> ActionResult:
    return get_default_session().drag(start, end, button=button, duration_s=duration_s)


def scroll(
    delta_y: int,
    *,
    target: str | NormalizedPoint | None = None,
    delta_x: int = 0,
) -> ActionResult:
    return get_default_session().scroll(delta_y, target=target, delta_x=delta_x)


def type_text(
    text: str,
    *,
    target: str | NormalizedPoint | None = None,
    paste: bool = False,
    clear: bool = False,
    press_enter: bool = False,
    interval_s: float = 0.0,
) -> ActionResult:
    return get_default_session().type_text(
        text,
        target=target,
        paste=paste,
        clear=clear,
        press_enter=press_enter,
        interval_s=interval_s,
    )


def press(keys: str | Sequence[str]) -> ActionResult:
    return get_default_session().press(keys)


def hold_key(key: str, duration_s: float = 0.5) -> ActionResult:
    return get_default_session().hold_key(key, duration_s)


def wait(seconds: float) -> ActionResult:
    return get_default_session().wait(seconds)


def see(condition: str) -> bool:
    return get_default_session().see(condition)


def extract[TModel: BaseModel](prompt: str, *, schema: type[TModel]) -> TModel:
    return get_default_session().extract(prompt, schema=schema)


def expect(condition: str) -> None:
    get_default_session().expect(condition)


def wait_for(
    condition: str,
    *,
    timeout_s: float | None = None,
    poll_interval_s: float | None = None,
) -> None:
    get_default_session().wait_for(condition, timeout_s=timeout_s, poll_interval_s=poll_interval_s)


def act(
    goal: str,
    *,
    max_steps: int = 15,
    max_consecutive_failures: int = 3,
    raise_on_max_steps: bool = False,
    dry_run: bool | None = None,
    expect: str | None = None,
    output_schema: type[BaseModel] | None = None,
) -> TaskResult:
    """Run a fresh stateless `act()` task using the default configured session components."""
    session_facade = get_default_session()
    session = session_facade.async_engine
    temp_agent = AsyncAgent(
        driver=session.driver,
        grounder=session.grounder,
        vision=session.vision,
        tracer=session.tracer,
        config=session.config,
    )
    res = run_sync(
        temp_agent.act(
            goal,
            max_steps=max_steps,
            max_consecutive_failures=max_consecutive_failures,
            raise_on_max_steps=raise_on_max_steps,
            dry_run=dry_run,
            expect=expect,
            output_schema=output_schema,
        )
    )
    return res.bind_expect(session_facade.expect)
