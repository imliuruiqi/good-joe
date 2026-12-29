"""Lightweight zero-AI-dependency HTTP worker server wrapping any local Iris `Driver`.

Designed to run inside a Windows GPU-PV VM, Windows Sandbox, Windows Home target PC,
or remote Android ADB host so Iris can capture 4K DXGI / DirectX / Vulkan frames and
inject native Unicode input with <5ms HTTP overhead.
"""

from __future__ import annotations

import hmac
from collections.abc import Awaitable, Callable
from typing import Any

import uvicorn
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from iris.core.errors import IrisError
from iris.core.protocols import Driver
from iris.core.types import MouseButton, NormalizedPoint


class _MovePayload(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class _ClickPayload(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    button: MouseButton = "left"
    clicks: int = Field(default=1, ge=1, le=10)
    interval_s: float = Field(default=0.05, ge=0.0, le=5.0)


class _DragPayload(BaseModel):
    start_x: float = Field(ge=0.0, le=1.0)
    start_y: float = Field(ge=0.0, le=1.0)
    end_x: float = Field(ge=0.0, le=1.0)
    end_y: float = Field(ge=0.0, le=1.0)
    button: MouseButton = "left"
    duration_s: float = Field(default=0.25, ge=0.0, le=30.0)


class _ScrollPayload(BaseModel):
    delta_y: int
    delta_x: int = 0
    x: float | None = Field(default=None, ge=0.0, le=1.0)
    y: float | None = Field(default=None, ge=0.0, le=1.0)


class _TypeTextPayload(BaseModel):
    text: str
    paste: bool = False
    interval_s: float = Field(default=0.0, ge=0.0, le=5.0)


class _PressPayload(BaseModel):
    keys: list[str] = Field(min_length=1)


class _HoldKeyPayload(BaseModel):
    key: str = Field(min_length=1)
    duration_s: float = Field(ge=0.0, le=60.0)


class _WaitPayload(BaseModel):
    seconds: float = Field(ge=0.0, le=300.0)


def _check_auth(request: Request, token: str | None) -> JSONResponse | None:
    if not token:
        return None
    header = request.headers.get("authorization", "")
    prefix = "Bearer "
    provided = header[len(prefix) :] if header.startswith(prefix) else ""
    if not hmac.compare_digest(provided, token):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return None


def _wrap_endpoint(
    handler: Callable[[Request], Awaitable[Response]],
    token: str | None,
) -> Callable[[Request], Awaitable[Response]]:
    async def _wrapped(request: Request) -> Response:
        auth_err = _check_auth(request, token)
        if auth_err is not None:
            return auth_err
        try:
            return await handler(request)
        except ValidationError as exc:
            return JSONResponse({"error": f"Invalid payload: {exc}"}, status_code=422)
        except IrisError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)

    return _wrapped


def _parse_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in ("1", "true", "yes")


def create_worker_app(driver: Driver, *, token: str | None = None) -> Starlette:
    """Create a Starlette ASGI application exposing `driver` over HTTP."""

    async def health(_request: Request) -> Response:
        info = driver.display_info()
        payload: dict[str, Any] = {
            "status": "ok",
            "driver": type(driver).__name__,
            "capture_backend": getattr(driver, "capture_backend", None),
            "display": info.model_dump(),
        }
        return JSONResponse(payload)

    async def screenshot(request: Request) -> Response:
        qp = request.query_params
        lossless = _parse_bool(qp.get("lossless"))
        raw_max = qp.get("max_size")
        max_size = int(raw_max) if raw_max is not None and raw_max.isdigit() else None
        raw_q = qp.get("quality")
        quality = max(50, min(100, int(raw_q))) if raw_q is not None and raw_q.isdigit() else 90

        shot = await driver.screenshot()
        if lossless:
            body = shot.to_png_bytes()
            media_type = "image/png"
        elif max_size is not None and (shot.width > max_size or shot.height > max_size):
            body, _ = shot.resize_jpeg(max_size=max_size, quality=quality)
            media_type = "image/jpeg"
        else:
            body = shot.to_jpeg_bytes(quality=quality)
            media_type = "image/jpeg"

        return Response(
            content=body,
            media_type=media_type,
            headers={
                "X-Iris-Display-Name": shot.display.name,
                "X-Iris-Display-Width": str(shot.display.width),
                "X-Iris-Display-Height": str(shot.display.height),
                "X-Iris-Display-Scale": str(shot.display.scale_factor),
            },
        )

    async def cursor(_request: Request) -> Response:
        pos = await driver.cursor_position()
        return JSONResponse({"x": pos.x, "y": pos.y})

    async def move(request: Request) -> Response:
        body = _MovePayload.model_validate(await request.json())
        await driver.move(NormalizedPoint(x=body.x, y=body.y))
        return JSONResponse({"ok": True})

    async def click(request: Request) -> Response:
        body = _ClickPayload.model_validate(await request.json())
        await driver.click(
            NormalizedPoint(x=body.x, y=body.y),
            button=body.button,
            clicks=body.clicks,
            interval_s=body.interval_s,
        )
        return JSONResponse({"ok": True})

    async def drag(request: Request) -> Response:
        body = _DragPayload.model_validate(await request.json())
        await driver.drag(
            NormalizedPoint(x=body.start_x, y=body.start_y),
            NormalizedPoint(x=body.end_x, y=body.end_y),
            button=body.button,
            duration_s=body.duration_s,
        )
        return JSONResponse({"ok": True})

    async def scroll(request: Request) -> Response:
        body = _ScrollPayload.model_validate(await request.json())
        pt = (
            NormalizedPoint(x=body.x, y=body.y)
            if body.x is not None and body.y is not None
            else None
        )
        await driver.scroll(body.delta_y, point=pt, delta_x=body.delta_x)
        return JSONResponse({"ok": True})

    async def type_text(request: Request) -> Response:
        body = _TypeTextPayload.model_validate(await request.json())
        await driver.type_text(body.text, paste=body.paste, interval_s=body.interval_s)
        return JSONResponse({"ok": True})

    async def press(request: Request) -> Response:
        body = _PressPayload.model_validate(await request.json())
        await driver.press(body.keys)
        return JSONResponse({"ok": True})

    async def hold_key(request: Request) -> Response:
        body = _HoldKeyPayload.model_validate(await request.json())
        hold_fn = getattr(driver, "hold_key", None)
        if not callable(hold_fn):
            return JSONResponse(
                {"error": f"{type(driver).__name__} does not support hold_key()."},
                status_code=400,
            )
        await hold_fn(body.key, body.duration_s)
        return JSONResponse({"ok": True})

    async def wait(request: Request) -> Response:
        body = _WaitPayload.model_validate(await request.json())
        await driver.wait(body.seconds)
        return JSONResponse({"ok": True})

    routes = [
        Route("/health", _wrap_endpoint(health, token), methods=["GET"]),
        Route("/screenshot", _wrap_endpoint(screenshot, token), methods=["GET"]),
        Route("/cursor", _wrap_endpoint(cursor, token), methods=["GET"]),
        Route("/move", _wrap_endpoint(move, token), methods=["POST"]),
        Route("/click", _wrap_endpoint(click, token), methods=["POST"]),
        Route("/drag", _wrap_endpoint(drag, token), methods=["POST"]),
        Route("/scroll", _wrap_endpoint(scroll, token), methods=["POST"]),
        Route("/type", _wrap_endpoint(type_text, token), methods=["POST"]),
        Route("/press", _wrap_endpoint(press, token), methods=["POST"]),
        Route("/hold_key", _wrap_endpoint(hold_key, token), methods=["POST"]),
        Route("/wait", _wrap_endpoint(wait, token), methods=["POST"]),
    ]
    return Starlette(routes=routes)


def run_worker_server(
    driver: Driver,
    *,
    host: str = "0.0.0.0",
    port: int = 8765,
    token: str | None = None,
) -> None:
    """Start the HTTP worker server blocking until interrupted."""
    app = create_worker_app(driver, token=token)
    uvicorn.run(app, host=host, port=port, log_level="info")
