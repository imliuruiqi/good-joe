"""HTTP client `Driver` targeting a remote `iris worker` daemon (4K/DXGI/games/sandbox)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from io import BytesIO
from typing import Any

import httpx
from PIL import Image

from iris.core.config import DriverConfig, RemoteDriverConfig
from iris.core.errors import DriverError
from iris.core.types import DisplayInfo, MouseButton, NormalizedPoint, PixelPoint, Screenshot


class RemoteWorkerDriver:
    """Remote HTTP `Driver` communicating with an `iris worker` daemon in normalized space.

    Ideal for 4K 200% DPI displays, DirectX/Vulkan games (Hyper-V GPU-PV / Proxmox VFIO),
    Windows Sandbox, Windows Home target PCs (no RDP server), or remote Android USB hosts.
    """

    def __init__(
        self,
        remote: RemoteDriverConfig,
        *,
        config: DriverConfig | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._remote = remote
        self._config = config or DriverConfig()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cached_display: DisplayInfo | None = None

    @property
    def remote_config(self) -> RemoteDriverConfig:
        """Return immutable remote worker connection settings."""
        return self._remote

    def _base_url(self) -> str:
        if not self._remote.url:
            raise DriverError(
                "Remote worker URL is required. Set `IRIS_REMOTE__URL`, pass `--remote-url`, "
                "or pass `RemoteDriverConfig(url=...)`."
            )
        return self._remote.url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        if self._remote.token:
            return {"Authorization": f"Bearer {self._remote.token}"}
        return {}

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed or self._loop is not loop:
            self._client = httpx.AsyncClient(
                base_url=self._base_url(),
                headers=self._headers(),
                timeout=self._remote.timeout_s,
                transport=self._transport,
            )
            self._loop = loop
        return self._client

    async def __aenter__(self) -> RemoteWorkerDriver:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying `httpx.AsyncClient` connection pool."""
        if self._client is not None and not self._client.is_closed:
            loop = asyncio.get_running_loop()
            if self._loop is loop:
                await self._client.aclose()
        self._client = None
        self._loop = None

    def _raise_for_response(self, resp: httpx.Response, action: str) -> None:
        if resp.status_code < 400:
            return
        detail = resp.text
        try:
            body = resp.json()
            if isinstance(body, dict) and "error" in body:
                detail = str(body["error"])
        except Exception:
            pass
        raise DriverError(f"Remote worker {action} failed (HTTP {resp.status_code}): {detail}")

    async def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._get_client()
        try:
            resp = await client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise DriverError(f"Remote worker request POST {path} failed: {exc}") from exc
        self._raise_for_response(resp, f"POST {path}")
        data = resp.json()
        return data if isinstance(data, dict) else {}

    async def health_check(self) -> dict[str, Any]:
        """Query `GET /health` on the remote worker and refresh cached display metadata."""
        client = self._get_client()
        try:
            resp = await client.get("/health")
        except httpx.HTTPError as exc:
            raise DriverError(f"Remote worker health check failed: {exc}") from exc
        self._raise_for_response(resp, "GET /health")
        data: dict[str, Any] = resp.json()
        if isinstance(data.get("display"), dict):
            self._cached_display = DisplayInfo.model_validate(data["display"])
        return data

    def display_info(self) -> DisplayInfo:
        """Return remote display geometry (fetches `/health` once if not yet cached)."""
        if self._cached_display is not None:
            return self._cached_display
        if self._transport is not None:
            return DisplayInfo(name="remote:unknown", width=1920, height=1080)
        try:
            with httpx.Client(
                base_url=self._base_url(),
                headers=self._headers(),
                timeout=min(10.0, self._remote.timeout_s),
            ) as sync_client:
                resp = sync_client.get("/health")
                self._raise_for_response(resp, "GET /health")
                data = resp.json()
                self._cached_display = DisplayInfo.model_validate(data["display"])
                return self._cached_display
        except DriverError:
            raise
        except Exception as exc:
            raise DriverError(f"Failed to query remote worker display_info: {exc}") from exc

    async def screenshot(self) -> Screenshot:
        """Capture a screenshot from the remote worker (JPEG or lossless PNG)."""
        client = self._get_client()
        params: dict[str, str] = {
            "quality": str(self._remote.jpeg_quality),
            "lossless": "true" if self._remote.lossless else "false",
        }
        if self._remote.max_image_size is not None:
            params["max_size"] = str(self._remote.max_image_size)
        try:
            resp = await client.get("/screenshot", params=params)
        except httpx.HTTPError as exc:
            raise DriverError(f"Remote worker screenshot failed: {exc}") from exc
        self._raise_for_response(resp, "GET /screenshot")
        image = Image.open(BytesIO(resp.content)).convert("RGB")
        h = resp.headers
        display = DisplayInfo(
            name=h.get("x-iris-display-name", f"remote:{self._base_url()}"),
            width=int(h.get("x-iris-display-width", str(image.width))),
            height=int(h.get("x-iris-display-height", str(image.height))),
            scale_factor=float(h.get("x-iris-display-scale", "1.0")),
            is_primary=True,
        )
        self._cached_display = display
        return Screenshot(image=image, display=display)

    async def cursor_position(self) -> PixelPoint:
        """Return remote physical cursor position in desktop pixels."""
        client = self._get_client()
        try:
            resp = await client.get("/cursor")
        except httpx.HTTPError as exc:
            raise DriverError(f"Remote worker cursor query failed: {exc}") from exc
        self._raise_for_response(resp, "GET /cursor")
        data = resp.json()
        return PixelPoint(x=int(data["x"]), y=int(data["y"]))

    async def move(self, point: NormalizedPoint) -> None:
        await self._post_json("/move", {"x": point.x, "y": point.y})

    async def click(
        self,
        point: NormalizedPoint,
        *,
        button: MouseButton = "left",
        clicks: int = 1,
        interval_s: float = 0.05,
    ) -> None:
        await self._post_json(
            "/click",
            {
                "x": point.x,
                "y": point.y,
                "button": button,
                "clicks": clicks,
                "interval_s": interval_s,
            },
        )

    async def drag(
        self,
        start: NormalizedPoint,
        end: NormalizedPoint,
        *,
        button: MouseButton = "left",
        duration_s: float = 0.25,
    ) -> None:
        await self._post_json(
            "/drag",
            {
                "start_x": start.x,
                "start_y": start.y,
                "end_x": end.x,
                "end_y": end.y,
                "button": button,
                "duration_s": duration_s,
            },
        )

    async def scroll(
        self,
        delta_y: int,
        *,
        point: NormalizedPoint | None = None,
        delta_x: int = 0,
    ) -> None:
        payload: dict[str, Any] = {"delta_y": delta_y, "delta_x": delta_x}
        if point is not None:
            payload["x"] = point.x
            payload["y"] = point.y
        await self._post_json("/scroll", payload)

    async def type_text(
        self,
        text: str,
        *,
        paste: bool = False,
        interval_s: float = 0.0,
    ) -> None:
        if not text:
            return
        await self._post_json(
            "/type",
            {"text": text, "paste": paste, "interval_s": interval_s},
        )

    async def press(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        await self._post_json("/press", {"keys": list(keys)})

    async def hold_key(self, key: str, duration_s: float) -> None:
        await self._post_json("/hold_key", {"key": key, "duration_s": duration_s})

    async def wait(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))
