"""High-performance Windows screen capture backends: zero-dep DXGI Desktop Duplication & GDI."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
import threading
import uuid
from ctypes import wintypes
from typing import Any, Literal, cast

import cv2
import mss
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from joe.core.config import CaptureBackend
from joe.core.errors import DriverError

logger = logging.getLogger(__name__)

_D3D_DRIVER_TYPE_HARDWARE = 1
_D3D11_SDK_VERSION = 7
_D3D11_USAGE_STAGING = 3
_D3D11_CPU_ACCESS_READ = 0x20000
_D3D11_MAP_READ = 1
_DXGI_ERROR_WAIT_TIMEOUT = 0x887A0027
_DXGI_ERROR_ACCESS_LOST = 0x887A0026


class _Guid(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, value: str) -> _Guid:
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


_IID_IDXGIDEVICE = _Guid.from_str("54ec77fa-1377-44e6-8c32-88fd5f44c84c")
_IID_IDXGIOUTPUT1 = _Guid.from_str("00cddea8-939b-4b83-a340-a685226666cc")
_IID_ID3D11TEXTURE2D = _Guid.from_str("6f15aaf2-d208-4e89-9ab4-489535d34f9c")


class _D3D11Texture2DDesc(ctypes.Structure):
    _fields_ = [
        ("Width", wintypes.UINT),
        ("Height", wintypes.UINT),
        ("MipLevels", wintypes.UINT),
        ("ArraySize", wintypes.UINT),
        ("Format", wintypes.UINT),
        ("SampleCount", wintypes.UINT),
        ("SampleQuality", wintypes.UINT),
        ("Usage", wintypes.UINT),
        ("BindFlags", wintypes.UINT),
        ("CPUAccessFlags", wintypes.UINT),
        ("MiscFlags", wintypes.UINT),
    ]


class _D3D11MappedSubresource(ctypes.Structure):
    _fields_ = [
        ("pData", ctypes.c_void_p),
        ("RowPitch", wintypes.UINT),
        ("DepthPitch", wintypes.UINT),
    ]


class _DxgiOutduplFrameInfo(ctypes.Structure):
    _fields_ = [
        ("LastPresentTime", ctypes.c_int64),
        ("LastMouseUpdateTime", ctypes.c_int64),
        ("AccumulatedFrames", wintypes.UINT),
        ("RectsCoalesced", wintypes.BOOL),
        ("ProtectedContentMaskedOut", wintypes.BOOL),
        ("PointerPosition_x", wintypes.LONG),
        ("PointerPosition_y", wintypes.LONG),
        ("PointerPosition_Visible", wintypes.BOOL),
        ("TotalMetadataBufferSize", wintypes.UINT),
        ("PointerShapeBufferSize", wintypes.UINT),
    ]


def _vtable_call(obj_ptr: ctypes.c_void_p, index: int, restype: Any, *argtypes: Any) -> Any:
    if sys.platform != "win32":
        raise DxgiUnavailableError("DXGI Desktop Duplication is only supported on Windows.")
    vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[index])


def _release_com(ptr: ctypes.c_void_p | None) -> None:
    if ptr is not None and ptr.value:
        with contextlib.suppress(Exception):
            _vtable_call(ptr, 2, wintypes.ULONG)(ptr)
        ptr.value = None


class DxgiUnavailableError(DriverError):
    """Raised when DXGI Desktop Duplication cannot be initialized on the current host."""


class DxgiCapturer:
    """Zero-dependency pure-ctypes DXGI Desktop Duplication capturer for primary display.

    Captures GPU-composited frames (including hardware-accelerated & fullscreen DirectX/Vulkan
    games) in ~2-6 ms on 4K displays, caching the most recent RGB frame for instant (<1 ms)
    reads when the desktop is static.
    """

    _output_index: int
    _lock: threading.Lock
    _device: ctypes.c_void_p
    _context: ctypes.c_void_p
    _dxgi_device: ctypes.c_void_p
    _adapter: ctypes.c_void_p
    _output: ctypes.c_void_p
    _output1: ctypes.c_void_p
    _dupl: ctypes.c_void_p
    _staging: ctypes.c_void_p
    _width: int
    _height: int
    _last_rgb: NDArray[np.uint8] | None
    _initialized: bool

    def __init__(self, *, output_index: int = 0) -> None:
        if sys.platform != "win32":
            raise DxgiUnavailableError("DXGI Desktop Duplication is only supported on Windows.")
        self._output_index = output_index
        self._lock = threading.Lock()
        self._device = ctypes.c_void_p()
        self._context = ctypes.c_void_p()
        self._dxgi_device = ctypes.c_void_p()
        self._adapter = ctypes.c_void_p()
        self._output = ctypes.c_void_p()
        self._output1 = ctypes.c_void_p()
        self._dupl = ctypes.c_void_p()
        self._staging = ctypes.c_void_p()
        self._width = 0
        self._height = 0
        self._last_rgb: NDArray[np.uint8] | None = None
        self._initialized = False
        self._init_com()

    def _init_com(self) -> None:
        if sys.platform != "win32":
            raise DxgiUnavailableError("DXGI Desktop Duplication is only supported on Windows.")
        try:
            d3d11 = ctypes.WinDLL("d3d11", use_last_error=True)
        except OSError as exc:
            raise DxgiUnavailableError(f"Failed to load d3d11.dll: {exc}") from exc

        feature_level = wintypes.UINT()
        hr = int(
            d3d11.D3D11CreateDevice(
                None,
                _D3D_DRIVER_TYPE_HARDWARE,
                None,
                0,
                None,
                0,
                _D3D11_SDK_VERSION,
                ctypes.byref(self._device),
                ctypes.byref(feature_level),
                ctypes.byref(self._context),
            )
        )
        if hr != 0:
            self.close()
            raise DxgiUnavailableError(f"D3D11CreateDevice failed (hr={hr & 0xFFFFFFFF:#x}).")

        qi = _vtable_call(
            self._device, 0, ctypes.c_long, ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p)
        )
        hr = int(qi(self._device, ctypes.byref(_IID_IDXGIDEVICE), ctypes.byref(self._dxgi_device)))
        if hr != 0:
            self.close()
            raise DxgiUnavailableError("QueryInterface(IDXGIDevice) failed.")

        get_adapter = _vtable_call(
            self._dxgi_device, 7, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)
        )
        if int(get_adapter(self._dxgi_device, ctypes.byref(self._adapter))) != 0:
            self.close()
            raise DxgiUnavailableError("IDXGIDevice::GetAdapter failed.")

        enum_outputs = _vtable_call(
            self._adapter, 7, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)
        )
        if int(enum_outputs(self._adapter, self._output_index, ctypes.byref(self._output))) != 0:
            self.close()
            raise DxgiUnavailableError(
                f"IDXGIAdapter::EnumOutputs({self._output_index}) failed."
            )

        qi_out1 = _vtable_call(
            self._output, 0, ctypes.c_long, ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p)
        )
        hr_out1 = qi_out1(
            self._output, ctypes.byref(_IID_IDXGIOUTPUT1), ctypes.byref(self._output1)
        )
        if int(hr_out1) != 0:
            self.close()
            raise DxgiUnavailableError("QueryInterface(IDXGIOutput1) failed.")

        self._create_duplication()
        self._initialized = True

    def _create_duplication(self) -> None:
        _release_com(self._staging)
        _release_com(self._dupl)
        self._width = 0
        self._height = 0
        dup_fn = _vtable_call(
            self._output1, 22, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
        )
        hr = int(dup_fn(self._output1, self._device, ctypes.byref(self._dupl))) & 0xFFFFFFFF
        if hr != 0:
            raise DxgiUnavailableError(f"IDXGIOutput1::DuplicateOutput failed (hr={hr:#x}).")

    def _acquire_once(self, timeout_ms: int) -> tuple[int, NDArray[np.uint8] | None]:
        acquire = _vtable_call(
            self._dupl,
            8,
            ctypes.c_long,
            wintypes.UINT,
            ctypes.POINTER(_DxgiOutduplFrameInfo),
            ctypes.POINTER(ctypes.c_void_p),
        )
        release_frame = _vtable_call(self._dupl, 14, ctypes.c_long)
        info = _DxgiOutduplFrameInfo()
        resource = ctypes.c_void_p()
        hr_raw = acquire(self._dupl, timeout_ms, ctypes.byref(info), ctypes.byref(resource))
        hr = int(hr_raw) & 0xFFFFFFFF
        if hr != 0:
            return hr, None

        try:
            # Skip mouse-only packets that contain no desktop surface update yet.
            if info.LastPresentTime == 0 and self._last_rgb is None:
                return _DXGI_ERROR_WAIT_TIMEOUT, None

            tex = ctypes.c_void_p()
            qi_tex = _vtable_call(
                resource, 0, ctypes.c_long, ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p)
            )
            if int(qi_tex(resource, ctypes.byref(_IID_ID3D11TEXTURE2D), ctypes.byref(tex))) != 0:
                raise DxgiUnavailableError("QueryInterface(ID3D11Texture2D) failed.")
            try:
                if not self._staging.value:
                    desc = _D3D11Texture2DDesc()
                    _vtable_call(tex, 10, None, ctypes.POINTER(_D3D11Texture2DDesc))(
                        tex, ctypes.byref(desc)
                    )
                    self._width = int(desc.Width)
                    self._height = int(desc.Height)
                    desc.Usage = _D3D11_USAGE_STAGING
                    desc.BindFlags = 0
                    desc.CPUAccessFlags = _D3D11_CPU_ACCESS_READ
                    desc.MiscFlags = 0
                    create_tex = _vtable_call(
                        self._device,
                        5,
                        ctypes.c_long,
                        ctypes.POINTER(_D3D11Texture2DDesc),
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_void_p),
                    )
                    hr_c = create_tex(
                        self._device, ctypes.byref(desc), None, ctypes.byref(self._staging)
                    )
                    if int(hr_c) != 0:
                        raise DxgiUnavailableError("CreateTexture2D(STAGING) failed.")
                copy_res = _vtable_call(self._context, 47, None, ctypes.c_void_p, ctypes.c_void_p)
                copy_res(self._context, self._staging, tex)
            finally:
                _release_com(tex)
        finally:
            _release_com(resource)
            release_frame(self._dupl)

        mapped = _D3D11MappedSubresource()
        map_res = _vtable_call(
            self._context,
            14,
            ctypes.c_long,
            ctypes.c_void_p,
            wintypes.UINT,
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(_D3D11MappedSubresource),
        )
        unmap_res = _vtable_call(self._context, 15, None, ctypes.c_void_p, wintypes.UINT)
        hr_m = map_res(
            self._context, self._staging, 0, _D3D11_MAP_READ, 0, ctypes.byref(mapped)
        )
        if int(hr_m) != 0:
            raise DxgiUnavailableError("ID3D11DeviceContext::Map failed.")
        try:
            buf = (ctypes.c_ubyte * (mapped.RowPitch * self._height)).from_address(mapped.pData)
            bgra = np.ctypeslib.as_array(buf).reshape(self._height, mapped.RowPitch // 4, 4)[
                :, : self._width, :
            ]
            rgb = cast(NDArray[np.uint8], cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB))
            return 0, rgb
        finally:
            unmap_res(self._context, self._staging, 0)

    def grab_rgb(self) -> NDArray[np.uint8]:
        """Capture the latest primary display frame as an `(H, W, 3)` uint8 RGB array."""
        with self._lock:
            if not self._initialized:
                self._init_com()

            # First frame may need a few retries to skip initial mouse-only packet;
            # subsequent grabs poll non-blocking (0ms) and reuse cached frame if desktop is static.
            attempts = 6 if self._last_rgb is None else 2
            timeout_ms = 50 if self._last_rgb is None else 0

            for attempt in range(attempts):
                hr, rgb = self._acquire_once(timeout_ms if attempt == 0 else 8)
                if hr == 0 and rgb is not None:
                    self._last_rgb = rgb
                    return rgb
                if hr == _DXGI_ERROR_ACCESS_LOST:
                    logger.debug("DXGI access lost; recreating output duplication.")
                    self._create_duplication()
                    self._last_rgb = None
                    continue
                if hr == _DXGI_ERROR_WAIT_TIMEOUT:
                    if self._last_rgb is not None:
                        return self._last_rgb.copy()
                    continue
                raise DxgiUnavailableError(f"AcquireNextFrame failed (hr={hr:#x}).")

            if self._last_rgb is not None:
                return self._last_rgb.copy()
            raise DxgiUnavailableError(
                "DXGI Desktop Duplication timed out waiting for first frame."
            )

    def close(self) -> None:
        self._initialized = False
        for ptr in (
            self._staging,
            self._dupl,
            self._output1,
            self._output,
            self._adapter,
            self._dxgi_device,
            self._context,
            self._device,
        ):
            _release_com(ptr)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


class GdiMssCapturer:
    """Thread-local persistent `mss` GDI capturer using fast OpenCV BGRA->RGB conversion."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self) -> Any:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.MSS()
            self._local.sct = sct
        return sct

    def primary_monitor(self) -> dict[str, int]:
        sct = self._get_sct()
        if len(sct.monitors) < 2:
            raise DriverError("No primary monitor detected by mss.")
        mon = sct.monitors[1]
        return {
            "left": int(mon["left"]),
            "top": int(mon["top"]),
            "width": int(mon["width"]),
            "height": int(mon["height"]),
        }

    def grab_rgb(self) -> tuple[NDArray[np.uint8], dict[str, int]]:
        sct = self._get_sct()
        if len(sct.monitors) < 2:
            raise DriverError("No primary monitor detected by mss.")
        mon = sct.monitors[1]
        try:
            raw = sct.grab(mon)
        except Exception as exc:
            raise DriverError(
                f"Windows GDI screen capture failed ({exc}). "
                "Ensure Joe is running inside an active interactive desktop session "
                "(not Session 0 / non-interactive SSH or WinRM, and not a locked or UAC desktop)."
            ) from exc
        bgra = np.frombuffer(raw.bgra, dtype=np.uint8).reshape(raw.height, raw.width, 4)
        rgb = cast(NDArray[np.uint8], cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB))
        geo = {
            "left": int(mon["left"]),
            "top": int(mon["top"]),
            "width": int(mon["width"]),
            "height": int(mon["height"]),
        }
        return rgb, geo


class WindowsScreenCapturer:
    """Pluggable Windows screen capturer supporting `auto` (DXGI -> GDI fallback), `dxgi`, `gdi`."""

    def __init__(self, backend: CaptureBackend = "auto") -> None:
        self._requested: CaptureBackend = backend
        self._gdi = GdiMssCapturer()
        self._dxgi: DxgiCapturer | None = None
        self._dxgi_failed = False

    @property
    def active_backend(self) -> Literal["dxgi", "gdi"]:
        if self._requested == "gdi" or self._dxgi_failed:
            return "gdi"
        if self._dxgi is not None:
            return "dxgi"
        return "dxgi" if self._requested in ("auto", "dxgi") else "gdi"

    def primary_monitor(self) -> dict[str, int]:
        return self._gdi.primary_monitor()

    def _ensure_dxgi(self) -> DxgiCapturer | None:
        if self._dxgi is not None:
            return self._dxgi
        if self._dxgi_failed:
            return None
        try:
            self._dxgi = DxgiCapturer()
            return self._dxgi
        except DxgiUnavailableError as exc:
            if self._requested == "dxgi":
                raise
            logger.debug("DXGI unavailable (%s); falling back to GDI mss capturer.", exc)
            self._dxgi_failed = True
            return None

    def capture_rgb(self) -> tuple[NDArray[np.uint8], dict[str, int]]:
        """Capture the primary monitor as an `(H, W, 3)` uint8 RGB array plus geometry."""
        if self._requested in ("auto", "dxgi"):
            dxgi = self._ensure_dxgi()
            if dxgi is not None:
                try:
                    rgb = dxgi.grab_rgb()
                    geo = self._gdi.primary_monitor()
                    geo["width"] = int(rgb.shape[1])
                    geo["height"] = int(rgb.shape[0])
                    return rgb, geo
                except DxgiUnavailableError as exc:
                    if self._requested == "dxgi":
                        raise
                    logger.debug("DXGI runtime error (%s); falling back to GDI.", exc)
                    dxgi.close()
                    self._dxgi = None
                    self._dxgi_failed = True

        return self._gdi.grab_rgb()

    def capture_image(self) -> tuple[Image.Image, dict[str, int]]:
        """Capture the primary monitor as an RGB PIL Image plus geometry metadata."""
        rgb, geo = self.capture_rgb()
        return Image.fromarray(rgb, mode="RGB"), geo

    def close(self) -> None:
        if self._dxgi is not None:
            self._dxgi.close()
            self._dxgi = None
