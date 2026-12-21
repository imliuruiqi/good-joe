"""Pure coordinate conversion and image scaling utilities."""

from __future__ import annotations

from iris.core.types import DisplayInfo, NormalizedPoint, PixelPoint, PixelSize


def clamp01(value: float) -> float:
    """Clamp a floating-point coordinate to `[0.0, 1.0]`."""
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def pixel_to_normalized(
    point: PixelPoint | tuple[float, float],
    size: PixelSize,
    *,
    clamp: bool = True,
) -> NormalizedPoint:
    """Convert pixel coordinates within an image of `size` to `[0.0, 1.0]`."""
    px = float(point.x) if isinstance(point, PixelPoint) else float(point[0])
    py = float(point.y) if isinstance(point, PixelPoint) else float(point[1])

    nx = px / float(size.width)
    ny = py / float(size.height)

    if clamp:
        nx = clamp01(nx)
        ny = clamp01(ny)

    return NormalizedPoint(x=nx, y=ny)


def normalized_to_pixel(point: NormalizedPoint, size: PixelSize) -> PixelPoint:
    """Convert a normalized point to integer pixel coordinates within `size`."""
    max_x = max(size.width - 1, 0)
    max_y = max(size.height - 1, 0)
    px = min(max_x, max(0, round(point.x * max_x)))
    py = min(max_y, max(0, round(point.y * max_y)))
    return PixelPoint(x=px, y=py)


def normalized_to_display_pixel(
    point: NormalizedPoint,
    display: DisplayInfo,
) -> PixelPoint:
    """Map a normalized point on `display` to desktop physical pixel coordinates."""
    local = normalized_to_pixel(point, display.size)
    return PixelPoint(x=display.left + local.x, y=display.top + local.y)


def display_pixel_to_normalized(
    point: PixelPoint,
    display: DisplayInfo,
    *,
    clamp: bool = True,
) -> NormalizedPoint:
    """Map desktop physical pixel coordinates back to normalized display space."""
    local_x = float(point.x - display.left)
    local_y = float(point.y - display.top)
    return pixel_to_normalized((local_x, local_y), display.size, clamp=clamp)


def compute_thumbnail_size(original: PixelSize, max_size: int) -> PixelSize:
    """Compute exact target dimensions matching `PIL.Image.thumbnail((max_size, max_size))`."""
    if max_size <= 0:
        raise ValueError(f"max_size must be positive, got {max_size}")

    w, h = original.width, original.height
    if w <= max_size and h <= max_size:
        return original

    if w >= h:
        new_w = max_size
        new_h = max(1, round(h * (max_size / float(w))))
    else:
        new_h = max_size
        new_w = max(1, round(w * (max_size / float(h))))

    return PixelSize(width=new_w, height=new_h)


def pixel_to_win32_absolute(
    point: PixelPoint,
    *,
    virtual_left: int,
    virtual_top: int,
    virtual_width: int,
    virtual_height: int,
) -> tuple[int, int]:
    """Convert virtual-desktop physical pixel coordinates to Win32 `[0, 65535]` absolute units.

    Used with `SendInput` + `MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`.
    """
    if virtual_width <= 0 or virtual_height <= 0:
        raise ValueError(
            f"Virtual screen dimensions must be positive, got {virtual_width}x{virtual_height}"
        )

    rel_x = point.x - virtual_left
    rel_y = point.y - virtual_top

    # Map pixel centers cleanly into [0, 65535]
    denom_x = max(virtual_width - 1, 1)
    denom_y = max(virtual_height - 1, 1)
    abs_x = round((rel_x * 65535.0) / denom_x)
    abs_y = round((rel_y * 65535.0) / denom_y)

    abs_x = max(0, min(65535, abs_x))
    abs_y = max(0, min(65535, abs_y))
    return abs_x, abs_y
