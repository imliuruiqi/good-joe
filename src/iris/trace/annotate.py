"""Supersampled anti-aliased visual annotation renderer for Iris trace screenshots."""

from __future__ import annotations

import math
from collections.abc import Callable

from PIL import Image, ImageDraw, ImageFont

from iris.core.geometry import normalized_to_pixel
from iris.core.types import NormalizedBox, NormalizedPoint, Screenshot

_SS_FACTOR = 4
_MAX_SS_PATCH_PIXELS = 1_200_000
_BEACON_BLUE = (26, 115, 232)
_FAILED_RED = (217, 48, 37)
_PLANNER_SLATE = (95, 99, 104)
_OK_GREEN = (52, 168, 83)


def _composite_supersampled(
    canvas: Image.Image,
    bbox: tuple[int, int, int, int],
    draw_fn: Callable[[ImageDraw.ImageDraw, float, float, float], None],
    *,
    ss: int = _SS_FACTOR,
) -> None:
    """Draw vector-crisp anti-aliased geometry on a local supersampled RGBA patch."""
    x0 = max(0, bbox[0])
    y0 = max(0, bbox[1])
    x1 = min(canvas.width, bbox[2])
    y1 = min(canvas.height, bbox[3])
    pw = x1 - x0
    ph = y1 - y0
    if pw <= 0 or ph <= 0:
        return
    factor = ss
    while factor > 1 and (pw * factor) * (ph * factor) > _MAX_SS_PATCH_PIXELS:
        factor -= 1
    patch = Image.new("RGBA", (pw * factor, ph * factor), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patch)
    draw_fn(draw, float(x0), float(y0), float(factor))
    if factor > 1:
        patch = patch.resize((pw, ph), Image.Resampling.LANCZOS)
    canvas.alpha_composite(patch, dest=(x0, y0))


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    dash_len: float,
    gap_len: float,
    fill: tuple[int, int, int, int],
    width: int,
) -> None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux = dx / dist
    uy = dy / dist
    step = dash_len + gap_len
    pos = 0.0
    while pos < dist:
        seg_end = min(dist, pos + dash_len)
        sx = start[0] + ux * pos
        sy = start[1] + uy * pos
        ex = start[0] + ux * seg_end
        ey = start[1] + uy * seg_end
        draw.line([(sx, sy), (ex, ey)], fill=fill, width=width)
        pos += step


def _draw_dashed_circle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    *,
    segments: int,
    fill: tuple[int, int, int, int],
    width: int,
) -> None:
    step = (2.0 * math.pi) / segments
    arc_span = step * 0.58
    bbox = [cx - radius, cy - radius, cx + radius, cy + radius]
    for idx in range(segments):
        start_deg = math.degrees(idx * step)
        end_deg = math.degrees(idx * step + arc_span)
        draw.arc(bbox, start=start_deg, end=end_deg, fill=fill, width=width)


def _draw_dashed_rounded_rect(
    draw: ImageDraw.ImageDraw,
    rect: tuple[float, float, float, float],
    *,
    dash_len: float,
    gap_len: float,
    fill: tuple[int, int, int, int],
    stroke: tuple[int, int, int, int],
    width: int,
    radius: int,
) -> None:
    x0, y0, x1, y1 = rect
    draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill)
    # Dashed straight edges slightly inset from corners for clean Figma-style look
    inset = min(float(radius), max(0.0, (x1 - x0) / 4.0), max(0.0, (y1 - y0) / 4.0))
    edges = [
        ((x0 + inset, y0), (x1 - inset, y0)),
        ((x1, y0 + inset), (x1, y1 - inset)),
        ((x1 - inset, y1), (x0 + inset, y1)),
        ((x0, y1 - inset), (x0, y0 + inset)),
    ]
    for s_pt, e_pt in edges:
        _draw_dashed_line(
            draw, s_pt, e_pt, dash_len=dash_len, gap_len=gap_len, fill=stroke, width=width
        )
    if inset >= 1.5:
        d = inset * 2.0
        draw.arc([x0, y0, x0 + d, y0 + d], start=180, end=270, fill=stroke, width=width)
        draw.arc([x1 - d, y0, x1, y0 + d], start=270, end=360, fill=stroke, width=width)
        draw.arc([x1 - d, y1 - d, x1, y1], start=0, end=90, fill=stroke, width=width)
        draw.arc([x0, y1 - d, x0 + d, y1], start=90, end=180, fill=stroke, width=width)


def _draw_planner_box(
    canvas: Image.Image, box: NormalizedBox, *, screenshot: Screenshot, scale: float
) -> None:
    tl = normalized_to_pixel(NormalizedPoint(x=box.x1, y=box.y1), screenshot.size)
    br = normalized_to_pixel(NormalizedPoint(x=box.x2, y=box.y2), screenshot.size)
    pad = math.ceil(6 * scale)

    def _paint(draw: ImageDraw.ImageDraw, ox: float, oy: float, f: float) -> None:
        rect = ((tl.x - ox) * f, (tl.y - oy) * f, (br.x - ox) * f, (br.y - oy) * f)
        _draw_dashed_rounded_rect(
            draw,
            rect,
            dash_len=5.0 * scale * f,
            gap_len=3.5 * scale * f,
            fill=(*_PLANNER_SLATE, 13),
            stroke=(*_PLANNER_SLATE, 145),
            width=max(1, round(1.5 * scale * f)),
            radius=max(2, round(6 * scale * f)),
        )

    _composite_supersampled(canvas, (tl.x - pad, tl.y - pad, br.x + pad, br.y + pad), _paint)


def _draw_drift_connector(
    canvas: Image.Image,
    planner_point: NormalizedPoint,
    point: NormalizedPoint,
    *,
    screenshot: Screenshot,
    scale: float,
) -> None:
    p_px = normalized_to_pixel(planner_point, screenshot.size)
    g_px = normalized_to_pixel(point, screenshot.size)
    if math.hypot(p_px.x - g_px.x, p_px.y - g_px.y) < 2.0:
        return
    pad = math.ceil(6 * scale)
    bbox = (
        min(p_px.x, g_px.x) - pad,
        min(p_px.y, g_px.y) - pad,
        max(p_px.x, g_px.x) + pad,
        max(p_px.y, g_px.y) + pad,
    )

    def _paint(draw: ImageDraw.ImageDraw, ox: float, oy: float, f: float) -> None:
        s_pt = ((p_px.x - ox) * f, (p_px.y - oy) * f)
        e_pt = ((g_px.x - ox) * f, (g_px.y - oy) * f)
        _draw_dashed_line(
            draw,
            s_pt,
            e_pt,
            dash_len=4.0 * scale * f,
            gap_len=3.0 * scale * f,
            fill=(255, 255, 255, 195),
            width=max(2, round(2.6 * scale * f)),
        )
        _draw_dashed_line(
            draw,
            s_pt,
            e_pt,
            dash_len=4.0 * scale * f,
            gap_len=3.0 * scale * f,
            fill=(*_PLANNER_SLATE, 180),
            width=max(1, round(1.3 * scale * f)),
        )

    _composite_supersampled(canvas, bbox, _paint)


def _draw_planner_ring(
    canvas: Image.Image, planner_point: NormalizedPoint, *, screenshot: Screenshot, scale: float
) -> None:
    p_px = normalized_to_pixel(planner_point, screenshot.size)
    r = 7.0 * scale
    pad = math.ceil(r + 6 * scale)

    def _paint(draw: ImageDraw.ImageDraw, ox: float, oy: float, f: float) -> None:
        cx = (p_px.x - ox) * f
        cy = (p_px.y - oy) * f
        rf = r * f
        stroke_w = max(1, round(1.6 * scale * f))
        rim_w = stroke_w + max(1, round(1.8 * scale * f))
        draw.ellipse(
            [cx - rf, cy - rf, cx + rf, cy + rf],
            fill=(*_PLANNER_SLATE, 18),
            outline=(255, 255, 255, 225),
            width=rim_w,
        )
        _draw_dashed_circle(
            draw, cx, cy, rf, segments=10, fill=(*_PLANNER_SLATE, 225), width=stroke_w
        )

    _composite_supersampled(
        canvas, (p_px.x - pad, p_px.y - pad, p_px.x + pad, p_px.y + pad), _paint
    )


def _draw_precision_beacon(
    canvas: Image.Image,
    point: NormalizedPoint,
    *,
    screenshot: Screenshot,
    scale: float,
    beacon_rgb: tuple[int, int, int],
) -> None:
    g_px = normalized_to_pixel(point, screenshot.size)
    halo_r = 13.0 * scale
    white_r = 6.8 * scale
    dot_r = 4.8 * scale
    pad = math.ceil(halo_r + 6 * scale)

    def _paint(draw: ImageDraw.ImageDraw, ox: float, oy: float, f: float) -> None:
        cx = (g_px.x - ox) * f
        cy = (g_px.y - oy) * f
        hr = halo_r * f
        wr = white_r * f
        dr = dot_r * f
        ring_w = max(1, round(1.5 * scale * f))

        draw.ellipse(
            [cx - hr, cy - hr, cx + hr, cy + hr],
            fill=(*beacon_rgb, 44),
            outline=(*beacon_rgb, 140),
            width=ring_w,
        )
        shadow_r = wr + 0.9 * scale * f
        draw.ellipse(
            [
                cx - shadow_r,
                cy - shadow_r + 0.6 * scale * f,
                cx + shadow_r,
                cy + shadow_r + 0.6 * scale * f,
            ],
            fill=(0, 0, 0, 52),
        )
        draw.ellipse([cx - wr, cy - wr, cx + wr, cy + wr], fill=(255, 255, 255, 255))
        draw.ellipse([cx - dr, cy - dr, cx + dr, cy + dr], fill=(*beacon_rgb, 255))

    _composite_supersampled(
        canvas, (g_px.x - pad, g_px.y - pad, g_px.x + pad, g_px.y + pad), _paint
    )


def _draw_hud_pill(
    canvas: Image.Image, label: str, *, scale: float, succeeded: bool
) -> None:
    margin = round(14 * scale)
    font_size = max(12, round(13 * scale))
    dot_radius = 3.5 * scale
    pad_x = 12 * scale
    pad_y = 7 * scale
    gap = 8 * scale
    max_pill_w = max(80, canvas.width - 2 * margin)

    probe_font = ImageFont.load_default(size=font_size)
    probe_draw = ImageDraw.Draw(canvas)
    display_text = label
    text_w = probe_draw.textlength(display_text, font=probe_font)
    overhead = pad_x * 2 + dot_radius * 2 + gap
    if overhead + text_w > max_pill_w:
        while (
            len(display_text) > 4
            and overhead + probe_draw.textlength(display_text + "…", font=probe_font) > max_pill_w
        ):
            display_text = display_text[:-1]
        display_text = display_text.rstrip() + "…"
        text_w = probe_draw.textlength(display_text, font=probe_font)

    pill_w = min(max_pill_w, math.ceil(overhead + text_w))
    tb = probe_draw.textbbox((0, 0), display_text, font=probe_font)
    text_h = tb[3] - tb[1]
    pill_h = math.ceil(max(text_h + pad_y * 2, 26 * scale))
    dot_rgb = _OK_GREEN if succeeded else _FAILED_RED

    def _paint(draw: ImageDraw.ImageDraw, ox: float, oy: float, f: float) -> None:
        x0 = (margin - ox) * f
        y0 = (margin - oy) * f
        x1 = x0 + pill_w * f
        y1 = y0 + pill_h * f
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=(pill_h * f) / 2.0,
            fill=(24, 25, 27, 208),
            outline=(255, 255, 255, 42),
            width=max(1, round(1.0 * scale * f)),
        )
        dcx = x0 + (pad_x + dot_radius) * f
        dcy = (y0 + y1) / 2.0
        dr = dot_radius * f
        draw.ellipse([dcx - dr, dcy - dr, dcx + dr, dcy + dr], fill=(*dot_rgb, 255))
        hi_font = ImageFont.load_default(size=max(12, round(font_size * f)))
        hi_tb = draw.textbbox((0, 0), display_text, font=hi_font)
        hi_th = hi_tb[3] - hi_tb[1]
        tx = x0 + (pad_x + dot_radius * 2 + gap) * f
        ty = (y0 + y1 - hi_th) / 2.0 - hi_tb[1]
        draw.text((tx, ty), display_text, font=hi_font, fill=(241, 243, 244, 255))

    pad = math.ceil(4 * scale)
    _composite_supersampled(
        canvas,
        (margin - pad, margin - pad, margin + pill_w + pad, margin + pill_h + pad),
        _paint,
        ss=3,
    )


def annotate_screenshot(
    screenshot: Screenshot,
    *,
    point: NormalizedPoint | None = None,
    planner_point: NormalizedPoint | None = None,
    box: NormalizedBox | None = None,
    label: str | None = None,
    succeeded: bool = True,
) -> Image.Image:
    """Render modern Google/Figma anti-aliased markers (slate Planner estimate, blue beacon).

    Red (`#D93025`) is strictly reserved for failed steps (`succeeded=False`).
    """
    canvas = screenshot.to_pil().convert("RGBA")
    scale = max(1.0, min(canvas.width, canvas.height) / 1080.0)
    beacon_rgb = _BEACON_BLUE if succeeded else _FAILED_RED

    if box is not None:
        _draw_planner_box(canvas, box, screenshot=screenshot, scale=scale)
    if planner_point is not None and point is not None:
        _draw_drift_connector(canvas, planner_point, point, screenshot=screenshot, scale=scale)
    if planner_point is not None:
        _draw_planner_ring(canvas, planner_point, screenshot=screenshot, scale=scale)
    if point is not None:
        _draw_precision_beacon(
            canvas, point, screenshot=screenshot, scale=scale, beacon_rgb=beacon_rgb
        )
    if label:
        _draw_hud_pill(canvas, label, scale=scale, succeeded=succeeded)

    return canvas.convert("RGB")
