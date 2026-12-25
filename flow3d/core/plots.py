"""Small line charts and point pictures, drawn without a plotting library."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK, GRID, PAPER = (40, 40, 48), (222, 222, 228), (255, 255, 255)
# Colors that stay different for color-blind readers. Lines also differ in their dashes.
COLORS = [(0, 114, 178), (213, 94, 0), (0, 158, 115), (204, 121, 167), (90, 90, 90)]
DASHES = [(1, 0), (9, 5), (3, 4), (14, 4), (6, 9)]
MARGIN = (64, 34, 16, 44)  # left, top, right, bottom


def _font(size: int):
    return ImageFont.load_default(size)


def _ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round numbers between low and high."""
    raw = (high - low) / count
    power = 10 ** math.floor(math.log10(raw))
    step = min((m * power for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    first = math.ceil(low / step - 1e-9)
    return [k * step for k in range(first, math.floor(high / step + 1e-9) + 1)]


def _dashed(draw, points, color, dash) -> None:
    """A line of small pieces, some of them left out."""
    on, off = dash
    if off == 0:
        draw.line(points, fill=color, width=2, joint="curve")
        return
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:], strict=True):
        length = math.hypot(x1 - x0, y1 - y0)
        pieces = max(1, int(length / 2))
        for i in range(pieces):
            if (travelled + length * i / pieces) % (on + off) < on:
                a, b = i / pieces, (i + 1) / pieces
                ends = (
                    x0 + a * (x1 - x0),
                    y0 + a * (y1 - y0),
                    x0 + b * (x1 - x0),
                    y0 + b * (y1 - y0),
                )
                draw.line(ends, fill=color, width=2)  # fmt: skip
        travelled += length


def line_plot(
    lines: dict[str, tuple],
    title: str,
    across: str,
    up: str,
    log: bool = False,
    size: tuple[int, int] = (640, 360),
) -> Image.Image:
    """Lines from {"name": (x values, y values)}. With `log`, each step up is a factor."""
    data = {k: (np.asarray(x, float), np.asarray(y, float)) for k, (x, y) in lines.items()}
    if log:
        data = {k: (x, np.log10(np.maximum(y, 1e-12))) for k, (x, y) in data.items()}
    xs, ys = (np.concatenate([d[i] for d in data.values()]) for i in (0, 1))
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = (y1 - y0) * 0.06 or 0.5
    y0, y1, x1 = y0 - pad, y1 + pad, x1 if x1 > x0 else x0 + 1
    (w, h), (left, top, right, bottom) = size, MARGIN
    picture = Image.new("RGB", size, PAPER)
    draw = ImageDraw.Draw(picture)

    def place(x, y):
        across_ = left + (x - x0) / (x1 - x0) * (w - left - right)
        return across_, h - bottom - (y - y0) / (y1 - y0) * (h - top - bottom)

    for y in _ticks(y0, y1):
        level = place(x0, y)[1]
        draw.line([(left, level), (w - right, level)], fill=GRID)
        draw.text((left - 6, level), f"{10**y if log else y:.3g}", INK, _font(11), anchor="rm")
    for x in _ticks(x0, x1):
        draw.text((place(x, y0)[0], h - bottom + 5), f"{x:g}", INK, _font(11), anchor="mt")
    draw.text((left, 8), title, INK, _font(14))
    draw.text(((left + w - right) / 2, h - 8), across, INK, _font(12), anchor="mb")
    draw.text((left - 56, top - 6), up, INK, _font(11), anchor="lm")
    for i, (name, (x, y)) in enumerate(data.items()):
        color, dash = COLORS[i % 5], DASHES[i % 5]
        points = [place(a, b) for a, b in zip(x, y, strict=True)]
        _dashed(draw, points, color, dash)
        level = top + 10 + 17 * i
        _dashed(draw, [(w - right - 28, level), (w - right - 4, level)], color, dash)
        draw.text((w - right - 34, level), name, INK, _font(12), anchor="rm")
    return picture


def point_plot(
    panels: list[tuple], limit: float = 2.5, size: int = 220, dot: float = 1.3
) -> Image.Image:
    """2D points side by side. Each panel is (title, points) or (title, points, group numbers)."""
    head = 24
    picture = Image.new("RGB", (len(panels) * size, size + head), PAPER)
    draw = ImageDraw.Draw(picture)
    for i, (title, points, *groups) in enumerate(panels):
        points = np.asarray(points, float)
        group = np.asarray(groups[0]) if groups else np.zeros(len(points), int)
        left = i * size
        draw.rectangle([left + 3, head, left + size - 4, head + size - 4], outline=GRID)
        draw.text((left + size / 2, 5), title, INK, _font(13), anchor="mt")
        for (x, y), g in zip(points, group, strict=True):
            if abs(x) < limit and abs(y) < limit:
                px = left + size * (0.5 + 0.49 * x / limit)
                py = head + size * (0.5 - 0.49 * y / limit)
                draw.ellipse([px - dot, py - dot, px + dot, py + dot], fill=COLORS[g % 5])
    return picture
