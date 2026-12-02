"""The optics lab's study charts beyond the usual calibration boards, drawn: a dead-leaves
texture chart, a zone plate, an OECF grey ring, an IT8-style colour target, a distortion dot
grid, a Ronchi ruling and a focus ruler. Each as a picture, as `charts` draws its own."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .charts import _font
from .posters import BLACK, WHITE


def dead_leaves(size: int = 1200, discs: int = 6000, seed: int = 4) -> Image.Image:
    """A dead-leaves chart (as IEEE P1858 has for texture): grey discs of sizes falling off as
    1 / r^3, laid one over another until the square is covered, a grey border and step wedge."""
    rng = np.random.default_rng(seed)
    picture = Image.new("L", (size, size), 128)
    pen = ImageDraw.Draw(picture)
    low, high = size / 400, size / 10
    for _ in range(discs):
        r = (low**-2 - rng.random() * (low**-2 - high**-2)) ** -0.5  # density ~ 1/r^3
        x, y, v = rng.uniform(0, size), rng.uniform(0, size), int(rng.uniform(20, 235))
        pen.ellipse((x - r, y - r, x + r, y + r), fill=v)
    framed = Image.new("RGB", (size + 160, size + 220), (128, 128, 128))
    framed.paste(picture.convert("RGB"), (80, 80))
    pen = ImageDraw.Draw(framed)
    for k in range(10):  # a step wedge under it
        v = round(255 * k / 9)
        pen.rectangle((80 + k * size / 10, size + 110, 80 + (k + 1) * size / 10, size + 190), fill=(v, v, v))
    return framed


def zone_plate(size: int = 1200) -> Image.Image:
    """A Fresnel zone plate: cos(k r^2), its rings closing in until they alias near the edge."""
    y, x = np.mgrid[0:size, 0:size].astype(float)
    r2 = ((x - size / 2) ** 2 + (y - size / 2) ** 2) / (size / 2) ** 2
    v = 0.5 + 0.5 * np.cos(math.pi * size / 4 * r2)  # at a pixel's Nyquist at its edge
    return Image.fromarray((v * 255).astype(np.uint8)).convert("RGB")


def oecf(size: int = 1200, patches: int = 20) -> Image.Image:
    """An OECF chart (as ISO 14524): grey patches round a ring, each darker than the last, from
    white to near black (densities 0.05 to 3.0 by even steps), on mid grey."""
    picture = Image.new("RGB", (size, size), (110, 110, 110))
    pen = ImageDraw.Draw(picture)
    c, ring, r = size / 2, size * 0.37, size * 0.045
    for k in range(patches):
        density = 0.05 + (3.0 - 0.05) * k / (patches - 1)
        v = round(255 * (10**-density) ** (1 / 2.2))
        a = 2 * math.pi * k / patches - math.pi / 2
        x, y = c + ring * math.cos(a), c + ring * math.sin(a)
        pen.rectangle((x - r, y - r, x + r, y + r), fill=(v, v, v))
    pen.ellipse((c - r * 1.4, c - r * 1.4, c + r * 1.4, c + r * 1.4), fill=(245, 245, 245))
    return picture


def it8(columns: int = 22, rows: int = 12, patch: int = 60, seed: int = 8) -> Image.Image:
    """An IT8-style colour target: rows of patches through hues, lightnesses and saturations, a
    grey scale along the foot."""
    rng = np.random.default_rng(seed)
    gap = patch // 8
    picture = Image.new(
        "RGB", (columns * (patch + gap) + gap, (rows + 1) * (patch + gap) + 3 * gap), (40, 40, 40)
    )
    pen = ImageDraw.Draw(picture)
    for r in range(rows):
        for c in range(columns):
            hue, light, sat = c / columns, 0.25 + 0.6 * (r % 6) / 5, 0.35 + 0.6 * (r // 6)
            rgb = _hls(hue + rng.uniform(-0.01, 0.01), light, min(sat, 1.0))
            x, y = gap + c * (patch + gap), gap + r * (patch + gap)
            pen.rectangle((x, y, x + patch, y + patch), fill=rgb)
    for c in range(columns):
        v = round(255 * c / (columns - 1))
        x, y = gap + c * (patch + gap), 3 * gap + rows * (patch + gap)
        pen.rectangle((x, y, x + patch, y + patch), fill=(v, v, v))
    return picture


def _hls(h: float, l: float, s: float) -> tuple[int, int, int]:
    import colorsys

    return tuple(round(255 * v) for v in colorsys.hls_to_rgb(h % 1.0, l, s))  # type: ignore[return-value]


def dot_grid(columns: int = 25, rows: int = 17, spacing: int = 60) -> Image.Image:
    """A distortion dot grid: even black dots on white, its middle dot a ring, to read a lens's
    distortion off."""
    m = spacing
    picture = Image.new("RGB", ((columns - 1) * spacing + 2 * m, (rows - 1) * spacing + 2 * m), WHITE)
    pen = ImageDraw.Draw(picture)
    r = spacing * 0.18
    for j in range(rows):
        for i in range(columns):
            x, y = m + i * spacing, m + j * spacing
            middle = i == columns // 2 and j == rows // 2
            pen.ellipse((x - r, y - r, x + r, y + r), fill=WHITE if middle else BLACK, outline=BLACK, width=6)
    return picture


def ronchi(size: int = 1000, bands: tuple[int, ...] = (4, 8, 16, 32)) -> Image.Image:
    """A Ronchi ruling: equal black and white lines, in panels of `bands` line pairs each, finer
    and finer, upright and across."""
    picture = Image.new("RGB", (size, size), WHITE)
    pen = ImageDraw.Draw(picture)
    half = size // 2
    for k, pairs in enumerate(bands):
        x0, y0 = (k % 2) * half, (k // 2) * half
        step = half / pairs
        for p in range(pairs):
            if k % 2 == 0:
                pen.rectangle((x0 + p * step, y0, x0 + p * step + step / 2 - 1, y0 + half), fill=BLACK)
            else:
                pen.rectangle((x0, y0 + p * step, x0 + half, y0 + p * step + step / 2 - 1), fill=BLACK)
    return picture


def focus_ruler(length: int = 1600, width: int = 300) -> Image.Image:
    """A focus ruler, laid at 45 degrees before a lens: a millimetre scale along it, numbered
    every centimetre either side of a target in its middle where it is meant to focus."""
    picture = Image.new("RGB", (width, length), WHITE)
    pen = ImageDraw.Draw(picture)
    per_mm = length / 300  # 30 cm
    font = _font(int(per_mm * 4), bold=True)
    for mm in range(-150, 151):
        y = length / 2 - mm * per_mm
        long = width * (0.45 if mm % 10 == 0 else 0.3 if mm % 5 == 0 else 0.18)
        pen.line((0, y, long, y), fill=BLACK, width=3 if mm % 10 == 0 else 1)
        pen.line((width - long, y, width, y), fill=BLACK, width=3 if mm % 10 == 0 else 1)
        if mm % 10 == 0 and mm:
            pen.text((width * 0.42, y - per_mm * 2.2), f"{abs(mm) // 10}", fill=BLACK, font=font)
    c, r = width / 2, width * 0.22
    pen.ellipse((c - r, length / 2 - r, c + r, length / 2 + r), fill=BLACK)
    pen.rectangle((c - r * 0.15, length / 2 - r, c + r * 0.15, length / 2 + r), fill=WHITE)
    return picture
