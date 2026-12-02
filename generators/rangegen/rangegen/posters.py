"""The calibration posters' and boards' pictures, drawn: nothing to download."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WHITE, BLACK = (245, 245, 240), (15, 15, 15)


def checkerboard(columns: int = 9, rows: int = 7, square: int = 120) -> Image.Image:
    """A camera calibration checkerboard: `columns` x `rows` squares, a white border."""
    border = square // 2
    picture = Image.new("RGB", (columns * square + 2 * border, rows * square + 2 * border), WHITE)
    pen = ImageDraw.Draw(picture)
    for c in range(columns):
        for r in range(rows):
            if (c + r) % 2 == 0:
                x, y = border + c * square, border + r * square
                pen.rectangle((x, y, x + square - 1, y + square - 1), fill=BLACK)
    return picture


def siemens_star(
    size: int = 1200, spokes: int = 36, *, radius: float = 0.3, bars: bool = True, screws: bool = False,
    middle: tuple[float, float] = (0.5, 0.5),
) -> Image.Image:
    """A Siemens star (`spokes` black wedges out to `radius` of the picture) ringed by bar groups
    at four angles (`bars`): sharpness. `screws`: a fixing screw in each corner, as a plate has;
    `middle`: where the star's middle is, as a share of the picture across and down."""
    picture = Image.new("RGB", (size, size), WHITE)
    pen = ImageDraw.Draw(picture)
    c, r = size * middle[0], size * radius
    cy = size * middle[1]
    if screws:
        for x in (size * 0.04, size * 0.96):
            for y in (size * 0.04, size * 0.96):
                pen.ellipse((x - size * 0.008, y - size * 0.008, x + size * 0.008, y + size * 0.008), fill=(60, 60, 60))
    for k in range(spokes):
        a0, a1 = 2 * math.pi * k / spokes, 2 * math.pi * (k + 0.5) / spokes
        pen.polygon(
            [
                (c, cy),
                (c + r * math.cos(a0), cy + r * math.sin(a0)),
                (c + r * math.cos(a1), cy + r * math.sin(a1)),
            ],
            fill=BLACK,
        )
    if not bars:
        return picture
    bar, gap = size // 60, size // 60
    for angle in range(0, 360, 45):
        a = math.radians(angle)
        along, across = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        for i in range(-3, 4):
            middle = np.array([c, cy]) + along * size * 0.42 + across * i * (bar + gap)
            ends = [middle - along * size * 0.06, middle + along * size * 0.06]
            pen.line([tuple(ends[0]), tuple(ends[1])], fill=BLACK, width=bar)
    return picture


def ramps(width: int = 1200, height: int = 900) -> Image.Image:
    """Grey, red, green and blue in ten steps each, black to full: exposure and colour."""
    picture = Image.new("RGB", (width, height), WHITE)
    pen = ImageDraw.Draw(picture)
    colours = [(1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    column = width // 4
    for i, (r, g, b) in enumerate(colours):
        for step in range(10):
            v = round(255 * step / 9)
            y = height * step // 10
            pen.rectangle(
                (i * column + 10, y + 5, (i + 1) * column - 10, y + height // 10 - 5),
                fill=(r * v, g * v, b * v),
            )
    return picture


def slanted_edge(size: int = 900, slant: float = 5.0) -> Image.Image:
    """A black square on white turned `slant` degrees: its edges measure sharpness (MTF)."""
    picture = Image.new("RGB", (size, size), WHITE)
    c, h = size / 2, size * 0.3
    a = math.radians(slant)
    corners = [
        (c + x * math.cos(a) - y * math.sin(a), c + x * math.sin(a) + y * math.cos(a))
        for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))
    ]
    ImageDraw.Draw(picture).polygon(corners, fill=BLACK)
    return picture


def board(text: str, width: int = 400, height: int = 800) -> Image.Image:
    """A distance board: `text` large, black on yellow."""
    picture = Image.new("RGB", (width, height), (240, 200, 30))
    pen = ImageDraw.Draw(picture)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", width // 3)
    box = pen.textbbox((0, 0), text, font=font)
    pen.text(((width - box[2]) / 2, (height - box[3]) / 2), text, fill=BLACK, font=font)
    return picture


def ground(length: float, width: float, behind: float, per_metre: int = 40) -> Image.Image:
    """The lane's ground from above, ahead up the picture: a 1 m checker, a ring every 5 m and
    a ray every 15° from the sensor's foot, labelled small; drawn twice as big and shrunk, so its
    lines stay smooth seen low."""
    big = per_metre * 2
    w, h = int(width * big), int((length + behind) * big)
    x = (np.arange(w) / big).astype(int)
    y = (np.arange(h) / big).astype(int)
    light = (x[None, :] + y[:, None]) % 2 == 0
    pixels = np.where(light[..., None], np.array((120, 120, 116), np.uint8), np.array((85, 85, 84), np.uint8))
    picture = Image.fromarray(pixels.astype(np.uint8))
    pen = ImageDraw.Draw(picture)
    font = ImageFont.truetype("DejaVuSans.ttf", round(big * 0.35))
    foot = (w / 2, length * big)  # the sensor's foot: `behind` metres up from the bottom edge
    ink = (215, 215, 210)
    for metres in range(5, int(length) + 1, 5):  # rings, their distance beside the middle ray
        r = metres * big
        pen.ellipse((foot[0] - r, foot[1] - r, foot[0] + r, foot[1] + r), outline=ink, width=4)
        pen.text((foot[0] + 10, foot[1] - r + 6), f"{metres} m", fill=ink, font=font)
    for degrees in range(-60, 61, 15):  # rays, their angle where they leave the 10 m ring
        a = math.radians(degrees)
        tip = (foot[0] - math.sin(a) * length * big, foot[1] - math.cos(a) * length * big)
        pen.line([foot, tip], fill=(200, 60, 50) if degrees == 0 else ink, width=4)
        if degrees:
            at = (foot[0] - math.sin(a) * 10.4 * big, foot[1] - math.cos(a) * 10.4 * big)
            pen.text(at, f"{abs(degrees)}°", fill=ink, font=font)
    return picture.resize((w // 2, h // 2), Image.Resampling.LANCZOS)


def grey_card(cells: list[list[int]], size: int = 600, *, screws: bool = False, aspect: float = 1.0) -> Image.Image:
    """A grey card: flat patches (rows of grey levels, 0-255) in a white border, as a plate carries;
    each patch `aspect` times as tall as wide; `screws`: a fixing screw in each corner of the border."""
    rows, cols = len(cells), len(cells[0])
    border, cell = size // 20, size // max(rows, cols)
    w, h = cols * cell, round(rows * cell * aspect)
    picture = Image.new("RGB", (w + 2 * border, h + 2 * border), (238, 238, 236))
    pen = ImageDraw.Draw(picture)
    for r, row in enumerate(cells):
        for c, v in enumerate(row):
            x0, y0 = border + c * w / cols, border + r * h / rows
            pen.rectangle((x0, y0, x0 + w / cols, y0 + h / rows), fill=(v, v, v))
    if screws:
        for x in (border / 2, picture.width - border / 2):
            for y in (border / 2, picture.height - border / 2):
                pen.ellipse((x - border * 0.22, y - border * 0.22, x + border * 0.22, y + border * 0.22), fill=(60, 60, 60))
    return picture


def note(text: str, width: int = 400, height: int = 260) -> Image.Image:
    """A paper note taped up: `text` in black marker on white, a strip of tape across its top."""
    from .charts import _font

    picture = Image.new("RGB", (width, height), (246, 246, 242))
    pen = ImageDraw.Draw(picture)
    pen.multiline_text((width * 0.12, height * 0.15), text, fill=(25, 25, 30), font=_font(height // 4), spacing=10)
    pen.rectangle((width * 0.4, 0, width * 0.6, height * 0.06), fill=(225, 190, 60))
    return picture

