"""A top-down plan of a scene drawn with Pillow: the ground shaded by its relief, then whatever the
build draws on it (areas, lines, discs, points, labels, cameras), a scale bar and a title.

Every generator drew one of these by hand (trenchgen's debug_plan.py, forestgen's plan.py). It is
the quickest check of a layout: seconds, before any USD is written or Isaac Sim is started.

    sheet = PlanSheet(hf, px_per_m=8)
    sheet.area(polygon, fill=(200, 180, 120))
    sheet.line(route, colour=(220, 40, 40), width=0.3)
    sheet.discs(trees_xy, radii, fill=(40, 110, 40))
    sheet.camera(eye, target)
    sheet.save(run / "plan.png", title="Forest edge, seed 3")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .field.grid import Heightfield

SCALE_BARS = {1: 5, 2: 4, 5: 5, 10: 5, 20: 4, 50: 5, 100: 5, 200: 4, 500: 5}


def font(size: int = 14):
    return ImageFont.load_default(size=size)


class PlanSheet:
    def __init__(self, hf: Heightfield | None = None, *, lo=None, hi=None, px_per_m: float = 6.0,
                 contours: float | None = 1.0, base=(236, 232, 220)):  # fmt: skip
        """Over the heightfield's extent (or lo..hi), `px_per_m` pixels a metre, with the ground
        hillshaded and contour lines every `contours` m."""
        if hf is not None:
            lo, hi = hf.lo, hf.hi
        self.lo, self.hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
        self.ppm = float(px_per_m)
        w, h = np.ceil((self.hi - self.lo) * self.ppm).astype(int) + 1
        self.img = Image.new("RGB", (int(w), int(h)), base)
        if hf is not None:
            self._relief(hf, contours, np.asarray(base, float))
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def _relief(self, hf: Heightfield, every: float | None, base: np.ndarray) -> None:
        w, h = self.img.size
        xs = self.lo[0] + (np.arange(w) + 0.5) / self.ppm
        ys = self.hi[1] - (np.arange(h) + 0.5) / self.ppm
        X, Y = np.meshgrid(xs, ys)
        z = hf.sample(X, Y)
        n = hf.normal(X, Y)
        light = np.array([-0.5, 0.5, 0.7])
        shade = np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
        rgb = base[None, None, :] * (0.55 + 0.45 * shade[..., None])
        if every:
            band = np.floor(z / every)
            edge = (
                np.abs(np.diff(band, axis=0, prepend=band[:1])) + np.abs(np.diff(band, axis=1, prepend=band[:, :1]))
            ) > 0
            rgb[edge] *= 0.8
        self.img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

    def px(self, P) -> list[tuple[float, float]]:
        """Plan points [n, 2] (m) to pixel positions."""
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        x = (P[:, 0] - self.lo[0]) * self.ppm
        y = (self.hi[1] - P[:, 1]) * self.ppm
        return list(zip(x.tolist(), y.tolist(), strict=True))

    def area(self, poly, fill=(200, 180, 120, 160), outline=None) -> None:
        self.draw.polygon(self.px(poly), fill=tuple(fill), outline=tuple(outline) if outline else None)

    def mask(self, hf: Heightfield, mask: np.ndarray, colour=(60, 120, 200, 110)) -> None:
        """Tint the grid cells where mask is True (water, a material layer, blocked ground)."""
        w, h = self.img.size
        xs = self.lo[0] + (np.arange(w) + 0.5) / self.ppm
        ys = self.hi[1] - (np.arange(h) + 0.5) / self.ppm
        X, Y = np.meshgrid(xs, ys)
        j, i = hf.index(np.stack([X, Y], -1))
        m = np.asarray(mask, bool).reshape(hf.shape)[j, i]
        over = np.zeros((h, w, 4), np.uint8)
        over[m] = colour
        self.img = Image.alpha_composite(self.img.convert("RGBA"), Image.fromarray(over)).convert("RGB")
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def line(self, path, colour=(200, 40, 40), width: float = 0.2, closed: bool = False) -> None:
        """A polyline `width` metres wide (at least 1 px)."""
        pts = self.px(path)
        if closed:
            pts.append(pts[0])
        self.draw.line(pts, fill=tuple(colour), width=max(1, int(width * self.ppm)), joint="curve")

    def discs(self, P, radii, fill=(40, 110, 40, 200), outline=None) -> None:
        r = np.broadcast_to(np.asarray(radii, float), len(np.atleast_2d(P))) * self.ppm
        for (x, y), rr in zip(self.px(P), r, strict=True):
            rr = max(rr, 1.0)
            self.draw.ellipse(
                (x - rr, y - rr, x + rr, y + rr), fill=tuple(fill), outline=tuple(outline) if outline else None
            )

    def points(self, P, colour=(20, 20, 20), size: int = 2) -> None:
        for x, y in self.px(P):
            self.draw.rectangle((x - size, y - size, x + size, y + size), fill=tuple(colour))

    def label(self, at, text: str, colour=(0, 0, 0), size: int = 13) -> None:
        (x, y), = self.px(at)  # fmt: skip
        self.draw.text((x + 4, y - size - 2), text, fill=tuple(colour), font=font(size))

    def camera(self, eye, target, name: str = "", colour=(30, 60, 200)) -> None:
        e, t = np.asarray(eye, float)[:2], np.asarray(target, float)[:2]
        d = t - e
        d = d / max(np.linalg.norm(d), 1e-9) * 3.0
        self.line([e, e + d], colour, 0.15)
        self.points([e], colour, 3)
        if name:
            self.label(e, name, colour, 11)

    def scale_bar(self, margin: int = 14, bar_h: int = 7) -> None:
        fits = [L for L in SCALE_BARS if L * self.ppm <= 0.3 * self.img.width]
        L = max(fits) if fits else min(SCALE_BARS)
        n, seg = SCALE_BARS[L], L * self.ppm / SCALE_BARS[L]
        x0, y0 = margin, self.img.height - margin - bar_h
        self.draw.rectangle((x0 - 6, y0 - 22, x0 + L * self.ppm + 24, y0 + bar_h + 6), fill=(255, 255, 255))
        for k in range(n):
            self.draw.rectangle((x0 + k * seg, y0, x0 + (k + 1) * seg, y0 + bar_h),
                                fill=(0, 0, 0) if k % 2 == 0 else (255, 255, 255), outline=(0, 0, 0))  # fmt: skip
        for x, text in ((x0, "0"), (x0 + L * self.ppm, f"{L} m")):
            self.draw.text((x - 4, y0 - 20), text, fill=(0, 0, 0), font=font(13))

    def save(self, path: str | Path, title: str = "", notes: list[str] | None = None) -> Path:
        self.scale_bar()
        img = self.img
        lines = ([title] if title else []) + list(notes or [])
        if lines:
            head = Image.new("RGB", (img.width, 22 * len(lines) + 10), (20, 20, 20))
            d = ImageDraw.Draw(head)
            for k, text in enumerate(lines):
                d.text((10, 6 + 22 * k), text, fill=(255, 255, 255), font=font(16 if k == 0 and title else 13))
            out = Image.new("RGB", (img.width, img.height + head.height))
            out.paste(head, (0, 0))
            out.paste(img, (0, head.height))
            img = out
        img.save(path)
        return Path(path)
