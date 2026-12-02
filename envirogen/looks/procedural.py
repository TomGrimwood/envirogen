"""Textures made from numpy alone (no Pillow, so they also run inside Blender's Python).

- `tileable_noise`: a seamless noise field by spectral synthesis (wraps at its edges).
- `moss_set`: a generated moss texture set (Poly Haven has none), written into the shared store.
- `normal_from_height`: an OpenGL normal map from a height map.
- `detail_map`: a scan's high-pass detail (trenchgen's, for blending close-up detail into bakes).
- `plan_map`: any function of plan position rasterised over an area, for an MDL's top-down mask.
- `spray_paint`: aerosol marks on an image (trenchgen's survey paint).
- `scuffed_metal_set`: grey sheet metal, brushed, scuffed and scratched, with tape residue.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..field.noise import box_blur, smoothstep
from ..imageio import save_png

#: Texture sets made here rather than fetched, by id: textures.use() makes them on first use.
GENERATED: dict[str, Callable[[Path], None]] = {}


def tileable_noise(size: int, rng: np.random.Generator, *, scale: float = 16.0, falloff: float = 2.0) -> np.ndarray:
    """A [size, size] noise field, about -1..1, that tiles seamlessly: random phases filtered to
    features about size/scale pixels across, with power falling off as frequency^-falloff."""
    f = np.fft.fftfreq(size) * size
    fx, fy = np.meshgrid(f, f)
    r = np.hypot(fx, fy)
    amp = np.where(r > 0, (r / scale + 1e-9) ** (-falloff / 2) * np.exp(-((r / (scale * 4)) ** 2)), 0.0)
    spec = amp * np.exp(2j * np.pi * rng.random((size, size)))
    field = np.real(np.fft.ifft2(spec))
    return field / (np.abs(field).max() + 1e-12)


def normal_from_height(h: np.ndarray, strength: float = 4.0) -> np.ndarray:
    """An OpenGL (+Y up) tangent-space normal map, 0..1 RGB, from a wrapping height map (0..1)."""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength
    gy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * 0.5 * strength  # rows top-down: image y is down
    n = np.stack([-gx, -gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def cells(size: int, count: int, rng: np.random.Generator) -> np.ndarray:
    """Tileable cellular (Worley F1) distance, 0 at each of `count` random points, about 1 midway
    between neighbours: domes, cushions, cobbles."""
    pts = rng.random((count, 2)) * size
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.full((size, size), np.inf, np.float32)
    for px, py in pts:
        dx = np.abs(xx - px)
        dy = np.abs(yy - py)
        dx = np.minimum(dx, size - dx)
        dy = np.minimum(dy, size - dy)
        d = np.minimum(d, dx * dx + dy * dy)
    d = np.sqrt(d)
    return d / (size / math.sqrt(count) * 0.6)


def moss_set(folder: Path, size: int = 1024, seed: int = 11) -> None:
    """A moss texture set (diff, nor_gl, rough, disp) in `folder`: domed cushions of moss, fibrous,
    in greens with yellower tops, dark and brown in the gaps between them."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    name = folder.name
    dome = np.clip(1.25 - cells(size, 140, rng), 0, 1) ** 0.5  # cushions about 9 cm across at 0.8 m a tile
    small = np.clip(1 - cells(size, 900, rng), 0, 1) ** 0.8
    fibre = tileable_noise(size, rng, scale=300, falloff=0.4)
    broad = tileable_noise(size, rng, scale=5, falloff=2.5)
    h = np.clip(0.55 * dome + 0.25 * small + 0.12 * fibre + 0.1 * broad, 0, 1)
    gap = smoothstep(0.08, 0.25, h)
    top = smoothstep(0.5, 0.95, h)
    dark = np.array([0.05, 0.10, 0.025])
    green = np.array([0.11, 0.21, 0.04])
    yellow = np.array([0.30, 0.34, 0.08])
    brown = np.array([0.07, 0.05, 0.03])
    t = np.clip(0.5 + 0.5 * broad, 0, 1)[..., None]
    c = dark * (1 - top[..., None]) + (green * (1 - t) + yellow * t) * top[..., None]
    c = c * (0.8 + 0.4 * np.clip(0.5 + 0.5 * fibre, 0, 1))[..., None]
    c = brown * (1 - gap[..., None]) + c * gap[..., None]
    save_png(folder / f"{name}_diff.png", np.clip(c ** (1 / 2.2), 0, 1))
    save_png(folder / f"{name}_disp.png", h)
    save_png(folder / f"{name}_nor_gl.png", normal_from_height(h, 10.0))
    save_png(folder / f"{name}_rough.png", np.clip(0.75 + 0.2 * (1 - gap) + 0.05 * fibre, 0, 1))


GENERATED["envirogen_moss"] = moss_set


def scuffed_metal_set(folder: Path, size: int = 1024, seed: int = 5) -> None:
    """A worn metal texture set (diff, nor_gl, rough) in `folder`, a tile about 0.5 m across: grey
    sheet metal brushed along its width, light scuffs and fine scratches, dark smudges, and the
    yellowed, rougher residue of tape pulled off in strips."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    name = folder.name
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    brushed = np.roll(tileable_noise(size, rng, scale=size / 2, falloff=0.2), 0, 1)
    brushed = box_blur(brushed, 1)
    streak = box_blur(np.repeat(rng.normal(0, 1, (size, 1)), size, 1), 2)  # lines along the width
    broad = tileable_noise(size, rng, scale=4, falloff=2.5)
    base = np.array([0.56, 0.57, 0.58]) * (1 + 0.04 * streak + 0.03 * brushed + 0.05 * broad)[..., None]
    rough = 0.38 + 0.05 * broad + 0.02 * streak
    height = 0.5 + 0.02 * streak

    def segment_mask(n: int, length: float, width: float) -> np.ndarray:
        out = np.zeros((size, size), np.float32)
        for _ in range(n):
            p0 = rng.uniform(0, size, 2)
            ang = rng.uniform(0, math.pi)
            dv = np.array([math.cos(ang), math.sin(ang)]) * rng.uniform(0.3, 1.0) * length
            t = np.clip(((xx - p0[0]) * dv[0] + (yy - p0[1]) * dv[1]) / (dv @ dv), 0, 1)
            d = np.hypot(xx - p0[0] - t * dv[0], yy - p0[1] - t * dv[1])
            out = np.maximum(out, smoothstep(width, width * 0.3, d) * rng.uniform(0.4, 1.0))
        return out

    scratches = segment_mask(25, size * 0.1, 0.9)  # a few fine scratches
    scuffs = box_blur(segment_mask(18, size * 0.12, 6.0), 5)  # rubbed patches, dirt worked in
    smudge = np.clip(box_blur(segment_mask(12, size * 0.1, 12.0), 12) * 1.4, 0, 1)
    patchy = smoothstep(0.0, 0.5, tileable_noise(size, rng, scale=40, falloff=1.0))  # residue comes off unevenly
    tape = np.zeros((size, size), np.float32)
    for _ in range(4):  # where tape was pulled off: strips with frayed edges, the residue in patches
        cx, cy = rng.uniform(0.1, 0.9, 2) * size
        w, h = rng.uniform(0.12, 0.35) * size, rng.uniform(0.03, 0.06) * size
        ang = rng.uniform(-0.3, 0.3) + (math.pi / 2 if rng.random() < 0.4 else 0)
        u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
        v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
        fray = box_blur(rng.random((size, size)).astype(np.float32), 2) * h * 0.6
        strip = smoothstep(w / 2 + fray, w / 2 - 3 + fray, np.abs(u)) * smoothstep(
            h / 2 + fray, h / 2 - 3 + fray, np.abs(v)
        )
        tape = np.maximum(tape, strip * patchy * rng.uniform(0.5, 0.85))
    c = base * (1 + 0.12 * scratches)[..., None]
    c = c * (1 - 0.3 * scuffs - 0.45 * smudge)[..., None]
    residue = np.array([0.40, 0.38, 0.32])  # sticky, and dirt has stuck to it
    c = c * (1 - tape[..., None]) + residue * tape[..., None] * (0.85 + 0.15 * broad[..., None])
    rough = rough + 0.2 * scuffs - 0.05 * scratches + 0.4 * tape + 0.2 * smudge
    height = height + 0.05 * tape - 0.02 * scratches
    save_png(folder / f"{name}_diff.png", np.clip(c ** (1 / 2.2), 0, 1))
    save_png(folder / f"{name}_rough.png", np.clip(rough, 0, 1))
    save_png(folder / f"{name}_nor_gl.png", normal_from_height(np.clip(height, 0, 1), 3.0))


GENERATED["envirogen_scuffed_metal"] = scuffed_metal_set


def detail_map(diff_rgb: np.ndarray, nor_rgb: np.ndarray, radius: int) -> np.ndarray:
    """A scan's high-pass detail, RGBA 0..1 (from trenchgen's detail_map): R, G the normal's fine
    tilt (0.5 flat), B brightness over its local average (0.5 unchanged). `radius` in pixels is the
    cut-off: coarser than it the bake already has. Inputs are the scan's colour (sRGB 0..1) and
    OpenGL normal (0..1), the same size."""
    lum = (np.asarray(diff_rgb, float)[..., :3] ** 2.2) @ np.array((0.2126, 0.7152, 0.0722))
    nrm = np.asarray(nor_rgb, float)[..., :2] * 2 - 1

    def hp(f):
        return f - box_blur(f, radius, mode="wrap")

    out = np.ones(lum.shape + (4,), np.float32)
    out[..., 0] = np.clip(0.5 + 0.5 * hp(nrm[..., 0]), 0, 1)
    out[..., 1] = np.clip(0.5 + 0.5 * hp(nrm[..., 1]), 0, 1)
    out[..., 2] = np.clip(0.5 * lum / np.maximum(box_blur(lum, radius, mode="wrap"), 1e-4), 0, 1)
    return out


def plan_map(
    fn: Callable[[np.ndarray], np.ndarray], lo, hi, *, px_per_m: float = 4.0
) -> tuple[np.ndarray, tuple, tuple]:
    """fn(points [n, 2]) -> [n] or [n, c] values rasterised over lo..hi, top row first (as images are),
    with the map's origin and size in metres for an MDL's (p - origin) / size lookup."""
    lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
    w, h = np.maximum(np.ceil((hi - lo) * px_per_m).astype(int), 2)
    xs = lo[0] + (np.arange(w) + 0.5) / w * (hi[0] - lo[0])
    ys = lo[1] + (np.arange(h) + 0.5) / h * (hi[1] - lo[1])
    X, Y = np.meshgrid(xs, ys[::-1])
    v = np.asarray(fn(np.c_[X.ravel(), Y.ravel()]), float)
    img = v.reshape(h, w, *v.shape[1:])
    return img, tuple(lo.tolist()), tuple((hi - lo).tolist())


def spray_paint(px: np.ndarray, colour, blobs: int, marks: int, seed: int = 0) -> np.ndarray:
    """Aerosol paint on an image (rows bottom-up, sRGB 0..1): soft blobs with overspray and runs
    dripping down, and quick stroke marks (lines, an arrow). From trenchgen."""
    gen = np.random.default_rng(seed)
    H, W = px.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    col = np.array(colour) ** (1 / 2.2)
    paint = np.zeros((H, W))
    for _ in range(blobs):
        cx, cy = gen.uniform(0, W), gen.uniform(0.15 * H, H)
        rx, ry = gen.uniform(0.04, 0.12) * W, gen.uniform(0.03, 0.09) * H
        d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
        paint = np.maximum(paint, smoothstep(1.15, 0.7, d) * gen.uniform(0.8, 1.0))
        paint = np.maximum(paint, (gen.random((H, W)) < 0.18 * np.exp(-((d - 1.0) ** 2) * 3)) * 0.85)
        for _ in range(gen.integers(1, 4)):  # runs
            x0 = cx + gen.uniform(-0.7, 0.7) * rx
            L = gen.uniform(0.05, 0.2) * H
            w = gen.uniform(1.5, 3.0)
            run = smoothstep(w, w * 0.4, np.abs(xx - x0)) * (yy < cy - 0.5 * ry) * (yy > cy - 0.5 * ry - L)
            paint = np.maximum(paint, run * smoothstep(cy - 0.5 * ry - L, cy - 0.5 * ry - 0.6 * L, yy))
    for _ in range(marks):
        p0 = np.array([gen.uniform(0.1, 0.9) * W, gen.uniform(0.1, 0.9) * H])
        ang = gen.uniform(0, math.pi)
        L = gen.uniform(0.25, 0.5) * W
        segs = [(p0, p0 + L * np.array([math.cos(ang), math.sin(ang)]))]
        tip = segs[0][1]
        for da in (2.6, -2.6):
            segs.append((tip, tip + 0.18 * L * np.array([math.cos(ang + da), math.sin(ang + da)])))
        for a0, a1 in segs:
            dv = a1 - a0
            t = np.clip(((xx - a0[0]) * dv[0] + (yy - a0[1]) * dv[1]) / max(dv @ dv, 1e-9), 0, 1)
            d = np.hypot(xx - a0[0] - t * dv[0], yy - a0[1] - t * dv[1])
            w = 0.012 * W
            paint = np.maximum(paint, smoothstep(w * 1.6, w * 0.6, d) * (0.75 + 0.25 * gen.random((H, W))))
    a = np.clip(paint, 0, 1)[..., None] * 0.95
    out = px.copy()
    out[..., :3] = px[..., :3] * (1 - a) + col * a
    return out


def centre_glow(picture: np.ndarray, *, edge: float = 0.1, power: float = 2.0) -> np.ndarray:
    """Where a backlit picture (a lit sign's face) glows and how much: `picture` (H, W, 3, 0..1 or
    0..255) dimmed from 1 at its middle to `edge` at its corners, as one lamp behind a diffuser
    lights it; returns float 0..1, the same shape."""
    px = np.asarray(picture, dtype=np.float64)
    px = px / 255.0 if px.max() > 1.0 else px
    h, w = px.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x + 0.5) / w - 0.5, (y + 0.5) / h - 0.5) / math.hypot(0.5, 0.5)  # 0 middle, 1 corners
    fall = edge + (1.0 - edge) * (1.0 - np.clip(r, 0.0, 1.0)) ** power
    return px * fall[..., None]
