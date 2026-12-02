"""A scene's cameras rendered in headless Blender (Cycles), and a contact sheet of them: a look at a
USD scene that needs no Omniverse app, so a scene's design is not tied to one.

    from envirogen.tools import look
    sheet = look.render("PhotoLab.usda")                    # every camera -> <scene dir>/look_<time>/
    look.render("PhotoLab.usda", cameras=["Photo"], samples=128, exposure=1.0)
    look.fit_lights("PhotoLab.usda", "IMG_9286.jpeg", camera="Photo")  # how bright each light, to match

Blender reads each material's UsdPreviewSurface (what every renderer shows), not RTX's MDL:
colours and textures as a scene's fallbacks have them; glows only as its lights give light.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import config

SCRIPT = Path(__file__).with_name("look_blender.py")


def render(
    usd: str | Path, *, out: str | Path | None = None, cameras: list[str] | None = None, samples: int = 64,
    width: int = 1280, exposure: float = 0.0, light_scale: float = 1.0, ambient: float = 0.05,
    timeout: float = 1800, only_lights: list[str] | None = None, emission: bool = True,
    blocks: tuple[int, int] | None = None,
) -> Path:  # fmt: skip
    """Render `cameras` (all the scene's, if None) of `usd` with Cycles into `out` (default
    ``<scene dir>/look_<time>/``): ``<camera>.png`` each and ``sheet.jpg`` of them all. `exposure`
    in stops, `light_scale` on every light's intensity as Blender reads it, `ambient` a grey
    surround's strength. Returns the sheet."""
    usd = Path(usd).resolve()
    out = Path(out) if out else usd.parent / f"look_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    settings = dict(cameras=cameras or [], samples=samples, width=width, exposure=exposure,
                    light_scale=light_scale, ambient=ambient, only_lights=only_lights, emission=emission,
                    blocks=list(blocks) if blocks else None)  # fmt: skip
    cmd = [str(config.need("blender")), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SCRIPT), "--",
           str(usd), str(out), json.dumps(settings)]  # fmt: skip
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    for line in run.stdout.splitlines():
        if line.startswith("look:"):
            print(line, flush=True)
    if run.returncode != 0:
        raise SystemExit(
            f"Blender failed rendering {usd.name}:\n" + "\n".join((run.stdout + run.stderr).splitlines()[-30:])
        )
    return sheet(out)


def sheet(folder: str | Path, *, width: int = 2400) -> Path:
    """sheet.jpg in `folder`: its PNGs side by side in rows of two, each titled with its name."""
    from PIL import Image, ImageDraw

    folder = Path(folder)
    pictures = sorted(p for p in folder.glob("*.png"))
    if not pictures:
        raise FileNotFoundError(f"no pictures in {folder}")
    cols = min(2, len(pictures))
    cell = width // cols
    shots = []
    for p in pictures:
        im = Image.open(p).convert("RGB")
        im = im.resize((cell, round(cell * im.height / im.width)))
        ImageDraw.Draw(im).text((8, 6), p.stem, fill=(255, 255, 0))
        shots.append(im)
    rows = [shots[k : k + cols] for k in range(0, len(shots), cols)]
    heights = [max(im.height for im in row) for row in rows]
    out = Image.new("RGB", (width, sum(heights)), (20, 20, 20))
    y = 0
    for row, h in zip(rows, heights, strict=True):
        for k, im in enumerate(row):
            out.paste(im, (k * cell, y))
        y += h
    out.save(folder / "sheet.jpg", quality=88)
    return folder / "sheet.jpg"


def _pair(render: str | Path, photo: str | Path, width: int):
    from PIL import Image

    a = Image.open(photo).convert("RGB")
    b = Image.open(render).convert("RGB")
    size = (width, round(width * a.height / a.width))
    return a.resize(size), b.resize(size)


def _cell_box(name: str, size: tuple[int, int], grid: int, margin: float = 0.0) -> tuple[int, int, int, int]:
    col, row = ord(name[0].upper()) - ord("A"), int(name[1:]) - 1
    w, h = size[0] / grid, size[1] / grid
    return (round(max(0, (col - margin) * w)), round(max(0, (row - margin) * h)),
            round(min(size[0], (col + 1 + margin) * w)), round(min(size[1], (row + 1 + margin) * h)))  # fmt: skip


def compare(render: str | Path, photo: str | Path, out: str | Path, *, grid: int = 5, width: int = 1000) -> Path:
    """The reference `photo` and a `render` of the same view side by side, the same grid over both,
    its cells named as a spreadsheet's (columns A.., rows 1..), to dial a scene in a cell at a time
    (`cell`)."""
    from PIL import Image, ImageDraw

    a, b = _pair(render, photo, width)
    out_im = Image.new("RGB", (2 * width + 10, a.height), (255, 255, 255))
    for k, im in enumerate((a, b)):
        pen = ImageDraw.Draw(im)
        for g in range(1, grid):
            pen.line((im.width * g / grid, 0, im.width * g / grid, im.height), fill=(255, 0, 255), width=1)
            pen.line((0, im.height * g / grid, im.width, im.height * g / grid), fill=(255, 0, 255), width=1)
        for c in range(grid):
            for r in range(grid):
                pen.text(
                    (im.width * c / grid + 4, im.height * r / grid + 3), f"{chr(65 + c)}{r + 1}", fill=(255, 0, 255)
                )
        out_im.paste(im, (k * (width + 10), 0))
    out_im.save(out, quality=88)
    return Path(out)


def cell(render: str | Path, photo: str | Path, out: str | Path, name: str, *, grid: int = 5, width: int = 2000,
         margin: float = 0.25) -> Path:  # fmt: skip
    """Grid cell `name` ("C3") of the reference `photo` and of the `render`, side by side and
    enlarged, with `margin` of a cell round it."""
    from PIL import Image

    a, b = _pair(render, photo, width)
    box = _cell_box(name, a.size, grid, margin)
    ca, cb = a.crop(box), b.crop(box)
    out_im = Image.new("RGB", (ca.width * 2 + 10, ca.height), (255, 255, 255))
    out_im.paste(ca, (0, 0))
    out_im.paste(cb, (ca.width + 10, 0))
    out_im.save(out, quality=90)
    return Path(out)


def photo_blocks(photo: str | Path, blocks: tuple[int, int]) -> np.ndarray:
    """A photo's linear RGB (its sRGB undone) averaged over a grid of `blocks` (across, down)."""
    from PIL import Image

    bx, by = blocks
    im = Image.open(photo).convert("RGB")
    v = np.asarray(im.resize((bx * 8, by * 8), Image.Resampling.BOX), dtype=np.float64) / 255.0
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return lin.reshape(by, 8, bx, 8, 3).mean(axis=(1, 3))


def _nnls(A: np.ndarray, b: np.ndarray, iterations: int = 500) -> np.ndarray:
    """x >= 0 that minimises |A x - b| (Lawson and Hanson's active set)."""
    n = A.shape[1]
    x, free = np.zeros(n), np.zeros(n, bool)
    for _ in range(iterations):
        w = A.T @ (b - A @ x)
        if free.all() or w[~free].max(initial=0.0) <= 1e-12:
            break
        free[np.argmax(np.where(free, -np.inf, w))] = True
        while True:
            z = np.zeros(n)
            z[free] = np.linalg.lstsq(A[:, free], b, rcond=None)[0]
            if (z[free] > 0).all():
                x = z
                break
            bad = free & (z <= 0)
            alpha = np.min(x[bad] / (x[bad] - z[bad]))
            x = x + alpha * (z - x)
            free &= x > 1e-12
    return x


def solve_lights(parts: dict[str, np.ndarray], target: np.ndarray, *, clip: float = 0.85) -> tuple[dict, np.ndarray]:
    """How much of each part (a render's linear blocks with only that light on) adds up to `target`
    (the photo's linear blocks), and the colour all of them are then tinted (green 1): the brightness
    of each by non-negative least squares on all three channels, then the tint channel by channel.
    Blocks the photo has near white (`clip`, linear) are left out: what the photo clipped says
    nothing of how bright it was."""
    names = list(parts)
    keep = (target < clip).all(axis=-1).ravel()
    A = np.stack([parts[n].reshape(-1, 3)[keep] for n in names], axis=-1)  # blocks, rgb, parts
    b = target.reshape(-1, 3)[keep]
    w = _nnls(A.reshape(-1, len(names)), b.ravel())
    made = A @ w
    tint = (made * b).sum(axis=0) / np.maximum((made * made).sum(axis=0), 1e-12)
    return dict(zip(names, w, strict=True)), tint / tint[1]


def fit_lights(
    usd: str | Path, photo: str | Path, *, camera: str, samples: int = 32, width: int = 480,
    blocks: tuple[int, int] = (40, 30), out: str | Path | None = None,
) -> dict:  # fmt: skip
    """How bright each of the scene's lights, and its glowing surfaces together, would make
    `camera`'s render of `usd` look like `photo`: each rendered alone (no tone mapping, linear light
    averaged over `blocks`), then `solve_lights`. Returns {"lights": {name: times its brightness
    now}, "glow": times the glow's, "exposure": the stops the rest is (a light's brightness is
    relative to the exposure), "tint": the lights' colour then, (r, g, b) relative to now}."""
    from pxr import Usd, UsdLux

    usd = Path(usd).resolve()
    out = Path(out) if out else usd.parent / f"fit_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    stage = Usd.Stage.Open(str(usd))
    names = sorted(p.GetName() for p in stage.Traverse()  # each lamp, its parts (a panel's sides) with it
                   if p.HasAPI(UsdLux.LightAPI) and not p.GetParent().HasAPI(UsdLux.LightAPI))  # fmt: skip
    common = dict(cameras=[camera], samples=samples, width=width, ambient=0.0, blocks=blocks)
    parts = {}
    for name in names:
        render(usd, out=out / name, only_lights=[name], emission=False, **common)
        parts[name] = np.load(out / name / f"{camera}.npy")
    render(usd, out=out / "glow", only_lights=[], emission=True, **common)
    parts["glow"] = np.load(out / "glow" / f"{camera}.npy")
    weights, tint = solve_lights(parts, photo_blocks(photo, blocks))
    lit = [w for n, w in weights.items() if n != "glow" and w > 0]
    scale = float(np.median(lit)) if lit else 1.0
    return {"lights": {n: w / scale for n, w in weights.items() if n != "glow"}, "glow": weights["glow"] / scale,
            "exposure": float(np.log2(scale)), "tint": tuple(float(t) for t in tint)}  # fmt: skip
