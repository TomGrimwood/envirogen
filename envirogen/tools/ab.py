"""Two builds side by side, from the same cameras: what changed, seen.

    envirogen ab A/A.usda B/B.usda [--only cam ...] [--out dir] [--cameras a|own] [--pt]

Renders A's cameras in A and, through a small layer carrying A's camera prims over B (so both are
seen from exactly the same places, even cameras only A has), in B; then a labelled mosaic (`ab.jpg`,
and pages of four rows) with A on the left. Renders that are mostly saturated red (an MDL that did
not compile: RTX's error colour) or one flat colour are said. `--cameras own` renders each build's
own cameras of those names instead.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .isaac import preview

#: Where comparisons go, unless said.
OUT = Path("/opt/omniverse/output/envirogen-ab")
#: Rows a page of the mosaic.
PAGE = 4


def cameras(usd: str | Path) -> dict[str, str]:
    """The scene's cameras: name -> prim path."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd), Usd.Stage.LoadNone)
    return {p.GetName(): str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)}


def with_cameras(scene: str | Path, source: str | Path, names: list[str], out: Path) -> Path:
    """A layer over `scene` with `source`'s cameras `names` copied in, each where `source` has it (its
    world transform, lens and exposure), and `scene`'s own cameras of those names switched off:
    `scene` seen from `source`'s cameras alone."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    src = Usd.Stage.Open(str(source), Usd.Stage.LoadNone)
    layer = Sdf.Layer.CreateNew(str(out))
    layer.subLayerPaths.append(str(Path(scene).resolve()))
    stage = Usd.Stage.Open(layer)
    for name, path in cameras(scene).items():  # its own cameras of those names off: A's alone are seen
        if name in names:
            stage.OverridePrim(path).SetActive(False)
    cache = UsdGeom.XformCache()
    for name, path in cameras(source).items():
        if name not in names:
            continue
        cam = src.GetPrimAtPath(path)
        made = UsdGeom.Camera.Define(stage, f"/ABCameras/{name}")
        made.AddTransformOp().Set(Gf.Matrix4d(cache.GetLocalToWorldTransform(cam)))
        for attr in cam.GetAttributes():
            if attr.GetNamespace() == "xformOp" or attr.GetName() == "xformOpOrder" or not attr.HasAuthoredValue():
                continue
            to = made.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom())
            to.Set(attr.Get())
    layer.Save()
    return out


def problems(folder: Path) -> list[str]:
    """Renders in `folder` that went wrong: mostly saturated red (a failed MDL), or one flat colour."""
    from PIL import Image

    said = []
    for f in sorted(folder.glob("*.png")):
        im = np.asarray(Image.open(f).convert("RGB"), float)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        red = float(((r > 150) & (g < 0.45 * r) & (b < 0.45 * r)).mean())
        if red > 0.2:
            said.append(f"{folder.name}/{f.name}: {red:.0%} of it saturated red: an MDL that did not compile?")
        elif im.std() < 2.0:
            said.append(f"{folder.name}/{f.name}: one flat colour")
    return said


def mosaic(a: Path, b: Path, names: list[str], out: Path, labels=("A", "B"), width: int = 760) -> list[Path]:
    """`a`'s and `b`'s renders of `names` side by side, labelled: ab.jpg and pages ab_1.jpg, ...
    Returns the files."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    rows = []
    for n in names:
        fa, fb = a / f"{n}.png", b / f"{n}.png"
        if not (fa.exists() and fb.exists()):
            continue
        ia, ib = Image.open(fa).convert("RGB"), Image.open(fb).convert("RGB")
        h = int(ia.height * width / ia.width)
        row = Image.new("RGB", (2 * width + 8, h), "white")
        row.paste(ia.resize((width, h)), (0, 0))
        row.paste(ib.resize((width, h)), (width + 8, 0))
        d = ImageDraw.Draw(row)
        for x, label in ((0, labels[0]), (width + 8, labels[1])):
            text = f"{label}  {n}"
            box = d.textbbox((0, 0), text, font=font)
            d.rectangle((x + 8, 8, x + 24 + box[2], 16 + box[3]), fill=(0, 0, 0))
            d.text((x + 16, 12), text, fill="white", font=font)
        rows.append(row)
    if not rows:
        return []

    def page(part, file):
        sheet = Image.new("RGB", (part[0].width, sum(r.height + 8 for r in part)), "white")
        y = 0
        for r in part:
            sheet.paste(r, (0, y))
            y += r.height + 8
        sheet.save(file, quality=88)
        return file

    files = [page(rows, out / "ab.jpg")]
    if len(rows) > PAGE:
        files += [page(rows[k : k + PAGE], out / f"ab_{k // PAGE + 1}.jpg") for k in range(0, len(rows), PAGE)]
    return files


def ab(a: str | Path, b: str | Path, *, out: str | Path | None = None, only: list[str] | None = None,
       own: bool = False, pt: bool = False, labels=("A", "B")) -> tuple[list[Path], list[str]]:  # fmt: skip
    """Render `a` and `b` from `a`'s cameras (`only` those; `own`: each its own of those names) and put
    them side by side. Returns the mosaic files and what went wrong in the renders."""
    a, b = Path(a), Path(b)
    out = Path(out) if out else OUT / f"{a.stem}_vs_{b.stem}_{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in cameras(a) if not only or n in only]
    seen_b = b if own else with_cameras(b, a, names, out / "B_with_A_cameras.usda")
    preview(a, only=names, out=out / "A", pt=pt)
    preview(seen_b, only=names, out=out / "B", pt=pt)
    said = problems(out / "A") + problems(out / "B")
    return mosaic(out / "A", out / "B", names, out, labels=labels), said
