"""Cameras that look at something, with RTX exposure and hints for the preview renderer.

The preview tool (`envirogen preview`) renders every camera under a scene's cameras prim and reads
these custom attributes, if present:

- ``preview:iso``: film ISO for this view (views under trees need more than views of the open);
- ``preview:pathTraced``: render it path traced (interiors lit by their windows);
- ``preview:settings``: extra carb settings for it, ``"/rtx/key=value /rtx/other=value"``.
"""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from .stage import ensure_parent


def look_at(
    stage: Usd.Stage,
    path: str,
    eye,
    target,
    *,
    focal: float = 24.0,
    aperture: float = 36.0,
    aspect: float = 16 / 9,
    clip: tuple[float, float] = (0.05, 5000.0),
    iso: float | None = None,
    shutter: float = 0.02,
    fstop: float = 5.0,
    path_traced: bool = False,
    settings: str = "",
) -> UsdGeom.Camera:
    """A camera at `eye` looking at `target` (Z up), in a full-frame 36 mm film back by default.
    With `iso`, the camera carries RTX exposure (ISO, `shutter` s, f/`fstop`) that Isaac Sim and
    ovrtx read, and the same ISO as ``preview:iso``."""
    ensure_parent(stage, path)
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(float(focal))
    cam.CreateHorizontalApertureAttr(float(aperture))
    cam.CreateVerticalApertureAttr(float(aperture / aspect))
    cam.CreateClippingRangeAttr(Gf.Vec2f(*map(float, clip)))
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    if np.allclose(np.cross(target - eye, [0, 0, 1]), 0):
        target = target + np.array([0, 1e-3, 0])  # straight down: SetLookAt needs some sideways
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye.tolist()), Gf.Vec3d(*target.tolist()), Gf.Vec3d(0, 0, 1))
    cam.AddTransformOp().Set(view.GetInverse())
    prim = cam.GetPrim()
    if iso is not None:
        prim.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
        cam.CreateExposureIsoAttr(float(iso))
        cam.CreateExposureTimeAttr(float(shutter))
        cam.CreateExposureFStopAttr(float(fstop))
        prim.CreateAttribute("preview:iso", Sdf.ValueTypeNames.Float, custom=True).Set(float(iso))
    if path_traced:
        prim.CreateAttribute("preview:pathTraced", Sdf.ValueTypeNames.Bool, custom=True).Set(True)
    if settings:
        prim.CreateAttribute("preview:settings", Sdf.ValueTypeNames.String, custom=True).Set(settings)
    return cam


def photo_lens(file) -> dict:
    """The lens and exposure a photo was taken with, from its EXIF, as `look_at`'s keywords:
    `focal` (its 35 mm-equivalent focal length), `aperture` (the width of a 35 mm frame's diagonal
    on the photo's shape: the same field of view), `aspect`, and `iso`, `shutter`, `fstop`."""
    import math

    from PIL import ExifTags, Image

    with Image.open(file) as im:
        exif = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in {**exif, **exif.get_ifd(ExifTags.IFD.Exif)}.items()}
        w, h = im.size
    diagonal = math.hypot(36.0, 24.0)  # a 35 mm frame's: what "35 mm equivalent" is measured on
    out = {"focal": float(tags["FocalLengthIn35mmFilm"]), "aperture": diagonal * w / math.hypot(w, h), "aspect": w / h}
    for key, tag in (("iso", "ISOSpeedRatings"), ("shutter", "ExposureTime"), ("fstop", "FNumber")):
        if tag in tags:
            out[key] = float(tags[tag])
    return out


def pointed(stage: Usd.Stage, path: str, eye, *, left: float = 0.0, up: float = 0.0, **look) -> UsdGeom.Camera:
    """A camera at `eye` pointed `left` degrees left of +Y and `up` degrees above level (as a photo
    was taken), otherwise as `look_at` (focal, aperture, aspect, iso ...)."""
    import math

    a, e = math.radians(left), math.radians(up)
    eye = np.asarray(eye, float)
    aim = eye + np.array([-math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)]) * 10.0
    return look_at(stage, path, eye, aim, **look)


def orbit_views(centre, radius: float, height: float, count: int = 4, start: float = 0.785) -> list[tuple]:
    """(eye, target) pairs circling `centre` at `radius` and `height` above it: quick overview cameras."""
    c = np.asarray(centre, float)
    out = []
    for k in range(count):
        a = start + 2 * np.pi * k / count
        out.append((c + [radius * np.cos(a), radius * np.sin(a), height], c))
    return out
