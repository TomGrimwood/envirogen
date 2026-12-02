"""The sensor sphere: a sphere round the sensors, its inside checkered in degrees.

The rig sits at the centre, on `Frames/SensorMount` (+Y ahead, +Z up). Every point of the
sphere is `RADIUS` away along a known direction: azimuth `az` degrees left of ahead (right is
negative), elevation `el` degrees up. Its inside is a checker of `CELL`-degree squares, a line
and its angles every `LINE` degrees, the horizon and straight ahead in red, so a camera's view
says its field of view at its edges and a lidar's returns say their directions exactly. A
light at the centre lights it evenly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike
from PIL import Image, ImageDraw, ImageFont
from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from . import truth

RADIUS = 10.0
#: The checker's squares, and the labelled lines, in degrees.
CELL, LINE = 5, 15
#: The texture's pixels a degree, and the sphere's facets a degree.
PER_DEGREE, FACET = 20, 2
FRAME = "/World/Frames/SensorMount"
#: The view a camera shows the test from (its place and what it looks at): inside the sphere,
#: behind the sensors and over them, the sensors and the sphere's checks ahead.
VIEW = ((-2.5, -5.5, 2.0), (0.0, 2.0, -0.3))
#: The light at the centre (nits): the sphere's inside about as bright as a sunlit wall.
LIGHT_INTENSITY = 2.0e6
LIGHT, DARK, INK, ACCENT = (200, 200, 196), (150, 150, 150), (40, 40, 48), (200, 60, 50)


def direction(az: ArrayLike, el: ArrayLike) -> np.ndarray:
    """Unit vectors `az` degrees left of +Y, `el` degrees up (n, 3)."""
    a, e = np.radians(az), np.radians(el)
    return np.stack([-np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)], axis=-1)


def angles(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth left of +Y and elevation up of directions `xyz` (n, 3), degrees."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return np.degrees(np.arctan2(-x, y)), np.degrees(np.arctan2(z, np.hypot(x, y)))


def write(folder: str | Path, name: str = "SensorSphere") -> Path:
    """The sphere in `folder`: `<name>.usda` (its mesh marked as the angle sphere, `truth`) and
    its texture. Returns the scene's file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.usda").unlink(missing_ok=True)  # remade in place
    texture().save(folder / "sphere.png")
    stage = Usd.Stage.CreateNew(str(folder / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().documentation = (
        "A sensor test range: a sphere checkered in degrees round /World/Frames/SensorMount "
        "(rangegen), marked so in /World/Sphere's semantics."
    )
    UsdGeom.Scope.Define(stage, "/World/Frames")
    UsdGeom.Xform.Define(stage, FRAME)
    _sphere(stage)
    light = UsdLux.SphereLight.Define(stage, "/World/Light")  # lights the inside evenly
    light.CreateRadiusAttr(0.3)
    light.CreateIntensityAttr(LIGHT_INTENSITY)
    light.CreateTreatAsPointAttr(False)
    from . import lab  # the corner view's frame, as the lab's (lab does not import this)

    lab.overview(stage, *VIEW)
    stage.Save()
    return folder / f"{name}.usda"


def dark_sphere(stage: Usd.Stage, radius: float) -> None:
    """The angle sphere `radius` round, dark to a lidar (rubber: 3 % at 905 nm, so it gives
    back little), not on record as the range's angle sphere: a backdrop."""
    _sphere(stage, radius, record=False)
    from . import lane

    lane.rtx(
        stage.GetPrimAtPath("/World/Looks/Sphere"),
        lane.Target("Backdrop", (0.0, 0.0, 0.0), (1.0, 1.0), base="rubber"),
    )


def _sphere(stage: Usd.Stage, radius: float = RADIUS, record: bool = True) -> None:
    """The sphere `radius` round, its faces facing in, its texture by direction (u: left to
    right as seen from inside, v: up); marked as the range's angle sphere (`record`)."""
    az = np.arange(180, -180 - FACET, -FACET, dtype=float)  # left to right, seen from inside
    el = np.arange(-90, 90 + FACET, FACET, dtype=float)
    a, e = np.meshgrid(az, el)
    points = direction(a, e).reshape(-1, 3) * radius
    uv = np.stack([(180 - a) / 360, (e + 90) / 180], axis=-1).reshape(-1, 2)
    columns = len(az)
    rows = np.arange(len(el) - 1)[:, None] * columns + np.arange(columns - 1)[None, :]
    quads = np.stack([rows, rows + columns, rows + columns + 1, rows + 1], axis=-1).reshape(-1, 4)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Sphere")
    if record:
        truth.sphere(mesh.GetPrim())
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * len(quads)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1).astype(np.int32)))
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    material = UsdShade.Material.Define(stage, "/World/Looks/Sphere")
    surface = UsdShade.Shader.Define(stage, "/World/Looks/Sphere/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, "/World/Looks/Sphere/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    image = UsdShade.Shader.Define(stage, "/World/Looks/Sphere/Texture")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./sphere.png")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    rgb = image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def texture() -> Image.Image:
    """The checker in soft greys; a hairline every `LINE` degrees, the horizon and straight
    ahead a little stronger; each square's angles small in it, at its corner nearest ahead and
    the horizon (the grid point they name; none near the poles): column 0 is 180° left, the
    middle straight ahead; row 0 straight up."""
    w, h = 360 * PER_DEGREE, 180 * PER_DEGREE
    col = np.arange(w) // (CELL * PER_DEGREE)
    row = np.arange(h) // (CELL * PER_DEGREE)
    light = (col[None, :] + row[:, None]) % 2 == 0
    pixels = np.where(light[..., None], np.array(LIGHT, np.uint8), np.array(DARK, np.uint8))
    picture = Image.fromarray(pixels.astype(np.uint8))
    pen = ImageDraw.Draw(picture)
    font = ImageFont.truetype("DejaVuSans.ttf", round(PER_DEGREE * 0.6))
    x_of = lambda az: (180 - az) * PER_DEGREE
    y_of = lambda el: (90 - el) * PER_DEGREE
    for az in range(-180, 181, LINE):
        pen.line([(x_of(az), 0), (x_of(az), h)], fill=ACCENT if az == 0 else INK, width=2)
    for el in range(-90, 91, LINE):
        pen.line([(0, y_of(el)), (w, y_of(el))], fill=ACCENT if el == 0 else INK, width=2)
    for az in range(-180, 180, CELL):  # each square's angles, at its corner nearest ahead
        for el in range(-75, 75, CELL):
            corner_az = az if az >= 0 else az + CELL
            corner_el = el if el >= 0 else el + CELL
            side = "L" if corner_az > 0 else "R" if corner_az < 0 else ""
            said = f"{abs(corner_az)}{side} {corner_el:+d}" if corner_el else f"{abs(corner_az)}{side} 0"
            middle = (
                int(x_of(az + CELL / 2)) // (CELL * PER_DEGREE),
                int(y_of(el + CELL / 2)) // (CELL * PER_DEGREE),
            )
            light = sum(middle) % 2 == 0  # as the checker has it
            box = pen.textbbox((0, 0), said, font=font)
            # Inside the square, against the corner it names: left of a meridian on the left
            # (it is the square's right edge there), right of one on the right; above the
            # parallel above the horizon, below it below.
            x = x_of(corner_az) - box[2] - 5 if az >= 0 else x_of(corner_az) + 5
            y = y_of(corner_el) - box[3] - 4 if el >= 0 else y_of(corner_el) + 4
            pen.text((x, y), said, fill=INK if light else (250, 250, 248), font=font)
    return picture
