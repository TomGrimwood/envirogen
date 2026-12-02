"""The firing range: a lane straight ahead of the sensors with targets at known places.

The rig sits on `Frames/SensorMount` at the origin, `HEIGHT` above the ground, looking along
+Y. On the ground: a 1 m checker, a ring every 5 m and a ray every 5°. Ahead (`TARGETS`):
calibration posters at 5 m (a checkerboard, a Siemens star, colour ramps, a slanted edge);
lidar surfaces at 10 m (paper, rubber, brick, aluminium, painted steel, retroreflective, wood,
concrete), each tagged as RTX's lidar reads materials (`omni:simready:nonvisual:*`); poles
every 10° at 13 m; glass at 15 m (forestgen's green window glass, as forestgen tags it and
marked visually transparent; clear; frosted) before a concrete wall at 17 m, to see whether a
lidar's beams get through; distance boards at 20, 30 and 40 m off to the right. They stand
in bands by height so nothing hides what is behind it. A sun lights it.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import forestgen
from envirogen.usd import tags
from forestgen import glass
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from . import posters, truth

HEIGHT = 1.6
#: forestgen's window glass material (its source), lit through its leaded quarries.
STAINED_GLASS = Path(forestgen.__file__).resolve().parent.parent / "assets" / "StainedGlass.mdl"
LENGTH, WIDTH, BEHIND = 60.0, 40.0, 5.0
FRAME = "/World/Frames/SensorMount"
#: How much forestgen's window glass glows (its hut's windows' setting).
GLOW = 60.0


@dataclass(frozen=True)
class Target:
    """Something on the lane: an upright panel facing the sensors, its middle at `at` (x
    right, y ahead, z up from the sensor), `size` (across, up) metres; what it looks like
    (`picture`, else `colour`) and is for a lidar (`base`, `coating`, `attributes`)."""

    name: str
    at: tuple[float, float, float]
    size: tuple[float, float]
    colour: tuple[float, float, float] = (0.8, 0.8, 0.8)
    picture: str | None = None
    base: str = "none"
    coating: str = "none"
    attributes: tuple[str, ...] = ("none",)
    opacity: float = 1.0
    thick: float = 0.02
    #: "forest_glass": forestgen's window glass (its StainedGlass.mdl through leaded quarries
    #: forestgen draws, written beside the scene), over the colour and opacity as its fallback.
    look: str | None = None
    #: Degrees it is turned further, left, from facing the sensors.
    turn: float = 0.0
    #: Degrees it leans back (its top away from the sensors; less than 0, towards them).
    tilt: float = 0.0
    #: Its surface's roughness, if not glass's (0.05) or paper's (0.6).
    rough: float | None = None


def azimuth(x: float, y: float) -> float:
    """Degrees left of ahead (+Y) of the point (x, y) seen from the sensor."""
    return math.degrees(math.atan2(-x, y))


def _on_arc(degrees: float, metres: float, z: float) -> tuple[float, float, float]:
    a = math.radians(degrees)
    return (-metres * math.sin(a), metres * math.cos(a), z)


def _row(y: float, names: list[str], step: float, **kw) -> list[tuple[str, tuple[float, float, float]]]:
    first = -step * (len(names) - 1) / 2
    return [(n, (first + i * step, y, kw.get("z", 0.0))) for i, n in enumerate(names)]


#: In bands by height and distance, so nothing ahead hides what is behind it from the sensors:
#: posters low at 5 m, lidar surfaces at 10 m, poles at 13 m, glass high at 15 m before a wall,
#: distance boards off to the right beyond the wall.
TARGETS: tuple[Target, ...] = (
    # Calibration posters at 5 m, 1.2 x 0.9 m, low.
    *(
        Target(name, at, (1.2, 0.9), picture=name, base="paper")
        for name, at in _row(5.0, ["checkerboard", "siemens_star", "ramps", "slanted_edge"], 1.6, z=-0.9)
    ),
    # Lidar surfaces at 10 m, 1 x 1 m, as RTX measured them.
    *(
        Target(name, at, (1.0, 1.0), colour, base=base, coating=coating, attributes=attributes)
        for (name, colour, base, coating, attributes), (_, at) in zip(
            (
                ("paper", (0.9, 0.9, 0.88), "paper", "none", ("none",)),
                ("rubber", (0.05, 0.05, 0.05), "rubber", "none", ("none",)),
                ("brick", (0.6, 0.3, 0.2), "brick", "none", ("none",)),
                ("aluminium", (0.75, 0.75, 0.78), "aluminum", "none", ("none",)),
                ("painted_steel", (0.2, 0.3, 0.6), "steel", "paint", ("none",)),
                ("retroreflective", (0.95, 0.7, 0.1), "plastic", "none", ("retroreflective",)),
                ("wood", (0.55, 0.4, 0.25), "wood", "none", ("none",)),
                ("concrete", (0.6, 0.6, 0.58), "concrete", "none", ("none",)),
            ),
            _row(10.0, ["?"] * 8, 2.0, z=-0.3),
            strict=True,
        )
    ),
    # Poles every 10 degrees at 13 m, 5 cm across, ground to 3 m up: angular resolution.
    *(
        Target(
            f"pole_{d:+d}",
            _on_arc(d, 13.0, 0.0),
            (0.05, 4.6),
            (0.9, 0.2, 0.2),
            base="steel",
            coating="paint",
        )
        for d in range(-60, 61, 10)
        if d
    ),
    # Glass at 15 m, high, before a concrete wall at 17 m: whether a lidar's beams get through
    # (where it reports two returns). forestgen's green window glass as forestgen tags it
    # (clear_glass, nothing else), and again marked visually transparent; clear and frosted.
    Target(
        "green_window",
        (-4.5, 15.0, 1.4),
        (2.0, 2.0),
        (0.7, 0.8, 0.66),
        base="clear_glass",
        opacity=0.5,
        look="forest_glass",
    ),
    Target(
        "green_window_transparent",
        (-1.5, 15.0, 1.4),
        (2.0, 2.0),
        (0.7, 0.8, 0.66),
        base="clear_glass",
        attributes=("visually_transparent",),
        opacity=0.5,
        look="forest_glass",
    ),
    Target(
        "clear_glass",
        (1.5, 15.0, 1.4),
        (2.0, 2.0),
        (0.9, 0.95, 1.0),
        base="clear_glass",
        attributes=("visually_transparent",),
        opacity=0.15,
    ),
    Target(
        "frosted_glass",
        (4.5, 15.0, 1.4),
        (2.0, 2.0),
        (0.9, 0.9, 0.95),
        base="frosted_glass",
        attributes=("visually_transparent",),
        opacity=0.5,
    ),
    Target("wall", (0.0, 17.0, 0.7), (14.0, 4.6), (0.75, 0.75, 0.72), base="concrete", thick=0.2),
    # Distance boards 30 degrees right, beyond the wall.
    *(
        Target(
            f"board_{m}m",
            _on_arc(-30.0, float(m), 0.5),
            (1.0, 2.0),
            picture=f"{m} m",
            base="wood",
            coating="paint",
        )
        for m in (20, 30, 40)
    ),
)


def write(folder: str | Path, name: str = "FiringRange") -> Path:
    """The lane in `folder`: `<name>.usda`, its pictures and forestgen's glass; every target's
    face and lidar material on record in it (`truth`). Returns the file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.usda").unlink(missing_ok=True)  # remade in place
    stage = Usd.Stage.CreateNew(str(folder / f"{name}.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.GetRootLayer().documentation = "A sensor firing range ahead of /World/Frames/SensorMount (rangegen). /World/Truth says what is where."
    UsdGeom.Scope.Define(stage, "/World/Frames")
    UsdGeom.Xform.Define(stage, FRAME)
    posters.ground(LENGTH, WIDTH, BEHIND).save(folder / "ground.png")
    _plane(
        stage,
        "/World/Ground",
        (0.0, (LENGTH - BEHIND) / 2, -HEIGHT),
        (WIDTH, LENGTH + BEHIND),
        "ground.png",
        "asphalt",
        flat=True,
    )
    drawn = {
        "checkerboard": posters.checkerboard,
        "siemens_star": posters.siemens_star,
        "ramps": posters.ramps,
        "slanted_edge": posters.slanted_edge,
    }
    for t in TARGETS:
        texture = None
        if t.picture:
            texture = f"{t.name}.png"
            (drawn[t.picture]() if t.picture in drawn else posters.board(t.picture)).save(folder / texture)
        _target(stage, t, texture)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1500.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(40.0, 0.0, 160.0))
    dome = UsdLux.DomeLight.Define(stage, "/World/Sky")
    dome.CreateIntensityAttr(400.0)
    for t in TARGETS:
        truth.target(stage, t, corners(t))
    stage.Save()
    return folder / f"{name}.usda"


def _target(stage: Usd.Stage, t: Target, texture: str | None) -> None:
    """An upright box `t.thick` deep, its face to the sensors carrying `texture` or its colour."""
    path = f"/World/Targets/{t.name.replace('+', 'p').replace('-', 'm')}"
    if t.look:  # a pane with texture coordinates, so its glass's picture lies across it
        mesh = _quad(stage, path, t.at, t.size, azimuth(*t.at[:2]) + t.turn)
        material = _material(stage, f"/World/Looks/{mesh.GetPrim().GetName()}", t, None)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    x, y, z = t.at
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
    yaw = azimuth(x, y) + t.turn  # turned to face the sensors, and `turn` more
    xform.AddRotateZOp().Set(yaw)
    if t.tilt:
        xform.AddRotateXOp().Set(-t.tilt)
    xform.AddScaleOp().Set(Gf.Vec3f(t.size[0], t.thick, t.size[1]))
    material = _material(stage, f"/World/Looks/{cube.GetPrim().GetName()}", t, texture)
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if texture:  # the picture on a plane just in front of its face
        _plane(
            stage,
            f"{path}_Face",
            face(t),
            t.size,
            texture,
            t.base,
            yaw=yaw,
            tilt=t.tilt,
        )


def _quad(
    stage: Usd.Stage,
    path: str,
    at,
    size,
    yaw: float = 0.0,
    flat: bool = False,
    down: bool = False,
    tilt: float = 0.0,
) -> UsdGeom.Mesh:
    """A rectangle `size` metres, its texture coordinates over it whole: flat, facing up (a
    floor) or `down` (a ceiling), or upright facing -Y turned `yaw` degrees."""
    w, h = size[0] / 2, size[1] / 2
    mesh = UsdGeom.Mesh.Define(stage, path)
    corners = (
        [(-w, -h, 0), (w, -h, 0), (w, h, 0), (-w, h, 0)]
        if flat
        else [(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)]
    )
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1] if down else [0, 1, 2, 3])
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    xform = UsdGeom.Xformable(mesh)
    xform.AddTranslateOp().Set(Gf.Vec3d(*at))
    if yaw:
        xform.AddRotateZOp().Set(yaw)
    if tilt:
        xform.AddRotateXOp().Set(-tilt)  # leaning back, as `Target.tilt`
    return mesh


def _plane(
    stage: Usd.Stage,
    path: str,
    at,
    size,
    texture: str,
    base: str,
    flat: bool = False,
    yaw: float = 0.0,
    rough: float | None = None,
    down: bool = False,
    coating: str = "none",
    tilt: float = 0.0,
) -> None:
    """A rectangle `size` metres carrying `texture`: flat on the ground (`flat`), or upright
    facing -Y turned `yaw` degrees."""
    mesh = _quad(stage, path, at, size, yaw, flat, down, tilt)
    flat_target = Target(Path(path).name, tuple(at), tuple(size), base=base, coating=coating, rough=rough)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        _material(stage, f"/World/Looks/{Path(path).name}", flat_target, texture)
    )


def _material(stage: Usd.Stage, path: str, t: Target, texture: str | None) -> UsdShade.Material:
    """A UsdPreviewSurface of `t`'s colour (or `texture`), opacity, and its lidar tags."""
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    if texture:
        reader = UsdShade.Shader.Define(stage, f"{path}/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        image = UsdShade.Shader.Define(stage, f"{path}/Texture")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{texture}")
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        rgb = image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    else:
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*t.colour))
    metal = t.base in ("aluminum", "steel", "mirror", "silver") and t.coating == "none"
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1.0 if metal else 0.0)
    rough = (
        t.rough if t.rough is not None else 0.0 if t.base == "mirror" else 0.05 if "glass" in t.base else 0.6
    )
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(t.opacity)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    folder = Path(stage.GetRootLayer().realPath).parent
    if t.look == "forest_glass":
        if not (folder / "StainedGlass.mdl").is_file():
            shutil.copy(STAINED_GLASS, folder / "StainedGlass.mdl")
        drawn = folder / "window_glass.png"
        if not drawn.is_file():
            glass.quarries(t.size[0], t.size[1], seed=7, file=drawn, arch="flat", spring=t.size[1])
        mdl = UsdShade.Shader.Define(stage, f"{path}/Glass")
        mdl.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        mdl.SetSourceAsset(Sdf.AssetPath("./StainedGlass.mdl"), "mdl")
        mdl.SetSourceAssetSubIdentifier("StainedGlass", "mdl")
        texture_input = mdl.CreateInput("glass", Sdf.ValueTypeNames.Asset)
        texture_input.Set(Sdf.AssetPath(f"./{drawn.name}"))
        texture_input.GetAttr().SetColorSpace("sRGB")
        mdl.CreateInput("glow", Sdf.ValueTypeNames.Float).Set(GLOW)  # as forestgen's hut's windows glow
        material.CreateSurfaceOutput("mdl").ConnectToSource(mdl.CreateOutput("out", Sdf.ValueTypeNames.Token))
    rtx(material.GetPrim(), t)
    return material


def rtx(prim: Usd.Prim, t: Target) -> None:
    """Target `t`'s material as RTX's lidar and radar read it, written on material `prim`: its
    `omni:simready:nonvisual` base, coating and attributes, NVIDIA's own words (refused if not)."""
    if (
        t.base not in tags.BASES
        or t.coating not in tags.COATINGS
        or not set(t.attributes) <= set(tags.ATTRIBUTES)
    ):
        raise ValueError(
            f"{t.name}: {t.base}, {t.coating}, {t.attributes} are not all RTX's non-visual words"
        )
    for key, kind, value in (
        ("base", Sdf.ValueTypeNames.Token, t.base),
        ("coating", Sdf.ValueTypeNames.Token, t.coating),
        ("attributes", Sdf.ValueTypeNames.TokenArray, list(t.attributes)),
    ):
        prim.CreateAttribute(f"{tags.NV}:{key}", kind, custom=True).Set(value)


def axes(t: Target) -> tuple[tuple[float, float, float], ...]:
    """`t`'s right, the way its face looks, and its up (unit vectors, x right, y ahead, z up from
    the sensor): facing the sensors, turned `t.turn` more, leaning back `t.tilt`."""
    yaw, lean = math.radians(azimuth(*t.at[:2]) + t.turn), math.radians(t.tilt)
    right = (math.cos(yaw), math.sin(yaw), 0.0)
    out = (math.cos(lean) * math.sin(yaw), -math.cos(lean) * math.cos(yaw), math.sin(lean))
    up = (-math.sin(lean) * math.sin(yaw), math.sin(lean) * math.cos(yaw), math.cos(lean))
    return right, out, up


def facing(t: Target) -> tuple[float, float]:
    """The way `t`'s face looks, across the floor (a unit vector; towards the sensors, turned
    `t.turn` more)."""
    a = math.radians(azimuth(*t.at[:2]) + t.turn)
    return (math.sin(a), -math.cos(a))


def face(t: Target, off: float = 0.002) -> tuple[float, float, float]:
    """The middle of `t`'s face: `off` metres out from its front, the way it faces."""
    _, n, _ = axes(t)
    out = t.thick / 2 + off
    return (t.at[0] + n[0] * out, t.at[1] + n[1] * out, t.at[2] + n[2] * out)


def corners(t: Target) -> list[tuple[float, float, float]]:
    """The four corners of `t`'s face (x right, y ahead, z up from the sensor): bottom left,
    bottom right, top right, top left, seen from the front."""
    c = face(t)
    right, _, up = axes(t)
    w, h = t.size[0] / 2, t.size[1] / 2
    return [
        (
            c[0] + sx * right[0] * w + sz * up[0] * h,
            c[1] + sx * right[1] * w + sz * up[1] * h,
            c[2] + sx * right[2] * w + sz * up[2] * h,
        )
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
