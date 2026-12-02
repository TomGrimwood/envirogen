"""Lights: a rectangle light where a panel or a strip light is, as RTX and other renderers read it."""

from __future__ import annotations

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux


def rect_light(stage: Usd.Stage, path: str, at, size, nits: float, *, kelvin: float = 5000.0, colour=(1.0, 1.0, 1.0),
               visible: bool = True, sides: float = 0.0, tilt: float = 45.0):  # fmt: skip
    """A rectangle light `size` (x, y metres) with its middle at `at`, shining down (its -Z), `nits`
    bright at `kelvin`, tinted `colour` (an LED's off the black-body line); seen as a lit panel by a
    camera if `visible`. With `sides` (metres), the fitting's sides glow too, as a surface-mounted
    panel's frosted edge does and lights what is up near the ceiling: four more as bright, that deep,
    round it, facing out and `tilt` degrees down (straight out, they light the ceiling beside the
    fitting as a hot halo), its children (``<name>_Side_PX`` and so on)."""
    # its folders made Xforms where untyped: Blender places a light under an untyped prim as if
    # that prim and all above it (and their transforms) were not there
    parent = Sdf.Path(path).GetParentPath()
    while parent != Sdf.Path.absoluteRootPath:
        prim = stage.GetPrimAtPath(parent)
        if not prim or not prim.GetTypeName():
            UsdGeom.Xform.Define(stage, parent)
        parent = parent.GetParentPath()

    def one(where: str, w: float, h: float):
        light = UsdLux.RectLight.Define(stage, where)
        light.CreateWidthAttr(float(w))
        light.CreateHeightAttr(float(h))
        light.CreateIntensityAttr(float(nits))
        light.CreateColorAttr(Gf.Vec3f(*map(float, colour)))
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(float(kelvin))
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(bool(visible))
        return light

    light = one(path, size[0], size[1])
    UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(*map(float, at)))
    if sides > 0:
        sx, sy = size[0] / 2, size[1] / 2
        leaf = Sdf.Path(path).name
        t = 90.0 - tilt
        for tag, offset, turn, w, h in (  # each turned so its -Z looks out (and `tilt` down)
            ("PX", (sx, 0, sides / 2), (0, -t, 0), sides, size[1]), ("NX", (-sx, 0, sides / 2), (0, t, 0), sides, size[1]),
            ("PY", (0, sy, sides / 2), (t, 0, 0), size[0], sides), ("NY", (0, -sy, sides / 2), (-t, 0, 0), size[0], sides),
        ):  # fmt: skip
            side = one(f"{path}/{leaf}_Side_{tag}", w, h)
            x = UsdGeom.Xformable(side)
            x.AddTranslateOp().Set(Gf.Vec3d(*map(float, offset)))
            x.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, turn)))
    return light
