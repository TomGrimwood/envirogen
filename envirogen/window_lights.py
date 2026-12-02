"""Sunlight through stained glass, as lights: neither of RTX's renderers carries the sun through glass (a
path tracer's shadow rays stop at specular glass; real time's sun shadows do too), so each pane is cut
into cells, and each cell given a small focused light just inside, in the cell's colour. The lights are
aimed and dimmed by the sun as it is at run time by the `envirogen.window_lights` Kit extension
(`exts/envirogen.window_lights`): this module only makes them and writes what it needs.

    from envirogen import window_lights
    window_lights.add(stage)                       # every pane with a picture, in a layer being written

What the extension reads (and nothing else):
- one prim a window, `windowLights:outward` (float3, level unit vector out of the building),
  `windowLights:offset` (m the lights sit in from the glass along the ray), `windowLights:refIntensity`
  (the sun's intensity at which the base brightness is right);
- under it, sphere lights with `windowLights:onGlass` (float3, the cell's centre on the glass) and
  `windowLights:base` (its intensity with the reference sun square on to the glass).
The sun: `windowLights:sun` on the window prim if given (a path), else the DistantLight of the sky shown
(omni.kit.environment.core's /Environment/sky/<sky>), else the stage's first DistantLight.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: A cell whose brightest channel is below this is lead (or too dark to pass anything): no light. (Not
#: luminance: deep blue glass is dark by luminance and passes plenty of blue.)
LEAD = 0.08
#: A pane's picture: its glass material's colour texture (forestgen's StainedGlass.mdl `glass`, Kit's
#: OmniGlass `glass_color_texture`). Only glass: a textured surface is not a window.
PICTURE_INPUTS = ("inputs:glass", "inputs:glass_color_texture")


@dataclass
class Pane:
    """A planar pane: its prim, picture, outward normal and cells."""

    path: str
    picture: str
    outward: np.ndarray
    cells: np.ndarray  # [n, 3] centres on the glass
    colours: np.ndarray  # [n, 3] the picture's colour there, 0..1


def _picture(stage, prim) -> str:
    """The pane's picture (a resolved file path), from its bound material's shader, or ''."""
    from pxr import UsdShade

    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return ""
    for shader in mat.GetPrim().GetChildren():
        for name in PICTURE_INPUTS:
            attr = shader.GetAttribute(name)
            if attr and attr.Get():
                asset = attr.Get()
                return asset.resolvedPath or asset.path
    return ""


def _triangles(mesh, world: np.ndarray):
    """The mesh's triangles (fans of its faces) as [t, 3, 3] world points and [t, 3, 2] st, or None."""
    from pxr import UsdGeom

    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
    if not st or not st.HasValue():
        return None
    uv = np.asarray(st.ComputeFlattened(), float)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
    face_varying = st.GetInterpolation() == UsdGeom.Tokens.faceVarying
    tris_p, tris_uv, k = [], [], 0
    for c in counts:
        for j in range(1, c - 1):
            fv = [k, k + j, k + j + 1]
            tris_p.append(world[idx[fv]])
            tris_uv.append(uv[fv] if face_varying else uv[idx[fv]])
        k += c
    return np.array(tris_p), np.array(tris_uv)


def panes(
    stage, *, cell: float = 0.12, inside=None, indoors=None, flat: float = 0.02, probe: float = 0.5
) -> list[Pane]:
    """Every planar mesh with a picture on its material (a stained-glass pane), cut into `cell` m cells.

    Which side is out: `indoors` (a function of a plan point (x, y) -> bool, from what made the scene: its
    rooms, say) is asked of the two points `probe` m either side of the pane; the side indoors is in.
    Where it cannot tell (or is not given): away from `inside` (a point), default the middle of all the
    panes, which suits one simple building. Meshes not flat to `flat` m (a lantern's glass) are left out."""
    from PIL import Image
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    found = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        picture = _picture(stage, prim)
        if not picture or not Path(picture).is_file():
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), float)
        m = np.asarray(cache.GetLocalToWorldTransform(prim))
        world = np.c_[pts, np.ones(len(pts))] @ m
        world = world[:, :3]
        mid = world.mean(0)
        normal = np.linalg.svd(world - mid, full_matrices=False)[2][2]
        if np.abs((world - mid) @ normal).max() > flat or abs(normal[2]) > 0.3:
            continue  # not a flat, upright pane
        tris = _triangles(mesh, world)
        if tris is None:
            continue
        found.append((prim, picture, mid, normal, tris))
    if not found:
        return []
    centre = np.asarray(inside, float) if inside is not None else np.mean([f[2] for f in found], 0)
    out = []
    for prim, picture, mid, normal, (tp, tuv) in found:
        normal = np.array([normal[0], normal[1], 0.0]) / np.hypot(normal[0], normal[1])
        sides = None
        if indoors is not None:
            sides = (bool(indoors((mid + normal * probe)[:2])), bool(indoors((mid - normal * probe)[:2])))
        if sides is not None and sides[0] != sides[1]:
            if sides[0]:
                normal = -normal  # the +normal side is indoors: outward is the other way
        elif (mid - centre)[:2] @ normal[:2] < 0:
            normal = -normal  # outward: away from the inside
        across = np.cross([0.0, 0.0, 1.0], normal)
        up = np.array([0.0, 0.0, 1.0])
        p2 = np.stack([(tp - mid) @ across, (tp - mid) @ up], -1)  # [t, 3, 2]
        lo, hi = p2.reshape(-1, 2).min(0), p2.reshape(-1, 2).max(0)
        gu = np.arange(lo[0] + cell / 2, hi[0], cell)
        gv = np.arange(lo[1] + cell / 2, hi[1], cell)
        if not len(gu) or not len(gv):
            gu, gv = np.array([(lo[0] + hi[0]) / 2]), np.array([(lo[1] + hi[1]) / 2])
        G = np.stack(np.meshgrid(gu, gv, indexing="ij"), -1).reshape(-1, 2)
        # Which triangle each cell centre is in, and its st there (barycentric).
        a, b, c = p2[:, 0], p2[:, 1], p2[:, 2]
        v0, v1 = b - a, c - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        d = G[:, None, :] - a[None]
        w1 = (d[..., 0] * v1[None, :, 1] - v1[None, :, 0] * d[..., 1]) / den
        w2 = (v0[None, :, 0] * d[..., 1] - d[..., 0] * v0[None, :, 1]) / den
        w0 = 1 - w1 - w2
        inside_tri = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        has = inside_tri.any(1)
        t = inside_tri.argmax(1)
        rows = np.arange(len(G))
        st = (w0[rows, t, None] * tuv[t, 0] + w1[rows, t, None] * tuv[t, 1] + w2[rows, t, None] * tuv[t, 2])[has]
        G = G[has]
        if not len(G):
            continue
        img = np.asarray(Image.open(picture).convert("RGB"), float) / 255.0
        H, W = img.shape[:2]
        # The cell's colour: the picture's mean over the cell (half a cell each way, in st: across and up apart).
        span_s = np.ptp(tuv[..., 0]) * cell / max(hi[0] - lo[0], cell) / 2
        span_t = np.ptp(tuv[..., 1]) * cell / max(hi[1] - lo[1], cell) / 2
        cols = []
        for s, tt in st:
            x0, x1 = int((s - span_s) * W), int((s + span_s) * W) + 1
            y0, y1 = int((1 - tt - span_t) * H), int((1 - tt + span_t) * H) + 1
            patch = img[max(y0, 0) : min(y1, H), max(x0, 0) : min(x1, W)]
            cols.append(patch.reshape(-1, 3).mean(0) if patch.size else np.zeros(3))
        cols = np.array(cols)
        world_cells = mid + G[:, :1] * across + G[:, 1:] * up
        keep = cols.max(1) >= LEAD
        out.append(Pane(str(prim.GetPath()), picture, normal, world_cells[keep], cols[keep]))
    return out


def add(stage, *, root: str = "/WindowLights", cell: float = 0.12, beam: float = 7.6e6, focus: float = 1000.0,
        radius: float = 0.03, offset: float = 0.5, ref_intensity: float = 5000.0, inside=None, indoors=None,
        sun_travel=(0.0, 0.0, -1.0)) -> list[Pane]:  # fmt: skip
    """Lights for every stained-glass pane on `stage` (written to its edit target), under `root`, one prim a
    pane. `beam`: a cell light's intensity (nits) for white glass with a `ref_intensity` sun square on
    to it. They are aimed by `sun_travel` (the way the sun's light goes) until the extension aims them."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, Vt

    found = panes(stage, cell=cell, inside=inside, indoors=indoors)
    travel = np.asarray(sun_travel, float) / np.linalg.norm(sun_travel)
    UsdGeom.Scope.Define(stage, root)
    for k, pane in enumerate(found):
        name = Path(pane.path).name or f"Pane{k}"
        window = UsdGeom.Xform.Define(stage, f"{root}/{name}").GetPrim()
        for key, typ, val in (
            ("outward", Sdf.ValueTypeNames.Float3, Gf.Vec3f(*map(float, pane.outward))),
            ("offset", Sdf.ValueTypeNames.Float, float(offset)),
            ("refIntensity", Sdf.ValueTypeNames.Float, float(ref_intensity)),
        ):
            window.CreateAttribute(f"windowLights:{key}", typ).Set(val)
        window.CreateAttribute("windowLights:pane", Sdf.ValueTypeNames.String).Set(pane.path)
        for j, (on, col) in enumerate(zip(pane.cells, pane.colours, strict=True)):
            light = UsdLux.SphereLight.Define(stage, f"{root}/{name}/C{j:04d}")
            light.CreateRadiusAttr(float(radius))
            light.CreateColorAttr(Gf.Vec3f(*map(float, col / max(col.max(), 1e-3))))
            base = float(beam * col.max())
            light.CreateIntensityAttr(0.0)
            UsdLux.ShapingAPI.Apply(light.GetPrim()).CreateShapingFocusAttr(float(focus))
            light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)
            light.AddTransformOp()
            light.GetPrim().CreateAttribute("windowLights:onGlass", Sdf.ValueTypeNames.Float3).Set(
                Gf.Vec3f(*map(float, on))
            )
            light.GetPrim().CreateAttribute("windowLights:base", Sdf.ValueTypeNames.Float).Set(base)
    layer = stage.GetEditTarget().GetLayer()
    data = dict(layer.customLayerData or {})
    data["windowLights"] = Vt.StringArray(sorted(set(list(data.get("windowLights", [])) + [root])))
    layer.customLayerData = data
    # Aimed as the extension would, so the layer is right without it.
    aim([w for w in collect(stage) if w.path.startswith(root)], layer, travel, ref_intensity)
    return found


@dataclass
class Window:
    """A window's lights as the follower holds them: read once, set as the sun moves."""

    path: str
    outward: np.ndarray
    offset: float
    ref_intensity: float
    sun: str  # a DistantLight's path, or '' for the environment's sun
    lights: list  # Sdf.Path of each light
    on: np.ndarray  # [n, 3] cell centres on the glass
    base: np.ndarray  # [n] intensities with the reference sun square on


def collect(stage, search: bool = False) -> list[Window]:
    """The stage's window lights: under the roots its layers list (`windowLights` in their customLayerData,
    as `add` writes). A stage whose layers list none has none (it is not searched: a forest is big), unless
    `search`."""
    from pxr import Usd

    roots = []
    for layer in stage.GetLayerStack():
        roots += list((layer.customLayerData or {}).get("windowLights", []))
    prims = [stage.GetPrimAtPath(r) for r in roots]
    ranges = [Usd.PrimRange(p) for p in prims if p] if roots else ([stage.Traverse()] if search else [])
    found = []
    for rng in ranges:
        for prim in rng:
            if not prim.HasAttribute("windowLights:outward"):
                continue
            lights, on, base = [], [], []
            for child in prim.GetChildren():
                a = child.GetAttribute("windowLights:onGlass")
                if a:
                    lights.append(child.GetPath())
                    on.append(a.Get())
                    base.append(child.GetAttribute("windowLights:base").Get())
            sun = prim.GetAttribute("windowLights:sun")
            found.append(Window(str(prim.GetPath()), np.asarray(prim.GetAttribute("windowLights:outward").Get(), float),
                                float(prim.GetAttribute("windowLights:offset").Get()),
                                float(prim.GetAttribute("windowLights:refIntensity").Get()),
                                str(sun.Get()) if sun and sun.Get() else "",
                                lights, np.asarray(on, float).reshape(-1, 3), np.asarray(base, float)))  # fmt: skip
    return found


def aim(windows: list[Window], layer, travel, intensity: float) -> int:
    """Aim and set `windows`' lights, writing to `layer` (an Sdf.Layer), for a sun whose light goes `travel`
    at `intensity`. Plain trig: a window is lit while the sun is on its outside and up; its lights shine
    along the sun's rays from `offset` m in along them, as bright as the sun times how squarely it meets
    the glass. Returns the lights set."""
    from pxr import Gf, Sdf

    travel = np.asarray(travel, float)
    travel = travel / np.linalg.norm(travel)
    rot = _frame(travel)
    n = 0
    with Sdf.ChangeBlock():
        for w in windows:
            square = -float(travel @ w.outward)  # cos of the sun to the glass; <= 0: behind the wall
            lit = square > 0.02 and travel[2] < 0.0
            scale = (intensity / w.ref_intensity) * square if lit else 0.0
            at = w.on + travel * (w.offset / max(square, 0.2))
            for path, p, base in zip(w.lights, at, w.base, strict=True):
                spec = layer.GetPrimAtPath(path) or Sdf.CreatePrimInLayer(layer, path)
                _set(spec, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d,
                     Gf.Matrix4d(*rot[0], 0, *rot[1], 0, *rot[2], 0, *map(float, p), 1))  # fmt: skip
                _set(spec, "inputs:intensity", Sdf.ValueTypeNames.Float, float(base * scale))
                n += 1
    return n


def _frame(travel: np.ndarray) -> list:
    """Rows x, y, z of a light's rotation: its -Z (the way it shines) along `travel`, x level."""
    z = -travel
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return np.array([x, np.cross(z, x), z]).astype(float).tolist()


def _set(spec, name, typ, value):
    from pxr import Sdf

    attr = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, typ)
    attr.default = value


#: Seconds between updates while the sun moves.
THROTTLE = 0.1
#: Seconds between looks for which sun is the sun (a sky switched).
SUN_CHECK = 1.0
#: The environment extension's sun, under each sky: /Environment/sky/<sky>/...
RIG = "AxisNorth/AxisLatitude/AxisSHA/AxisDeclination/DistantLight"


def find_sun(stage, path: str = "", search: bool = True):
    """The sun: `path` if given; else the environment's (the DistantLight of the sky shown); else, with
    `search`, the stage's first DistantLight (a walk through the whole stage: once, not every check)."""
    from pxr import UsdGeom, UsdLux

    if path:
        prim = stage.GetPrimAtPath(path)
        return prim if prim and prim.IsA(UsdLux.DistantLight) else None
    sky = stage.GetPrimAtPath("/Environment/sky")
    if sky:
        for child in sky.GetChildren():
            if child.IsActive() and UsdGeom.Imageable(child).ComputeVisibility() != UsdGeom.Tokens.invisible:
                light = child.GetPrimAtPath(RIG)
                if light and light.IsActive():
                    return light
    if search:
        for prim in stage.Traverse():
            if prim.IsA(UsdLux.DistantLight) and prim.IsActive():
                return prim
    return None


def sun_state(prim):
    """(the way its light goes, unit; its intensity times 2^exposure)."""
    from pxr import Gf, Usd, UsdGeom, UsdLux

    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    travel = -m.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
    light = UsdLux.DistantLight(prim)
    power = (light.GetIntensityAttr().Get() or 0.0) * 2.0 ** (light.GetExposureAttr().Get() or 0.0)
    return (travel[0], travel[1], travel[2]), power


class Follower:
    """Keeps one stage's window lights on its sun: `tick` each frame (the Kit extension does)."""

    def __init__(self, stage):
        self.stage = stage
        self.windows = collect(stage)
        self.groups = {}  # sun path given ('' the environment's) -> its windows
        for w in self.windows:
            self.groups.setdefault(w.sun, []).append(w)
        self.suns, self.last, self.checked, self.written = {}, {}, -1e9, -1e9

    def tick(self, now: float) -> int:
        """Set the lights if the sun has changed (and THROTTLE has passed). Returns the lights set."""
        if not self.windows:
            return 0
        if now - self.checked > SUN_CHECK:  # a sky switched? (the first look searches; later ones are cheap)
            first = self.checked < 0
            for key in self.groups:
                sun = find_sun(self.stage, key, search=first)
                if sun is not None or first or not (self.suns.get(key) and self.suns[key].IsValid()):
                    self.suns[key] = sun
            self.checked = now
        changed = {}
        for key, sun in self.suns.items():
            if sun is None or not sun.IsValid():
                continue
            travel, power = sun_state(sun)
            state = (tuple(round(v, 5) for v in travel), round(power, 3), str(sun.GetPath()))
            if self.last.get(key) != state:
                changed[key] = (state, travel, power)
        if not changed or now - self.written < THROTTLE:
            return 0
        n = 0
        layer = self.stage.GetSessionLayer()
        for key, (state, travel, power) in changed.items():
            n += aim(self.groups[key], layer, travel, power)
            self.last[key] = state
        self.written = now
        return n
