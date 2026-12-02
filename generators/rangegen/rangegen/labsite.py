"""The optics lab with a bay of worksite of its own: the lab's room made `BAY` m wider on its
right, a partition wall (a doorway at its far end) between the charts and the bay, and in the
bay, on its floor, a bit of worksite built as envirogen builds sites (`Site`, small, beside the
scene): a road of real asphalt, lined, with a pothole broken into it and the sewer manhole scan
set in it standing proud; behind it a heap of gravelly fill (patches of gravel, sand and topsoil,
rocks, a shard of rusty steel plate and a bent bar in it, a spade and a cone on it). The
sensors' mount stands in the bay, facing it.

What a lidar makes of each: RTX's own materials (`omni:simready:nonvisual`): the fill, topsoil
and sand dirt (RTX has no sand), the gravel gravel, the rocks stone, the road asphalt and its
lines paint, the manhole its scan's own, the shard and bar oxidized steel, the spade steel and
wood, the cone plastic and rubber.

Annotated as the Convention junction is: each thing labelled with its class for segmentation
(UsdSemantics, taxonomy `class`), and measure points under `/World/Measurement_Points`, each a
mark to stake out with the pole along its Z (`M_01`...), the one looking at the pothole named
so and looking along its X axis to it. The bay is marked (`truth.site`) for a checker to tell.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from envirogen.usd import tags as labels
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from . import lab, lane, truth
from .lane import Target

#: The manhole scan (a 2.8 m square of ground round a sewer manhole, its shaft below).
MANHOLE = "/opt/omniverse/data/assets/Roadworks/SewerManhole_Scan/SewerManhole_Scan.usd"
#: How much wider the room is on its right for the bay (metres); the partition's doorway.
BAY, DOORWAY = 16.0, 3.0
ROOM = lab.Room(
    lab.LEFT,
    lab.RIGHT + BAY,
    lab.BEHIND,
    lab.AHEAD,
    lab.CEILING,
    tuple(-10.8 + 3.6 * k for k in range(11)),
    lab.LIGHTS_ALONG,
)
#: The site in the bay: its middle (x, y in the room) and size (metres); the sensors' mount (x, y),
#: facing +y, at the lab's height over the floor.
SITE_AT, SITE, MOUNT = (21.0, 3.2), (10.0, 7.0), (21.0, -2.6)
#: In the site's own frame (its middle 0, 0): the road along x at `ROAD_Y`, `ROAD_W` wide; the
#: pothole in it (x, y, radii, depth); the manhole in it (x, y) and how far it stands proud.
ROAD_Y, ROAD_W = -1.7, 3.4
POTHOLE, HOLE_RADII, HOLE_DEPTH = (0.9, -2.4), (0.5, 0.33), 0.12
MANHOLE_AT, PROUD = (-1.6, -1.6), 0.25
#: How far the site's flat ground stands over the room's floor (its edges sink below it): more
#: than the pothole is deep, so the floor never shows in it.
LIFT = 0.16
#: The heap (x, y), its height; the spade, the cone, the shard and the bar on it (x, y).
HEAP, HEAP_H = (1.0, 1.8), 0.95
SPADE, CONE, SHARD, BAR = (2.3, 1.1), (-0.6, 1.0), (0.4, 1.3), (1.7, 2.7)
#: What a lidar makes of each of the site's ground covers (by its material's name), and its class.
COVERS = {
    "Dirt": ("dirt", "dirt"),
    "Fill": ("dirt", "dirt"),
    "LooseFill": ("dirt", "dirt"),
    "Topsoil": ("dirt", "topsoil"),
    "Sand": ("dirt", "sand"),
    "Gravel": ("gravel", "gravel"),
    "Asphalt": ("asphalt", "road"),
}


def write(folder: str | Path, name: str = "LabSite") -> Path:
    """The lab (`lab.write`) in `ROOM` in `folder` as `<name>.usda`, the partition, the site built
    beside it (`site/`) and placed in the bay, its scrap and manhole, the mount moved to the bay,
    all annotated. Returns the file."""
    folder = Path(folder)
    made = lab.write(folder, name, ROOM)
    site, z_at = _site(folder)
    stage = Usd.Stage.Open(str(made))
    stage.GetRootLayer().documentation = (
        "An optics lab with a bay of worksite behind a partition: a road with a pothole and a "
        "manhole, a heap of gravelly fill with rocks, scrap steel, a spade and a cone on it "
        "(rangegen). The sensors' mount is in the bay. /World/Truth says what is where; "
        "/World/Measurement_Points the marks."
    )
    floor = lab.FLOOR
    _partition(stage, floor)
    UsdGeom.Xformable(stage.GetPrimAtPath(lab.FRAME)).AddTranslateOp().Set(Gf.Vec3d(MOUNT[0], MOUNT[1], 0.0))
    features = UsdGeom.Xform.Define(stage, "/World/Features")
    truth.site(features.GetPrim())
    ground = UsdGeom.Xform.Define(stage, "/World/Features/Site")
    ground.GetPrim().GetReferences().AddReference(str(site), "/World")
    ground.AddTranslateOp().Set(Gf.Vec3d(SITE_AT[0], SITE_AT[1], floor + LIFT))  # clear of the floor
    stage.OverridePrim("/World/Features/Site/Cameras").SetActive(False)  # its previews: not sensors
    _label_site(stage)

    def at(xy: tuple[float, float], up: float = 0.0) -> Gf.Vec3d:
        """A point of the site (its frame) in the room, on its ground, `up` above it."""
        return Gf.Vec3d(SITE_AT[0] + xy[0], SITE_AT[1] + xy[1], floor + LIFT + z_at(*xy) + up)

    hole = UsdGeom.Xform.Define(stage, "/World/Features/Manhole")
    hole.GetPrim().GetPayloads().AddPayload(MANHOLE)
    hole.AddTranslateOp().Set(at(MANHOLE_AT, PROUD))
    labels.semantics(hole.GetPrim(), "manhole")
    _scrap(stage, at)
    _marks(stage, at)
    # The view of the test: close over the site's near edge, looking down on it.
    lab.overview(stage, (SITE_AT[0], SITE_AT[1] - 4.6, floor + lab.CEILING - 0.3), (SITE_AT[0], SITE_AT[1] + 0.4, floor))  # fmt: skip
    stage.Save()
    return made


def _site(folder: Path):
    """The site built in `folder/site` (no Blender). Returns its scene file and its ground's
    height at a point (its frame, metres)."""
    from envirogen.field.noise import smoothstep
    from envirogen.site import Site

    site = Site(SITE, seed=1, cell=0.03)
    site.ground(cover="fill", relief=0.02, scale=3, roughness=0.02, patches={"loose_fill": 0.25})
    w = SITE[0] / 2 + 1
    site.road([(-w, ROAD_Y), (w, ROAD_Y)], width=ROAD_W, shoulder=None, lines="both", crown=0.02)
    hf = site.hf
    # The pothole: a ragged dish broken into the asphalt off the centre line, steep at its rim;
    # broken stone round its sides, dirt at its bottom.
    d = np.hypot((hf.X - POTHOLE[0]) / HOLE_RADII[0], (hf.Y - POTHOLE[1]) / HOLE_RADII[1])
    d = d + 0.2 * site.noise("pothole edge", 0.12)
    hf.z -= HOLE_DEPTH * smoothstep(1.0, 0.75, d) * (0.85 + 0.15 * smoothstep(0.7, 0.0, d))
    site.paint("gravel", smoothstep(1.03, 0.92, d))
    site.paint("dirt", smoothstep(0.7, 0.55, d))
    # The heap, gravelly: patches of gravel, sand and topsoil over it; rocks and stones.
    site.stockpile(HEAP, height=HEAP_H, angle=36, surface="loose_fill", lumps=0.04, stone_look="Rock",
                   stone_size=(0.05, 0.2), toe_stones=40, clods=14.0, crown=0.1, apron=0.08)  # fmt: skip
    heap = smoothstep(0.04, 0.2, hf.z) * (np.hypot(hf.X - HEAP[0], hf.Y - HEAP[1]) < 3.0)
    for cover, seed, share in (("gravel", "heap gravel", 0.35), ("sand", "heap sand", 0.3), ("topsoil", "heap topsoil", 0.3)):  # fmt: skip
        site.paint(cover, heap * smoothstep(share, share + 0.25, site.noise(seed, 0.7)))
    # The site's edges sunk 15 cm, so it comes up out of the floor.
    out = np.maximum(np.abs(hf.X) / (SITE[0] / 2), np.abs(hf.Y) / (SITE[1] / 2))
    hf.z -= (LIFT + 0.12) * smoothstep(0.9, 1.0, out + 0.03 * site.noise("edge", 0.6))
    site.stones(0.6, size=(0.03, 0.14), on=("loose_fill", "gravel", "sand", "topsoil"), look="Rock")
    site.stones(0.3, size=(0.015, 0.05), on=("fill",), look="DirtRock")
    site.cones([CONE], height=0.7, asset=None)
    site.lay("shovel", [SPADE], yaw=2.4)
    made = site.build(folder, name="site", blender=False, surround=0)
    _keep_on_site(made)
    _split_ground(made)
    z, xs, ys = np.asarray(hf.z), hf.X[0, :], hf.Y[:, 0]

    def z_at(x: float, y: float) -> float:
        return float(z[int(np.argmin(np.abs(ys - y))), int(np.argmin(np.abs(xs - x)))])

    return made, z_at


def _split_ground(made: Path) -> None:
    """The site's ground, one mesh with a subset a cover, as a mesh a cover (`/World/Ground_<cover>`,
    the one off): each is then its own thing to segmentation, as it is its own material to a lidar
    (written over the site's file)."""
    stage = Usd.Stage.Open(str(made))
    ground = stage.GetPrimAtPath("/World/Ground")
    mesh = UsdGeom.Mesh(ground)
    points = np.array(mesh.GetPointsAttr().Get())
    normals = np.array(mesh.GetNormalsAttr().Get())
    st = np.array(UsdGeom.PrimvarsAPI(ground).GetPrimvar("st").Get())
    faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)  # quads, as built
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        chosen = faces[np.array(subset.GetIndicesAttr().Get())]
        used, local = np.unique(chosen, return_inverse=True)
        part = UsdGeom.Mesh.Define(stage, f"/World/Ground_{subset.GetPrim().GetName()}")
        part.CreatePointsAttr(points[used].tolist())
        part.CreateNormalsAttr(normals[used].tolist())
        part.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        part.CreateFaceVertexCountsAttr([4] * len(chosen))
        part.CreateFaceVertexIndicesAttr(local.reshape(-1).tolist())
        part.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        primvar = UsdGeom.PrimvarsAPI(part).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)  # fmt: skip
        primvar.Set(st[used].tolist())
        bound, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
        if bound:
            UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(bound)
    ground.SetActive(False)
    stage.GetRootLayer().Save()


def _keep_on_site(made: Path) -> None:
    """Stones only on the site's own ground: a heap throws some of its toe stones past it, which
    would lie in the air off its edge (written over the site's file)."""
    stage = Usd.Stage.Open(str(made))
    half = np.array(SITE) / 2 * 0.95
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Rocks")):
        if not prim.IsA(UsdGeom.PointInstancer):
            continue
        inst = UsdGeom.PointInstancer(prim)
        at = np.array(inst.GetPositionsAttr().Get() or [])
        if not len(at):
            continue
        keep = (np.abs(at[:, :2]) <= half).all(axis=1)
        for attr in (inst.GetPositionsAttr(), inst.GetProtoIndicesAttr(), inst.GetOrientationsAttr(), inst.GetScalesAttr(), inst.GetIdsAttr()):  # fmt: skip
            values = attr.Get() if attr else None
            if values is not None and len(values) == len(keep):
                attr.Set(type(values)([v for v, k in zip(values, keep, strict=True) if k]))
    stage.GetRootLayer().Save()


def _label_site(stage: Usd.Stage) -> None:
    """The site's ground covers' lidar materials and classes, a cover a subset; its rocks, cone,
    spade and road lines labelled."""
    for look in stage.GetPrimAtPath("/World/Features/Site/Looks").GetChildren():
        for key, (base, _) in COVERS.items():
            if look.GetName().startswith(f"Ground{key}"):
                labels.nonvisual(look, base)
    for part in stage.GetPrimAtPath("/World/Features/Site").GetChildren():
        if not part.GetName().startswith("Ground_"):
            continue
        name = part.GetName().removeprefix("Ground_").replace("_", "").lower()
        for key, (_, cls) in sorted(COVERS.items(), key=lambda kv: -len(kv[0])):  # LooseFill before Fill
            if name.startswith(key.lower()):
                labels.semantics(part, cls)
                break
    for prim in stage.GetPrimAtPath("/World/Features/Site").GetChildren():
        n = prim.GetName()
        if n == "Rocks":
            labels.semantics(prim, "rocks")
        elif n.startswith("Cones"):
            labels.semantics(prim, "traffic_cone")
        elif "Line" in n:
            labels.semantics(prim, "road_marking")
        elif "shovel" in n.lower() or "lying" in n.lower():
            labels.semantics(prim, "spade")


def _scrap(stage: Usd.Stage, at) -> None:
    """Scrap steel on the heap, rusty: a shard of plate stuck in it at an angle, and a bar bent
    once lying half in it."""
    rust = (0.33, 0.17, 0.09)
    shard = Target("shard", (0, 0, 0), (1, 1), rust, base="oxidized_steel", rough=0.75)
    material = lane._material(stage, "/World/Features/Scrap/Looks/Rust", shard, None)
    piece = UsdGeom.Cube.Define(stage, "/World/Features/Scrap/Shard")
    piece.CreateSizeAttr(1.0)
    x = UsdGeom.Xformable(piece)
    x.AddTranslateOp().Set(at(SHARD, 0.08))
    x.AddRotateXYZOp().Set(Gf.Vec3f(38.0, 12.0, 25.0))
    x.AddScaleOp().Set(Gf.Vec3f(0.42, 0.006, 0.3))
    UsdShade.MaterialBindingAPI.Apply(piece.GetPrim()).Bind(material)
    for k, (a, b) in enumerate((((0.0, 0.0), (0.55, 0.1)), ((0.55, 0.1), (0.9, 0.45)))):
        bar = UsdGeom.Cylinder.Define(stage, f"/World/Features/Scrap/Bar{k}")
        bar.CreateRadiusAttr(0.012)
        bar.CreateHeightAttr(math.dist(a, b))
        bar.CreateAxisAttr("X")
        mid = ((a[0] + b[0]) / 2 + BAR[0], (a[1] + b[1]) / 2 + BAR[1])
        xb = UsdGeom.Xformable(bar)
        xb.AddTranslateOp().Set(at(mid, 0.01))
        xb.AddRotateZOp().Set(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])))
        UsdShade.MaterialBindingAPI.Apply(bar.GetPrim()).Bind(material)
    labels.semantics(stage.GetPrimAtPath("/World/Features/Scrap"), "scrap_metal")


def _partition(stage: Usd.Stage, floor: float) -> None:
    """The wall between the lab and the bay, along the lab's own right wall, its doorway at the
    far end; painted as the walls are."""
    length = lab.AHEAD - lab.BEHIND - DOORWAY
    colour = lab.WALL_COLOURS.get("Right", lab.WALL)
    wall = Target("Partition", (0, 0, 0), (1, 1), colour, base="concrete", coating="paint")
    lab._box(stage, "/World/Room/Partition", (lab.RIGHT + 0.1, lab.BEHIND + length / 2, floor + lab.CEILING / 2), (0.2, length, lab.CEILING), wall)  # fmt: skip
    labels.semantics(stage.GetPrimAtPath("/World/Room/Partition"), "wall")


def _marks(stage: Usd.Stage, at) -> None:
    """The measure points: the heap's top and toes, the cone, the spade, the shard, the pothole's
    bottom and its near rim, the manhole's middle, the road's corners, and one looking along its X
    axis to the pothole from the road's near edge."""
    UsdGeom.Scope.Define(stage, "/World/Measurement_Points")
    reach = HEAP_H / math.tan(math.radians(36)) + 0.2
    w = SITE[0] / 2 - 0.4
    near, far = ROAD_Y - ROAD_W / 2 + 0.15, ROAD_Y + ROAD_W / 2 - 0.15
    look = (POTHOLE[0] - 2.6, near)
    toes = (("E", 1, 0), ("N", 0, 1), ("W", -1, 0), ("S", 0, -1))
    corners = ((-1, near), (1, near), (1, far), (-1, far))
    marks = [
        ("heap_top", HEAP, 0.0),
        *((f"heap_toe_{s}", (HEAP[0] + dx * reach, HEAP[1] + dy * reach), 0.0) for s, dx, dy in toes),
        ("cone", CONE, 0.0),
        ("spade", SPADE, 0.0),
        ("shard", SHARD, 0.0),
        ("pothole_bottom", POTHOLE, 0.0),
        ("pothole_rim", (POTHOLE[0], POTHOLE[1] - HOLE_RADII[1] - 0.05), 0.0),
        ("manhole", MANHOLE_AT, 0.0),
        *((f"road_corner_{k + 1}", (sx * w, y), 0.0) for k, (sx, y) in enumerate(corners)),
        (
            "Look_along_x_axis_to_pothole",
            look,
            math.degrees(math.atan2(POTHOLE[1] - look[1], POTHOLE[0] - look[0])),
        ),
    ]
    for k, (said, xy, yaw) in enumerate(marks, start=1):
        mark = UsdGeom.Xform.Define(stage, f"/World/Measurement_Points/M_{k:02d}_{said}")
        mark.AddTranslateOp().Set(at(xy, PROUD if said == "manhole" else 0.0))
        mark.AddRotateZOp().Set(float(yaw))  # the pole along its Z; X along `yaw`
        mark.GetPrim().CreateAttribute("doc", Sdf.ValueTypeNames.String, custom=True).Set(
            said.replace("_", " ")
        )
