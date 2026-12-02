"""Write a planned `Site` as USD: see `Site.build`.

<Name>/<Name>.usda     open this (named as its folder): dressing over geometry over sky
      dressing.usdc    materials, instancers (grass, gravel, rocks, posts), props, trees, water, cameras
      geometry.usdc    the ground and the modelled parts (Blender's, or plainer ones without it)
      pieces.usdc      prototypes the instancers use (boulders, cobbles, posts)
      sky.usda         an afternoon ClearSky
      plan.png, plan.json, run.json, build.log, assets/, textures/
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import config, geom2d, usd
from .assets import grass as egrass
from .assets import simready, stones
from .assets.parts import Parts
from .field import ops
from .field.noise import smoothstep
from .looks import Looks
from .looks.ground import blend_losses, cover_material, ground_groups, ground_materials
from .meshdata import MeshData
from .run import RunDir
from .scatter import by_density, settle

BLENDER_SCRIPT = Path(__file__).resolve().parent / "blender_site.py"
#: Render settings kept in the scene's main file (Isaac Sim applies them on open).
RENDER = {"rtx:post:histogram:enabled": False, "rtx:post:tonemap:filmIso": 100.0}


def _xyz(site, path, lift: float = 0.0, step: float = 0.25) -> np.ndarray:
    """A plan path ([n, 2], or [n, 3] with z above the ground) resampled and set on the final ground."""
    path = np.asarray(path, float)
    extra = path[:, 2] if path.shape[1] == 3 else np.zeros(len(path))
    p = geom2d.resample(np.c_[path[:, :2], extra], step)
    return np.c_[p[:, :2], site.hf.sample(p[:, :2]) + p[:, 2] + lift]


def _start_blender(site, run: RunDir, budget: int):
    """Blender started on the ground and the modelled parts; returns a function that waits for it
    and gives (geometry.usdc, pieces.usdc), its `cancel` stopping it (when the build fails meanwhile)."""
    from .tools.blender import BlenderJob

    job = BlenderJob(run / "blender")
    hf = site.hf
    job.meta["ground"] = {"lo": hf.lo.tolist(), "cell": hf.cell, "budget": budget}
    job.arrays["ground_z"] = hf.z.astype(np.float32)
    job.meta["relief"] = []  # in the heights already (Site.surface_relief): what lies on it sits on it
    job.meta["sweeps"] = []
    for k, sw in enumerate(site.sweeps):
        job.arrays[f"sweep{k}"] = _xyz(site, sw.path, sw.lift).astype(np.float32)
        job.meta["sweeps"].append({"name": sw.name, "key": f"sweep{k}", "profile": sw.profile})
        job.materials[sw.name] = f"/World/Looks/{sw.material}"
    job.meta["dashes"] = []
    for k, d in enumerate(site.dashes):
        job.arrays[f"dash{k}"] = _xyz(site, d.path, d.lift).astype(np.float32)
        job.meta["dashes"].append({"name": d.name, "key": f"dash{k}", "size": d.size, "gap": d.gap})
        job.materials[d.name] = f"/World/Looks/{d.material}"
    job.meta["pieces"] = list(site.pieces.values())
    job.materials.update({r"Boulder\d+": "/World/Looks/Rock", r"Cobble\d+": "/World/Looks/Rock",
                          r"Post\d+": "/World/Looks/Timber", r".*Moss": "/World/Looks/Moss"})  # fmt: skip
    job.double_sided = {r"Wire\d+"}
    job.meta["pieces_out"] = str((run / "pieces.usdc").resolve())
    job.start(BLENDER_SCRIPT, run / "geometry.usdc", echo="blender_site:")

    def done() -> tuple[Path, Path]:
        out = job.wait()
        # Pieces are not bound in pieces.usdc: a binding there to /World/Looks would point outside the
        # reference that brings each piece in, and USD drops it. They are bound where used (_bind_pieces).
        site.truth["blender"] = job.measured
        return out, run / "pieces.usdc"

    done.cancel = job.cancel
    return done


def _geometry_plain(site, run: RunDir, budget: int) -> tuple[Path, Path]:
    """Without Blender: the ground as it is planned (no displacement), sweeps and dashes as plain
    meshes, pieces from envirogen.assets.stones and Parts."""
    hf = site.hf
    step = max(1, int(math.ceil(math.sqrt(hf.nx * hf.ny / budget)))) if budget else 1
    stage, _ = usd.new_stage(run / "geometry.usdc", "/World")
    usd.write_mesh(stage, "/World/Ground", hf.to_mesh(uv_scale=1.0, step=step))
    for sw in site.sweeps:
        p = Parts(texel=1.0)
        p.sweep(_xyz(site, sw.path, sw.lift), sw.profile, closed=True, group=sw.material)
        usd.write_mesh(stage, f"/World/{sw.name}", p.mesh(), material=f"/World/Looks/{sw.material}")
    for d in site.dashes:
        path = _xyz(site, d.path, d.lift)
        s = geom2d.arclength(path)
        p = Parts(texel=1.0)
        at = 0.0
        while at + d.size[0] < s[-1]:
            a, b = geom2d.point_at(path, at), geom2d.point_at(path, at + d.size[0])
            p.box_between(a + [0, 0, d.size[2] / 2], b + [0, 0, d.size[2] / 2], d.size[1], d.size[2], group=d.material)
            at += d.size[0] + d.gap
        if p:
            usd.write_mesh(stage, f"/World/{d.name}", p.mesh(), material=f"/World/Looks/{d.material}")
    stage.Save()
    ps, _ = usd.new_stage(run / "pieces.usdc", "/Pieces", kind=None)
    for piece in site.pieces.values():
        rng = np.random.default_rng(piece["seed"])
        if piece["kind"] == "post":
            pp = Parts()
            pp.box((0, 0, piece["size"] / 2 - 0.3), (0.1, 0.1, piece["size"] + 0.6), group="Timber")
            mesh = pp.mesh()
        else:
            mesh = stones.rounded_stone(rng, 0.5, squash=0.65, jag=0.35)
        usd.write_mesh(ps, f"/Pieces/{piece['name']}", mesh)  # bound where used: _bind_pieces
    ps.Save()
    return run / "geometry.usdc", run / "pieces.usdc"


def _bind_ground(site, file: Path, mats: list, of_cell: np.ndarray, groups: list) -> None:
    """Group the ground's faces as the cells under them are grouped (`ground_groups`: their surface,
    the four their tile blends) and bind each group's material."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    layer = Sdf.Layer.FindOrOpen(str(file))
    layer.Reload()
    stage = Usd.Stage.Open(layer)
    prim = stage.GetPrimAtPath("/World/Ground")
    if not prim.IsA(UsdGeom.Mesh):  # Blender may write the object's Xform with its mesh inside
        prim = next(p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
    mesh = usd.read_mesh(prim)
    xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    centres = np.c_[mesh.face_centres(), np.ones(mesh.n_faces)] @ xf
    of_face = ops.faces_from_grid(site.hf, of_cell, centres[:, :2])
    UsdShade.MaterialBindingAPI.Apply(prim)
    for k, (name, _) in enumerate(groups):
        faces = np.flatnonzero(of_face == k)
        if not len(faces):
            continue
        sub = UsdGeom.Subset.CreateGeomSubset(UsdGeom.Mesh(prim), f"{name}{k}", UsdGeom.Tokens.face,
                                              Vt.IntArray.FromNumpy(faces.astype(np.int32)), UsdShade.Tokens.materialBind)  # fmt: skip
        usd.bind(sub, str(mats[k].GetPath()))
    layer.Save()


#: Which material each piece's meshes get, by name (regexes, first match wins).
PIECE_LOOKS = ((r".*Moss", "Moss"), (r"(Boulder|Cobble)\d+", "Rock"), (r"Post\d+", "Timber"))


def _bind_pieces(stage, prototype_paths, look: str | None = None) -> None:
    """Bind pieces' meshes in the scene's own layer, by name (PIECE_LOOKS); `look` overrides the
    stone's own (DirtRock for soil-coated stones), moss keeps its own."""
    import re

    from pxr import Usd, UsdGeom

    for path in prototype_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if prim.IsA(UsdGeom.Mesh):
                name = re.sub(r"[._]\d{3}$", "", prim.GetName())  # Blender's clash suffix: Boulder0_002
                mat = next((m for pat, m in PIECE_LOOKS if re.fullmatch(pat, name)), None)
                if mat and look and mat != "Moss":
                    mat = look
                if mat:
                    usd.bind(prim, f"/World/Looks/{mat}")


def _scatter(site, stage, looks: Looks, run: RunDir, pieces: Path) -> dict:
    hf = site.hf
    counts = {}
    for k, sc in enumerate(site.scatters):
        rng = site.rng("scatter", k)
        if sc.kind == "grass":
            on = sum((site.layers.get(n, hf.like()) for n in sc.data["on"]), hf.like())
            dens = sc.data["density"]
            clump = sc.data.get("clump")
            if clump is not None:  # gathered into tussocks
                on = on * clump
            P = by_density(
                rng, hf.lo, hf.hi, lambda P, on=on, dens=dens: dens * np.clip(hf.at(on, P), 0, 1) ** 2, peak=dens
            )
            P = P[site.occ.free_many(P, 0.03, gap=0.0)]
            if not len(P):
                continue
            pos, nrm = settle(hf, P, sink=0.01)
            kinds = egrass.by_name(*(sc.data["kinds"] or ("Lawn", "LawnTall", "Rough", "Weed", "Meadow", "Clover")))
            proto = rng.choice(kinds, len(P))
            egrass.write_grass(stage, f"/World/Grass/Tufts{k}", looks, run.path, pos, nrm, rng.uniform(0, 2 * np.pi, len(P)),
                               rng.uniform(*sc.data["scale"], len(P)), proto, seed=site.seeds.int("blades"),
                               tint=sc.data.get("tint"))  # fmt: skip
            counts["grass"] = counts.get("grass", 0) + len(P)
        elif sc.kind == "gravel":
            dens = sc.data["density"]
            if sc.data.get("weight") is not None:  # density by a weight over the grid
                w = sc.data["weight"]
                P = by_density(
                    rng, hf.lo, hf.hi, lambda P, w=w, dens=dens: dens * np.clip(hf.at(w, P), 0, 1), peak=dens
                )
            else:
                on = sum((site.layers.get(n, hf.like()) for n in sc.data["on"]), hf.like())
                below = sc.data.get("below", 0.6)
                P = by_density(
                    rng, hf.lo, hf.hi, lambda P, on=on, dens=dens, below=below: dens * (hf.at(on, P) > below), peak=dens
                )
            if not len(P):
                continue
            pos, nrm = settle(hf, P, sink=0.004)
            extra = {"size": sc.data.get("size", 0.02)}
            if sc.data.get("colours"):
                extra["colours"] = sc.data["colours"]
            stones.write_gravel(stage, f"/World/Gravel/Stones{k}", looks, pos, nrm, rng.uniform(0, 6.3, len(P)),
                                np.exp(rng.normal(0, 0.45, len(P))), seed=site.seeds.int("stone shapes", k), **extra)  # fmt: skip
            counts["gravel"] = counts.get("gravel", 0) + len(P)
        elif sc.kind in ("rocks", "posts"):
            stem = sc.data["piece"]
            names = sorted(n for n in site.pieces if n.startswith(stem))
            path = f"/World/{'Fence' if sc.kind == 'posts' else 'Rocks'}/{stem}s{k}"
            protos = [
                usd.copied_prototype(stage, path, n, pieces, f"/Pieces/{n}")  # copied: see usd.copied_prototype
                for n in names
            ]
            _bind_pieces(stage, protos, sc.data.get("look"))
            n = len(sc.xy)
            if sc.kind == "posts":
                pos = np.c_[sc.xy, hf.sample(sc.xy)]
                tan = geom2d.tangents(sc.xy) if n > 1 else np.array([[1.0, 0.0]])
                q = usd.quat.yaw(np.arctan2(tan[:, 1], tan[:, 0]))
                scale = np.ones(n)
            else:
                size = np.asarray(sc.data["size"], float)
                # A piece is about 0.6 of its size tall (squashed): `sink` is the share of that below ground.
                pos, nrm = settle(hf, sc.xy, sink=size * 0.6 * (sc.data.get("sink", 0.2) - 0.5))
                up = nrm + rng.normal(0, 0.25, (n, 3))
                q = usd.quat.tilt_yaw(up, rng.uniform(0, 2 * np.pi, n))
                scale = size
            usd.write_instancer(
                stage, path, protos, pos, orientations=q, scales=scale, proto_indices=rng.integers(0, len(protos), n)
            )
            counts[sc.kind] = counts.get(sc.kind, 0) + n
        elif sc.kind == "props":
            for j, (xy, asset, yaw, g) in enumerate(
                zip(sc.xy, sc.data["assets"], sc.data["yaw"], sc.data["grime"], strict=True)
            ):
                rel = simready.prototype(run.path, asset, g)
                usd.reference(stage, f"/World/Props/{asset}_{k}_{j}", run.path / rel, xyz=hf.lift(xy), yaw=yaw, up=hf.normal(xy),
                              in_metres=False)  # fmt: skip
            counts["props"] = counts.get("props", 0) + len(sc.xy)
        elif sc.kind == "logs":  # fallen logs: three bark-covered prototypes, scaled to each log, half sunk
            where = f"/World/Forest/Logs{k}"
            bark = looks.preview("Bark", texset="bark_brown_02", colour=(0.85, 0.82, 0.78), tile=1.0, tag="wood")
            protos = []
            for j, taper in enumerate((0.85, 0.7, 0.95)):
                p = Parts(texel=0.5)
                p.cylinder((-0.5, 0, 0), (0.5, 0, 0), (1.0, taper), sides=12, group="Bark")
                protos.append(usd.mesh_prototype(stage, where, f"Log{j}", p.mesh(), materials={"Bark": bark}))
            r, length = sc.data["radius"], sc.data["length"]
            pos, _ = settle(hf, sc.xy, sink=0.4 * r)
            nrm = hf.normal(sc.xy, over=1.0)
            pos[:, 2] += r * 0.5
            usd.write_instancer(stage, where, protos, pos, orientations=usd.quat.on_slope(nrm, sc.data["yaw"], 1.0),
                                scales=np.c_[length, r, r], proto_indices=np.arange(len(r)) % 3)  # fmt: skip
            counts["logs"] = counts.get("logs", 0) + len(r)
        elif sc.kind == "trench":
            counts["trench"] = counts.get("trench", 0) + _trench(site, stage, looks, sc, k)
        elif sc.kind in ("targets", "pegs", "trig"):
            counts[sc.kind] = counts.get(sc.kind, 0) + _survey(site, stage, looks, sc, k)
        elif sc.kind == "cones":
            from .assets import roadworks

            mats = {
                g: looks.preview(g, colour=c, rough=r, tag=t, coating=co)
                for g, (c, r, t, co) in roadworks.LOOKS.items()
            }
            path = f"/World/Cones/Cones{k}"
            proto = usd.mesh_prototype(
                stage, path, "TrafficCone", roadworks.traffic_cone(sc.data["height"]), materials=mats
            )
            pos, nrm = settle(hf, sc.xy, sink=0.005)
            usd.write_instancer(stage, path, [proto], pos, orientations=usd.quat.on_slope(nrm, sc.data["yaw"], 1.0))
            counts["cones"] = counts.get("cones", 0) + len(sc.xy)
        elif sc.kind == "curb":  # cast concrete, its sections each in one pour's tone
            from .assets import roadworks

            d = sc.data
            mesh, _ = roadworks.curb_and_gutter(d["lip"], gutter=d["gutter"], height=d["height"], top=d["top"],
                                                fall=d["fall"], joints=d["joints"], seed=d["seed"])  # fmt: skip
            mats = {g: _concrete(looks, g, c) for g, c in roadworks.CONCRETE.items()}
            c, r, t, co = roadworks.LOOKS["Joint"]
            mats["Joint"] = looks.preview("Joint", colour=c, rough=r, tag=t, coating=co)
            usd.write_mesh(stage, f"/World/Curbs/Curb{k}", mesh, materials=mats)
            counts["curbs"] = counts.get("curbs", 0) + 1
        elif sc.kind == "lying":  # tools and gear on the ground, flat on its slope
            from .assets import roadworks

            mats = {g: looks.preview(g, colour=c, rough=r, tag=t, coating=co)
                    for g, (c, r, t, co) in roadworks.LOOKS.items()}  # fmt: skip
            kind = sc.data["kind"]
            path = f"/World/Lying/{kind.title().replace('_', '')}{k}"
            proto = usd.mesh_prototype(stage, path, kind.title().replace("_", ""), roadworks.LYING[kind](),
                                       materials=mats, double_sided=True)  # fmt: skip
            pos, _ = settle(hf, sc.xy, sink=0.004)
            nrm = hf.normal(sc.xy, over=0.6)
            usd.write_instancer(stage, path, [proto], pos, orientations=usd.quat.on_slope(nrm, sc.data["yaw"], 1.0))
            counts["lying"] = counts.get("lying", 0) + len(sc.xy)
        elif sc.kind in ("solar", "flag"):  # backdrop: solar tables, a golf flagstick
            from .assets import backdrop

            mats = {g: looks.preview(g, colour=c, rough=r, tag=t, coating=co)
                    for g, (c, r, t, co) in backdrop.LOOKS.items()}  # fmt: skip
            if sc.kind == "solar":
                d = sc.data
                mesh = backdrop.solar_table(columns=d["columns"], rows=d["rows"], tilt=d["tilt"])
                path, name, yaw = f"/World/Solar/Tables{k}", "SolarTable", d["yaw"]
            else:
                mesh, path, name, yaw = backdrop.golf_flag(), f"/World/Golf/Flag{k}", "Flagstick", 0.0
            proto = usd.mesh_prototype(stage, path, name, mesh, materials=mats)
            pos = np.c_[sc.xy, surround_z(site, sc.xy)]
            usd.write_instancer(stage, path, [proto], pos, orientations=usd.quat.yaw(np.full(len(sc.xy), yaw)))
            counts[sc.kind] = counts.get(sc.kind, 0) + len(sc.xy)
        elif sc.kind == "placed":
            from pxr import UsdGeom

            from .usd.refs import bounds, units_of

            d = sc.data
            blo, _ = bounds(d["file"])
            s_m = d["scale"] * units_of(d["file"]) / UsdGeom.GetStageMetersPerUnit(stage)
            for j, (xy, yaw) in enumerate(zip(sc.xy, d["yaw"], strict=True)):
                up = hf.normal(xy) if d["on_slope"] else None
                prim = usd.reference(stage, f"/World/Placed/{Path(d['file']).stem}_{k}_{j}", d["file"],
                                     xyz=hf.lift(xy, -blo[2] * s_m), yaw=float(yaw), scale=d["scale"], up=up)  # fmt: skip
                for name, choice in d["variant"].items():
                    prim.GetVariantSet(name).SetVariantSelection(choice)
            counts["placed"] = counts.get("placed", 0) + len(sc.xy)
        elif sc.kind == "models":
            d = sc.data
            xy = sc.xy[0]
            up = None if d["level"] else hf.normal(xy)
            path = f"/World/Models/{Path(d['file']).stem}_{k}"
            if d["length"]:
                usd.reference_fitted(stage, path, d["file"], d["length"], xyz=hf.lift(xy), yaw=d["yaw"], up=up)
            else:
                # Stand it on its lowest point (a crawler's tracks, a truck's tyres), on the highest
                # ground under its footprint: not its origin, which may be anywhere, sunk in the dirt.
                from pxr import UsdGeom

                from .usd.refs import bounds, units_of

                blo, bhi = bounds(d["file"])
                s_m = d["scale"] * units_of(d["file"]) / UsdGeom.GetStageMetersPerUnit(stage)
                cy, sy = np.cos(d["yaw"]), np.sin(d["yaw"])
                foot = np.array([[x, y] for x in (blo[0], bhi[0], (blo[0] + bhi[0]) / 2)
                                 for y in (blo[1], bhi[1], (blo[1] + bhi[1]) / 2)]) * s_m  # fmt: skip
                foot = xy + foot @ np.array([[cy, sy], [-sy, cy]])
                z = float(hf.sample(foot).max()) - blo[2] * s_m - d.get("sink", 0.0)
                usd.reference(stage, path, d["file"], xyz=(*xy, z), yaw=d["yaw"], scale=d["scale"], up=up)
            counts["models"] = counts.get("models", 0) + 1
        elif sc.kind == "trees":
            from .assets import vegetation as veg

            for j, (xy, name, s, yaw) in enumerate(
                zip(sc.xy, sc.data["names"], sc.data["scale"], sc.data["yaw"], strict=True)
            ):
                usd.reference(
                    stage,
                    f"/World/Trees/{name}_{k}_{j}",
                    veg.find(name),
                    xyz=(*xy, float(surround_z(site, xy)[0]) - (0.05 if hf.contains(xy) else 0.25)),
                    yaw=yaw,
                    scale=s,
                )
            counts["trees"] = counts.get("trees", 0) + len(sc.xy)
    return counts


def _concrete(looks: Looks, name: str, tone) -> object:
    """Rough grey-white cast concrete: vMaterials' Concrete_Rough (pitted, weathered, dirty) at
    brightness `tone` (r, g, b: its mean is used), else a plain preview colour."""
    mdl = config.path("vmaterials") / "Concrete/Concrete_Rough.mdl"
    fallback = dict(colour=tuple(0.68 * np.asarray(tone)), rough=0.9)
    if not mdl.exists():
        return looks.preview(name, tag="concrete", **fallback)
    inputs = {"diffuse_brightness": float(np.mean(tone)) * 0.72, "roughness": 0.95, "reflectivity": 0.3,
              "dirt": 0.9, "dirt_color": (0.3, 0.25, 0.19), "bump_strength": 3.0, "texture_scale": (0.5, 0.5)}  # fmt: skip
    return looks.mdl(name, str(mdl), sub_id="Concrete_Rough", inputs=inputs, fallback=fallback, tag="concrete")


def surround_z(site, xy: np.ndarray) -> np.ndarray:
    """Heights of the ground beyond the site at points `xy` [n, 2]: the site's edge heights carried
    out, settling to their mean over 60 m, then gently rolling (long swells growing with distance), not
    a flat plain to the horizon. On the site, the site's own heights."""
    hf = site.hf
    xy = np.asarray(xy, float).reshape(-1, 2)
    x0, y0, x1, y1 = hf.extent
    near = np.c_[np.clip(xy[:, 0], x0, x1), np.clip(xy[:, 1], y0, y1)]
    r = np.hypot(*(xy - near).T)
    edge_mean = getattr(site, "_edge_mean", None)
    if edge_mean is None:
        t = np.linspace(0, 1, 200)
        ring = np.r_[np.c_[x0 + t * (x1 - x0), np.full_like(t, y0)], np.c_[x0 + t * (x1 - x0), np.full_like(t, y1)],
                     np.c_[np.full_like(t, x0), y0 + t * (y1 - y0)], np.c_[np.full_like(t, x1), y0 + t * (y1 - y0)]]  # fmt: skip
        edge_mean = site._edge_mean = float(hf.sample(ring).mean())
    rng = site.rng("surround")
    roll = np.zeros(len(xy))
    for wl, amp in ((140.0, 0.5), (260.0, 1.2), (560.0, 2.6), (1300.0, 5.0)):
        a, b = rng.uniform(0, 2 * np.pi, 2)
        roll += amp * np.sin((xy[:, 0] * np.cos(a) + xy[:, 1] * np.sin(a)) / wl * 2 * np.pi + b)
    w = np.minimum(r / 60.0, 1.0)
    return hf.sample(near) * (1 - w) + edge_mean * w - np.minimum(r, 50) * 0.002 + roll * smoothstep(0.0, 120.0, r)


def _surround(site, stage, mat, reach: float) -> None:
    """Plain ground from the site's edge out to `reach` m (`surround_z`): rings of quads, close
    together out to where skyline trees stand, the inner ring on the site's edge; the edge surface's
    material (its blend clamps to the site's edge weights, so it carries on seamlessly)."""
    hf = site.hf
    x0, y0, x1, y1 = hf.extent
    n = 128  # points along each side of each ring
    t = np.linspace(0, 1, n, endpoint=False)
    per = np.r_[t * (x1 - x0), (x1 - x0) + t * (y1 - y0), (x1 - x0) + (y1 - y0) + t * (x1 - x0),
                2 * (x1 - x0) + (y1 - y0) + t * (y1 - y0)]  # fmt: skip
    edge = np.stack([geom2d.point_at(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]), d) for d in per])
    centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    radii = [0.0, 3.0, 8.0, 15.0, 25.0, 40.0, *np.arange(60.0, 480.0, 30.0), 600.0, 900.0, 1500.0, 3000.0]
    radii = [r for r in radii if r < reach] + [reach]
    rings = []
    for r in radii:
        out = edge + (edge - centre) / np.linalg.norm(edge - centre, axis=1, keepdims=True) * r
        rings.append(np.c_[out, surround_z(site, out) if r > 0 else hf.sample(edge)])
    m = len(edge)
    pts = np.concatenate(rings)
    quads = [[a * m + k, a * m + (k + 1) % m, (a + 1) * m + (k + 1) % m, (a + 1) * m + k]
             for a in range(len(rings) - 1) for k in range(m)]  # fmt: skip
    usd.write_mesh(stage, "/World/Surround", MeshData(pts, [4] * len(quads), np.ravel(quads), pts[:, :2]), material=mat)


#: Omniverse's schema for a stage origin's place on Earth, and its attributes.
WGS84 = "OmniWGS84ReferencePositionAPI"
WGS84_POSITION = "omni:geospatial:wgs84:reference:referencePosition"
WGS84_PLANE = "omni:geospatial:wgs84:reference:tangentPlane"
WGS84_ORIENTATION = "omni:geospatial:wgs84:reference:orientation"
#: The geoid's height above the ellipsoid there (metres): no standard has it.
WGS84_GEOID = "wgs84:geoidHeight"


def _site_prim(stage, where: dict) -> None:
    """/World/Site: where the stage origin is on Earth (`site.location`), as Omniverse's
    OmniWGS84ReferencePositionAPI says it: latitude, longitude, ellipsoidal height; its frame the
    tangent plane there (+X east, +Y north, +Z up), as the site is built."""
    from pxr import Sdf, UsdGeom

    prim = UsdGeom.Xform.Define(stage, "/World/Site").GetPrim()
    prim.AddAppliedSchema(WGS84)
    geoid = where.get("geoid")
    height = float(where.get("altitude", 0.0)) + float(geoid or 0.0)
    prim.CreateAttribute(
        WGS84_POSITION, Sdf.ValueTypeNames.Double3, custom=False, variability=Sdf.VariabilityUniform
    ).Set((float(where["latitude"]), float(where["longitude"]), height))
    prim.CreateAttribute(WGS84_PLANE, Sdf.ValueTypeNames.Token, custom=False, variability=Sdf.VariabilityUniform).Set(
        "ENU"
    )
    prim.CreateAttribute(
        WGS84_ORIENTATION, Sdf.ValueTypeNames.Double3, custom=False, variability=Sdf.VariabilityUniform
    ).Set((0.0, 0.0, 0.0))
    if geoid is not None:
        prim.CreateAttribute(WGS84_GEOID, Sdf.ValueTypeNames.Double, custom=True, variability=Sdf.VariabilityUniform).Set(
            float(geoid))  # fmt: skip


def _trench(site, stage, looks: Looks, sc, k: int) -> int:
    """A trench's plates (lying over it, on the ground either side), barriers (standing on the ground)
    and pipe (on its floor, as dug); the truth's floor heights along it. Returns how many pieces."""
    from .assets import roadworks

    hf = site.hf
    mats = {
        g: looks.preview(g, colour=c, rough=r, tag=t, **({"coating": co} if co not in (None, "none") else {}))
        for g, (c, r, t, co) in roadworks.LOOKS.items()
    }
    path = sc.xy
    t = sc.data["index"]
    rec = site.truth["trenches"][t]
    rec["floor"] = [round(float(z), 3) for z in hf.sample(path)]
    n = 0
    if sc.data["plates"]:
        where = f"/World/Trench{t}/Plates"
        proto = usd.mesh_prototype(stage, where, "RoadPlate", roadworks.road_plate(), materials=mats)
        P = np.array([p for p, _ in sc.data["plates"]])
        across = np.array([a + np.pi / 2 for _, a in sc.data["plates"]])
        z = np.array([max(float(hf.sample((p + 0.9 * np.array([np.cos(a), np.sin(a)]))[None])[0]),
                          float(hf.sample((p - 0.9 * np.array([np.cos(a), np.sin(a)]))[None])[0]))
                      for p, a in zip(P, across, strict=True)])  # fmt: skip
        usd.write_instancer(stage, where, [proto], np.c_[P, z], orientations=usd.quat.yaw(across))
        n += len(P)
    if sc.data["barriers"]:
        where = f"/World/Trench{t}/Barriers"
        protos = [usd.mesh_prototype(stage, where, f"Barrier{c}", roadworks.jersey_barrier(red=c == "Red"), materials=mats)
                  for c in ("Red", "White")]  # fmt: skip
        P = np.array([p for p, _ in sc.data["barriers"]])
        pos, _ = settle(hf, P, sink=0.01)
        # On the ground under its own foot (not a clod's slope, nor reaching into the trench beside it),
        # and only partly: a barrier's weight settles it near upright.
        nrm = hf.normal(P, over=0.22)
        yaw = np.array([a for _, a in sc.data["barriers"]])
        usd.write_instancer(stage, where, protos, pos, orientations=usd.quat.on_slope(nrm, yaw, 0.6),
                            proto_indices=np.arange(len(P)) % 2)  # fmt: skip
        n += len(P)
    if sc.data["pipe"]:
        r = float(sc.data["pipe"])
        p = Parts(texel=0.5)
        p.tube(np.c_[path, hf.sample(path) + r], r, sides=16, group="PipePVC")
        usd.write_mesh(stage, f"/World/Trench{t}/Pipe", p.mesh(), materials={"PipePVC": mats["PipePVC"]})
        rec["pipe_invert"] = [round(float(z), 3) for z in hf.sample(path)]
        n += 1
    return n


#: Survey marks' looks: (colour, roughness, lidar tag, coating).
SURVEY_LOOKS = {
    "TargetBlack": ((0.03, 0.03, 0.03), 0.6, "plastic", None), "TargetWhite": ((0.9, 0.9, 0.9), 0.6, "plastic", None),
    "PegTimber": ((0.62, 0.5, 0.33), 0.85, "wood", None), "PegPaint": ((0.9, 0.1, 0.4), 0.5, "wood", "paint"),
    "StringLine": ((1.0, 0.85, 0.1), 0.6, "plastic", None), "Concrete": ((0.62, 0.6, 0.56), 0.9, "concrete", None),
    "Brass": ((0.78, 0.6, 0.25), 0.35, "brass", None), "MastPaint": ((0.92, 0.92, 0.9), 0.5, "steel", "paint"),
    "VaneRed": ((0.8, 0.1, 0.08), 0.5, "steel", "paint"),
}  # fmt: skip


def _survey(site, stage, looks: Looks, sc, k: int) -> int:
    """Survey marks as meshes on the ground's final surface, and their truth as built: targets
    (checkerboards on the slope), pegs (and their string line), a trig (pillar, pin, mast and vanes,
    reference marks). Returns how many."""
    hf = site.hf
    mats = {
        g: looks.preview(g, colour=c, rough=r, tag=t, **({"coating": co} if co else {}))
        for g, (c, r, t, co) in SURVEY_LOOKS.items()
    }
    p = Parts(texel=0.5)
    pos, nrm = settle(hf, sc.xy)
    if sc.kind == "targets":
        nrm = hf.normal(sc.xy, over=sc.data["size"] / 2)  # lying on the ground under it, not on a clod
        half = sc.data["size"] / 2
        frames = usd.quat.to_matrix(usd.quat.tilt_yaw(nrm, np.zeros(len(nrm))))
        for c, R in zip(pos, frames, strict=True):
            for q, (dx, dy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):  # four squares, checkered
                corners = c + R[:, 2] * 0.003 + np.array([[0, 0], [dx, 0], [dx, dy], [0, dy]]) * half @ R[:, :2].T
                p.quad(corners if dx * dy > 0 else corners[::-1], group="TargetBlack" if q % 2 else "TargetWhite")
        by_name = {t["name"]: t for t in site.truth["targets"]}
        for name, c, n in zip(sc.data["names"], pos, nrm, strict=True):
            by_name[name].update(centre=c.round(4).tolist(), size_m=sc.data["size"], normal=n.round(4).tolist())
    elif sc.kind == "pegs":
        h = sc.data["height"]
        for x, y, z in pos:
            p.box((x, y, z + h / 2 - 0.08), (0.05, 0.05, h + 0.16), group="PegTimber")  # 16 cm driven in
            p.box((x, y, z + h - 0.03), (0.052, 0.052, 0.06), group="PegPaint")
        if sc.data["string"] and len(pos) > 1:
            line = np.c_[pos[:, :2], pos[:, 2] + 0.3]
            p.tube(geom2d.resample(line, 0.5), 0.0015, sides=4, group="StringLine")
        by_name = {t["name"]: t for t in site.truth["pegs"]}
        for name, (x, y, z) in zip(sc.data["names"], pos, strict=True):
            by_name[name].update(top=[round(float(x), 4), round(float(y), 4), round(float(z + h), 4)])
    else:  # a trig: the mark, then its reference marks
        (cx, cy, cz), refs = pos[0], pos[1:]
        H = sc.data["height"]
        p.cylinder((cx, cy, cz - 0.3), (cx, cy, cz + 1.2), (0.2, 0.15), sides=16, group="Concrete")
        p.cylinder((cx, cy, cz + 1.2), (cx, cy, cz + 1.22), 0.012, sides=8, group="Brass")
        top = np.array([cx, cy, cz + 1.2 + H])
        for a in (0.0, 2.094, 4.189):  # a tripod mast over the pillar, legs out at the ground
            foot = np.array(
                [
                    cx + 1.1 * np.cos(a),
                    cy + 1.1 * np.sin(a),
                    float(hf.sample(np.array([[cx + 1.1 * np.cos(a), cy + 1.1 * np.sin(a)]]))[0]),
                ]
            )
            p.cylinder(foot, top - [0, 0, 0.6], 0.025, sides=6, group="MastPaint")
        p.cylinder(top - [0, 0, 0.6], top, 0.03, sides=8, group="MastPaint")
        p.box(top - [0, 0, 0.35], (0.5, 0.02, 0.35), group="VaneRed")
        p.box(top - [0, 0, 0.35], (0.02, 0.5, 0.35), group="VaneRed")
        for x, y, z in refs:
            p.box((x, y, z - 0.08), (0.2, 0.2, 0.2), group="Concrete")
            p.cylinder((x, y, z + 0.02), (x, y, z + 0.035), 0.01, sides=8, group="Brass")
        t = site.truth["trig"]
        t.update(
            mark=[round(float(cx), 4), round(float(cy), 4), round(float(cz + 1.22), 4)], mast_top=top.round(4).tolist()
        )
        for r, (x, y, z) in zip(t["reference_marks"], refs, strict=True):
            r["mark"] = [round(float(x), 4), round(float(y), 4), round(float(z + 0.035), 4)]
    usd.write_mesh(stage, f"/World/Survey/{sc.kind.title()}{k}", p.mesh(), materials={g: mats[g] for g in p.names})
    return len(sc.xy)


def _sky(site, run: RunDir) -> str:
    """sky.usda: the preview sky (ClearSky, Los Angeles, September) or, after site.location(), the
    chosen dynamic sky with the sun where it is for that place, date and hour."""
    import datetime
    import re

    from .site import copy_sky

    where = getattr(site, "where", None)
    if where and config.have("simtools"):
        return _weather_sky(site, run, where)
    rel = copy_sky(run.path)
    if not where:
        return rel
    f = run.path / "sky.usda"
    text = f.read_text()
    day = datetime.date.fromisoformat(where["date"]).timetuple().tm_yday
    sky = config.path("skies") / "Dynamic" / f"{where['sky']}.usd"
    text = text.replace(str(config.path("skies") / "Dynamic/ClearSky.usd"), str(sky))
    subs = {r"(location:latitude = )[-\d.]+": where["latitude"], r"(location:longitude = )[-\d.]+": where["longitude"],
            r"(Latitude = )[-\d.]+": where["latitude"], r"(Longitude = )[-\d.]+": where["longitude"],
            r"(TimeOfDay = )[-\d.]+": where["hour"], r"(time:current = )[-\d.]+": where["hour"],
            r"(DayOfYear = )[-\d.]+": day}  # fmt: skip
    for pat, val in subs.items():
        text = re.sub(pat, lambda m, val=val: f"{m.group(1)}{val}", text)
    text = re.sub(r'(string date = ")[^"]+', lambda m: m.group(1) + where["date"], text)
    text = text.replace(
        "Afternoon sun and sky for previews", f"{where['sky']} over {where['latitude']}, {where['longitude']}"
    )
    f.write_text(text)
    return rel


def _weather_sky(site, run: RunDir, where: dict) -> str:
    """sky.usda by simtools.weather (config `simtools`): NVIDIA's dynamic skies as a variant set,
    the sun's axis rotations, light and material inputs set for the place, date and hour, north +Y.
    Unturned, the skies' asset puts the sun 90 degrees clockwise of its bearing in this Z-up stage
    (Denver at noon in the west); turned 90 degrees (north=90) it is at its bearing from +Y. Isaac Sim's Environment panel opens
    on it."""
    import re
    import sys

    root = str(config.path("simtools"))
    if root not in sys.path:
        sys.path.insert(0, root)
    from simtools import weather

    name = re.sub(r"(?<!^)(?=[A-Z])", "_", where["sky"]).lower()  # CumulusLight -> cumulus_light
    name = {"clear_sky": "clear", "cloudy_sky": "cloudy", "night_sky": "night"}.get(name, name)
    stage, _ = usd.new_stage(run / "sky.usda", "/Environment", kind=None)
    weather.asset(run.path)
    said = weather.apply(stage, weather.Weather(sky=name, time=where["hour"], date=where["date"],
                                                latitude=where["latitude"], longitude=where["longitude"], north=90.0,
                                                clouds=where.get("clouds", 0.0), haze=where.get("haze", 0.05)),
                         asset_usd=f"./{weather.ASSET}")  # fmt: skip
    stage.GetRootLayer().Save()
    run.log(f"sky: {said}")
    return "./sky.usda"


def _mountains(site, stage, looks) -> None:
    """A ridge silhouette on the horizon (site.horizon_mountains)."""
    m = site.mountains
    rng = site.rng("mountains")
    n = 400
    az = np.radians(m["bearing"] + np.linspace(-m["width"] / 2, m["width"] / 2, n))
    d = m["distance"] * (1 + 0.15 * np.sin(np.linspace(0, 5, n) + rng.uniform(0, 6)))  # foothills nearer, peaks further
    t = np.linspace(0, 1, n)
    from .field.noise import fbm2

    ridge = fbm2(t * 40, np.zeros(n), scale=3.0, octaves=5, offset=rng.uniform(0, 100)) * 0.5 + 0.5
    lo, hi = m["angle"]
    peak = np.tan(np.radians(lo + (hi - lo) * np.clip(ridge, 0, 1))) * d
    edge = np.minimum(1, np.minimum(t, 1 - t) * 8)  # the range fades out at its ends
    centre = (site.lo + site.hi) / 2
    x = centre[0] + np.sin(az) * d  # compass bearing: 0 north (+y), 90 east (+x)
    y = centre[1] + np.cos(az) * d
    top = np.c_[x, y, peak * edge]
    base = np.c_[x, y, np.full(n, -200.0)]
    pts = np.concatenate([base, top])
    quads = [[k, k + 1, n + k + 1, n + k] for k in range(n - 1)]
    mat = looks.preview("Mountains", colour=m["colour"], rough=1.0, tag="stone")
    usd.write_mesh(stage, "/World/Horizon/Mountains", MeshData(pts, [4] * len(quads), np.ravel(quads)), material=mat,
                   double_sided=True)  # fmt: skip


def build(site, out, *, name=None, blender=None, preview=False, budget=None, tag="", surround=1500.0,
          surround_cover=None, iso=85.0) -> Path:  # fmt: skip
    out = config.path("scenes") if out is None else out
    run = RunDir.replace(out, name, prefix="site") if name else RunDir.new(out, tag=tag, prefix="site")
    try:
        scene = _build(site, run, blender, budget, surround, surround_cover, iso)
    except BaseException:
        run.abandon()
        raise
    if preview:  # after: a preview that fails leaves the build as it is
        from .tools.isaac import preview as render

        render(scene)
    return scene


def _build(site, run, blender, budget, surround, surround_cover, iso) -> Path:
    with run.stage("plan"):
        site.surface_relief()  # each surface's own relief, before anything is set on the ground
        site.truth["site"] = {"lo": site.lo.round(3).tolist(), "hi": site.hi.round(3).tolist(),
                              "ground": [round(float(site.hf.z.min()), 3), round(float(site.hf.z.max()), 3)],
                              "cell": site.hf.cell}  # fmt: skip
        site.plan_png(run / "plan.png", title=f"{run.path.name}: seed {site.seed}")
        dominant, names = ops.dominant(site.layers)
    use_blender = config.have("blender") if blender is None else blender
    if use_blender:  # Blender models while the dressing is written, up to the scatter, which needs its pieces
        blender_done = _start_blender(site, run, budget)
    else:
        with run.stage("geometry"):
            made = _geometry_plain(site, run, budget)
        blender_done = lambda: made  # noqa: E731
    try:
        return _dress(site, run, blender_done, use_blender, surround, surround_cover, iso, dominant, names)
    except BaseException:
        if use_blender:
            blender_done.cancel()
        raise


def _dress(site, run, blender_done, use_blender, surround, surround_cover, iso, dominant, names) -> Path:
    from .tools.summary import problems, summarise

    with run.stage("dressing"):
        stage, root = usd.new_stage(run / "dressing.usdc", "/World", doc=f"envirogen site, seed {site.seed}")
        looks = Looks(stage, "/World/Looks", out_dir=run.path)
        from .site import BUILT

        for mat, (colour, rough, tag_, coating) in BUILT.items():
            if (
                mat == "Water"
                and site.water
                and (wm := config.path("vmaterials") / "Liquids/Water_Murky_Perlinwaves.mdl").exists()
            ):
                looks.mdl(mat, str(wm), sub_id="Water_Murky_Perlinwaves", all_outputs=True,
                          fallback=dict(colour=colour, rough=rough), tag=tag_)  # fmt: skip
            elif mat == "Moss":
                looks.preview(mat, texset="envirogen_moss", colour=(1, 1, 1), tile=4.0, tag=tag_)
            elif mat == "DirtRock":  # stones coated in the soil they rolled out of
                looks.preview(mat, texset="brown_mud_dry", colour=(0.78, 0.74, 0.7), tile=1.0, tag=tag_)
            elif mat == "Rock":
                looks.preview(mat, texset="rock_boulder_dry", colour=(0.9, 0.88, 0.85), tile=1.0, tag=tag_)
            else:
                looks.preview(mat, colour=colour, rough=rough, tag=tag_, coating=coating)
        of_cell, groups = ground_groups(site.layers, dominant, names, cell=site.hf.cell)
        mats = ground_materials(looks, run.path, site.hf, site.layers, groups)
        for line in blend_losses(of_cell, groups, site.layers, cell=site.hf.cell):
            run.log(f"problem: {line}")
        mountains = getattr(site, "mountains", None)
        if mountains:
            surround = max(surround, mountains["distance"] * 1.1)  # ground out to the mountains' feet
            _mountains(site, stage, looks)
        if surround > 0:  # the edge's most common surface carries on to the horizon
            edge = np.r_[dominant[0], dominant[-1], dominant[:, 0], dominant[:, -1]]
            cover = surround_cover or names[int(np.bincount(edge).argmax())]
            _surround(site, stage, cover_material(looks, run.path, cover), surround)
        for k, w in enumerate(site.water):
            usd.write_mesh(stage, f"/World/Water/Puddle{k}", w, material=looks.get("Water"))
    with run.stage("geometry (Blender: the rest of its time)" if use_blender else "geometry (done)"):
        geometry, pieces = blender_done()
    with run.stage("scatter"):
        counts = _scatter(site, stage, looks, run, pieces)
        if getattr(site, "where", None):
            _site_prim(stage, site.where)
        centre = (site.lo + site.hi) / 2
        cams = site.cameras or {f"orbit{k}": (e, t, 24.0, True) for k, (e, t) in
                                enumerate(usd.orbit_views((*centre, 0.0), float(max(site.size)) * 0.7, float(max(site.size)) * 0.3))}  # fmt: skip
        placed = {}
        for cname, (eye, target, focal, above) in cams.items():
            if above:  # z given as height over the ground there
                eye = site.hf.lift(eye[:2], eye[2] if len(eye) > 2 else 1.7)
                target = site.hf.lift(target[:2], target[2] if len(target) > 2 else 0.0)
            far = max(5000.0, (mountains["distance"] * 1.5) if mountains else 0.0)
            usd.look_at(stage, f"/World/Cameras/{cname}", eye, target, focal=focal, iso=iso, clip=(0.05, far))
            placed[cname] = (np.asarray(eye, float), np.asarray(target, float), float(focal))
        stage.Save()
    with run.stage("ground groups"):
        _bind_ground(site, geometry, mats, of_cell, groups)
    sky = _sky(site, run)
    main = run / f"{run.path.name}.usda"  # the file to open is named as its folder; layers lowercase
    usd.layer_stack(main, ["./dressing.usdc", "./geometry.usdc", sky], default_prim="World", mpu=1.0, up="Z",
                    custom={"renderSettings": RENDER}, doc=f"envirogen site (seed {site.seed}). Open or sublayer this.")  # fmt: skip
    site.truth["cameras"] = {  # where they are in the world, as placed
        k: {"eye": e.round(3).tolist(), "target": t.round(3).tolist(), "focal": f} for k, (e, t, f) in placed.items()
    }
    run.write_json("plan.json", site.truth)
    with run.stage("tags"):  # what lidar sees each material as, and each object's class
        from .tagging import tag

        said = tag(main)
        run.log(f"tags: {sum(said['tagged'].values())} materials tagged ({said['decided']} decided), "
                f"{said['kept']} kept, {said['renamed']} put right; {sum(said['classes'].values())} objects "
                f"labelled; {len(said['wrapped'])} assets wrapped")  # fmt: skip
        for name, n in said["unknown"].items():
            run.log(f"problem: material {name} ({n}) not tagged: add it to envirogen/data/materials.json")
        for name in said["guessed"]:
            run.log(f"tags: {name} by its name only: look at it and add it to envirogen/data/materials.json")
    with run.stage("check"):
        s = summarise(main)
        for line in problems(s):
            run.log(f"problem: {line}")
    run.finish(seed=site.seed, instances=counts, faces=s["mesh_faces"], perf=s.get("perf"), blender=use_blender)
    return main
