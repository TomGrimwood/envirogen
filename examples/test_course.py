"""A small survey test course, built only from envirogen: the proof that a new scene is short.

    uv run python examples/test_course.py [--seed 3] [--out out] [--preview]

About 60 x 40 m of rolling grass with: a drain cut across it (trapezoid, 1.2 m deep), a gravel
haul track crossing the drain on a culvert fill, a stockpile, survey pegs along the drain with a
string line, ground control targets, a few SimReady drums and pallets in a laydown, cameras, and
plan.json holding the ground truth a survey is checked against (peg and target positions, the
stockpile's volume, the drain's invert).
"""

import argparse

import numpy as np

from envirogen import config, geom2d, usd
from envirogen.assets import Parts, grass, stones
from envirogen.field import Heightfield, fbm2, ops
from envirogen.looks import Looks, textures
from envirogen.plan import PlanSheet
from envirogen.run import RunDir
from envirogen.scatter import Occupancy, by_density, settle
from envirogen.seeds import Seeds
from envirogen.tools.summary import problems, summarise

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--out", default="out")
ap.add_argument("--grass", type=float, default=6.0, help="grass tufts per m^2 on full grass")
ap.add_argument("--preview", action="store_true", help="render the cameras afterwards (Isaac Sim)")
a = ap.parse_args()
seeds = Seeds(a.seed)
run = RunDir.new(a.out, tag="course", prefix="test_course")
W, D = 60.0, 40.0

with run.stage("terrain"):
    hf = Heightfield.over((-W / 2, -D / 2), (W / 2, D / 2), 0.25)
    off = seeds.rng("relief").uniform(0, 100)
    hf.z = 0.9 * fbm2(hf.X, hf.Y, scale=30, offset=off) + 0.15 * fbm2(hf.X, hf.Y, scale=6, offset=off + 7) + 0.02 * hf.Y
    rng = seeds.rng("layout")
    drain = geom2d.smooth_path(np.c_[np.linspace(-W / 2 - 2, W / 2 + 2, 7), rng.normal(0, 3, 7) + 4], sigma=4, step=0.5)
    track = np.array([[-6, -D / 2 - 2], [-4, 0], [2, D / 2 + 2]], float)
    track = geom2d.smooth_path(geom2d.resample(track, 2.0), sigma=3, step=0.5)
    ground0 = hf.z.copy()
    # The drain falls 1 in 200 along its length from the ground at its start.
    invert0 = float(hf.sample(drain[:1])[0]) - 1.2
    s_drain = geom2d.arclength(drain)
    hf.z, drain_f = ops.corridor(hf, drain, ops.trapezoid(0.5, 1.2, 1.0), reach=3.0, mode="cut",
                                 level=lambda s: invert0 + 1.2 - s / 200, ends="open")  # fmt: skip
    hf.z, track_f = ops.corridor(hf, track, ops.road(2.2, crown=0.03), reach=2.2, mode="set", batter=2.0, smooth=8)
    pile_at = np.array([14.0, -9.0])
    before = hf.z.copy()
    hf.z, pile_f = ops.mound(hf, pile_at, height=2.2, top=0.8, foot=5.0, mode="max")
    pile_volume = float((hf.z - before).sum() * hf.cell**2)
    hf.z = ops.thermal_erode(hf.z, hf.cell, talus_deg=38, iters=20, mask=drain_f["weight"] > 0)

with run.stage("layers"):
    slope = hf.slope(hf.X, hf.Y)
    dug = (hf.z < ground0 - 0.05) & (drain_f["weight"] > 0)
    weights = {
        "Grass": np.ones(hf.shape),
        "Gravel": track_f["weight"] * 2,
        "Soil": dug * 2.0 + (slope > 28) * 1.5,
        "Stockpile": (pile_f > 0.02) * 3.0,
    }
    ground = hf.to_mesh(uv_scale=0.5)
    layer = ops.paint(ground, hf, weights)
    names = ground.group_names

with run.stage("stage"):
    stage, root = usd.new_stage(run / "course.usda", "/World", doc=f"Survey test course, seed {a.seed} (envirogen)")
    looks = Looks(stage)
    mats = {
        "Grass": looks.preview("Grass", texset=textures.use("leafy_grass", run.path), tile=1.5, tag="leaf_grass"),
        "Gravel": looks.preview("Gravel", texset=textures.use("gravel_ground_01", run.path), tile=1.0, tag="gravel"),
        "Soil": looks.preview("Soil", texset=textures.use("brown_mud_02", run.path), tile=1.0, tag="dirt"),
        "Stockpile": looks.preview("Stockpile", texset=textures.use("gravelly_sand", run.path), tag="gravel"),
    }
    usd.write_mesh(stage, "/World/Ground/Terrain", ground, materials=mats)

with run.stage("scatter"):
    occ = Occupancy(gap=0.3)
    occ.keep_clear_path(track, 2.6)
    occ.keep_clear_path(drain, 2.2)
    is_grass = layer.reshape(hf.shape) == names.index("Grass")
    on_grass = lambda P: hf.sample(P, field=is_grass.astype(float)) > 0.99  # noqa: E731
    P = by_density(seeds.rng("grass"), hf.lo, hf.hi, lambda P: a.grass * on_grass(P), peak=a.grass)
    P = P[occ.free_many(P, 0.05, gap=0.0)]
    pos, nrm = settle(hf, P, sink=0.01)
    rng = seeds.rng("tufts")
    proto = rng.choice(
        grass.by_name("Lawn", "LawnTall", "Rough", "Weed", "Clover"), len(P), p=[0.3, 0.35, 0.2, 0.05, 0.1]
    )
    grass.write_grass(stage, "/World/Grass/Tufts", looks, run.path, pos, nrm, rng.uniform(0, 2 * np.pi, len(P)),
                      rng.uniform(0.7, 1.3, len(P)), proto, seed=seeds.int("blades"))  # fmt: skip
    G = by_density(
        seeds.rng("gravel"), hf.lo, hf.hi, lambda P: 40.0 * (hf.sample(P, field=track_f["weight"]) > 0.9), peak=40.0
    )
    gpos, gnrm = settle(hf, G, sink=0.004)
    rng = seeds.rng("stones")
    stones.write_gravel(stage, "/World/Gravel/Stones", looks, gpos, gnrm, rng.uniform(0, 6.3, len(G)),
                        np.exp(rng.normal(0, 0.35, len(G))) * 1.5, seed=seeds.int("stone shapes"))  # fmt: skip

with run.stage("survey"):
    pegs = geom2d.resample(drain, 10.0)[1:-1]
    pegs = pegs + geom2d.normals(pegs) * 2.6  # offset pegs, 2.6 m left of the centre line
    peg_xyz, _ = settle(hf, pegs)
    p = Parts(texel=0.5)
    for x, y, z in peg_xyz:
        p.box((x, y, z + 0.2), (0.05, 0.05, 0.55), group="Timber")
        p.box((x, y, z + 0.44), (0.052, 0.052, 0.06), group="Paint")
    line = np.c_[peg_xyz[:, :2], peg_xyz[:, 2] + 0.3]
    p.tube(geom2d.resample(line, 0.5), 0.0015, sides=4, group="String")
    usd.write_mesh(stage, "/World/Survey/Pegs", p.mesh(), materials={
        "Timber": looks.preview("PegTimber", colour=(0.62, 0.5, 0.33), tag="wood"),
        "Paint": looks.preview("PegPaint", colour=(0.9, 0.1, 0.4), rough=0.5, tag="wood", coating="paint"),
        "String": looks.preview("StringLine", colour=(1.0, 0.85, 0.1), tag="plastic")})  # fmt: skip
    targets = np.array([[-22, -14], [22, -15], [24, 14], [-20, 15], [0, -2]], float)
    t_xyz, t_n = settle(hf, targets)
    t = Parts()
    for c, R in zip(t_xyz, usd.quat.to_matrix(usd.quat.tilt_yaw(t_n, np.zeros(len(t_n)))), strict=True):
        for k, (dx, dy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):  # a 0.6 m checkerboard on the slope
            corners = c + R[:, 2] * 0.003 + np.array([[0, 0], [dx, 0], [dx, dy], [0, dy]]) * 0.3 @ R[:, :2].T
            t.quad(corners if dx * dy > 0 else corners[::-1], group="Black" if k % 2 else "White")
    usd.write_mesh(stage, "/World/Survey/Targets", t.mesh(), materials={
        "Black": looks.preview("TargetBlack", colour=(0.03, 0.03, 0.03), rough=0.6, tag="plastic"),
        "White": looks.preview("TargetWhite", colour=(0.9, 0.9, 0.9), rough=0.6, tag="plastic")})  # fmt: skip

with run.stage("props"):
    props = config.path("simready_props")
    laydown = np.array([-16.0, -10.0])
    rng = seeds.rng("props")
    for k, asset in enumerate(
        ["plasticdrum_a01", "plasticdrum_a02", "plasticdrum_a01", "blockpallet_a01", "standardwoodcrate_a03"]
    ):
        xy = laydown + rng.uniform(-2.5, 2.5, 2)
        if not occ.free(*xy, 0.6):
            continue
        occ.add(*xy, 0.6)
        usd.reference(stage, f"/World/Site/{asset}_{k}", props / asset / f"{asset}.usd", xyz=hf.lift(xy),
                      yaw=rng.uniform(0, 2 * np.pi), up=hf.normal(xy))  # fmt: skip

with run.stage("cameras"):
    views = {f"orbit{k}": (hf.lift(e, 18), hf.lift(t)) for k, (e, t) in enumerate(usd.orbit_views((0, 0, 0), 38, 0))}
    views["drain"] = (hf.lift(pegs[0] + [-3, 2], 1.6), peg_xyz[2])
    views["pile"] = (hf.lift(pile_at + [-9, -6], 2.0), hf.lift(pile_at, 1.0))
    views["laydown"] = (hf.lift(laydown + [6, 5], 1.7), hf.lift(laydown, 0.3))
    for name, (eye, target) in views.items():
        usd.look_at(stage, f"/World/Cameras/{name}", eye, target, focal=24, iso=100)
    usd.custom(root, "course:drainInvertStart", invert0)
    stage.Save()

plan = {
    "seed": a.seed,
    "pegs": peg_xyz.round(3),
    "targets": [{"name": f"GCP{k + 1}", "centre": c.round(3), "size_m": 0.6} for k, c in enumerate(t_xyz)],
    "stockpile": {"centre": pile_at, "volume_m3": round(pile_volume, 2)},
    "drain": {
        "centre_line": drain.round(2),
        "invert_start": round(invert0, 3),
        "fall": "1:200",
        "length_m": round(float(s_drain[-1]), 2),
    },
}
run.write_json("plan.json", plan)
sheet = PlanSheet(hf, px_per_m=10, contours=0.25)
sheet.mask(hf, weights["Gravel"] >= 1, (150, 140, 120, 140))
sheet.mask(hf, dug, (120, 80, 40, 140))
sheet.line(drain, (40, 90, 200), 0.3)
sheet.points(pegs, (220, 20, 90), 3)
sheet.discs(targets, 0.4, (0, 0, 0, 255))
for name, (e, t) in views.items():
    sheet.camera(e, t, name)
sheet.save(run / "plan.png", title=f"Survey test course, seed {a.seed}", notes=[f"stockpile {pile_volume:.1f} m3"])
s = summarise(run / "course.usda")
for line in problems(s):
    run.log(f"problem: {line}")
run.finish(seed=a.seed, instances=s["instances"], faces=s["mesh_faces"])
print(run / "course.usda")
if a.preview:
    from envirogen.tools.isaac import preview

    preview(run / "course.usda", sky="default")
