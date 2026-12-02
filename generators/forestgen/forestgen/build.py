"""Write a planned forest (`layout.Site`) as USD, in a season.

    <Name>/<Name>.usda           open this (named as its folder): the layers below, strongest first
                season.usdc      the season (grim.foliage.core): leaf colour and fall, fallen leaves
                sky.usda         the sky for the season and the hour (simtools.weather), Skies.usda beside it
                forest.usdc      the ground, every tree, shrub, log and rock, the grass, cameras
                assets/          the ground's material and its site map, pruned trees
                textures/        the scans the materials use, hard-linked from envirogen's texture store
                plan.png, plan.json, trees.csv

Open or sublayer `<Name>.usda`; do not reference it into another prim: the
season's classes and fallen leaves are under `/Foliage` and the sky under
`/Environment`, beside `/Forest`, and a reference takes `/Forest` alone.
Z up, metres.
"""

from __future__ import annotations

import dataclasses

import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from envirogen import config, geom2d
from PIL import Image
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdLux, UsdShade, Vt

from . import blender, drift, features, glass, gnss, grass, layout, light, painting, plan, sitework, snow
from . import species as sp
from .layout import Site, smoothstep
from .measure import hidden
from envirogen import usd as eu
from envirogen.cache import cache_key, cached
from envirogen.looks import Looks, Tex, mdl_material, preview_material, preview_shader, set_input
from envirogen.meshdata import MeshData, heightfield_mesh

HERE = Path(__file__).resolve().parent.parent
FOLIAGE = Path(os.environ.get("FORESTGEN_FOLIAGE", Path.home() / "code/general-exts/exts/grim.foliage.core"))
SIMTOOLS = Path(os.environ.get("SIMTOOLS") or config.path("simtools"))
NV = "omni:simready:nonvisual"

#: Where and when: Canterbury, New Zealand. Each season is a date there, and an hour and a sky.
LATITUDE, LONGITUDE = -43.53, 172.64
SEASON = {
    #           date        hour  sky              clouds haze  ground scans (meadow, floor, floor 2)
    "summer": ("2025-12-28", 16.5, "cumulus_light", -0.2, 0.05, ("forrest_ground_01", "forest_leaves_02", "forest_leaves_04")),
    "autumn": ("2025-04-08", 15.0, "cumulus_light", 0.0, 0.2, ("grass_ground", "forest_floor", "forest_leaves_04")),
    # A clear, still day after snow: the low sun throws long shadows and lights the haze between the trees.
    "winter": ("2025-07-02", 12.5, "cumulus_light", -0.3, 0.1, ("leafy_grass", "forest_leaves_04", "forest_leaves_02")),
}
#: Fallen leaves under each broadleaf tree in each season (grim.foliage.core's density: 1 a carpet).
LITTER = {"summer": 0.0, "autumn": 0.35, "winter": 0.0}
TILES = {"grass_ground": 1.8, "forrest_ground_01": 1.8, "leafy_grass": 1.6, "forest_leaves_02": 2.0, "forest_leaves_04": 2.0,
         "forest_floor": 2.2, "snow_02": 2.6}
#: Tints on the forest floor's scans (leaf litter), by season: mossy green in summer.
FLOOR_TINT = {"summer": (0.62, 0.8, 0.42), "autumn": (1.0, 1.0, 1.0), "winter": (0.9, 0.9, 0.85)}
#: Tints on the scans, by season: the meadow greener in summer, browner in autumn.
GRASS_TINT = {"summer": (0.6, 0.78, 0.48), "autumn": (0.78, 0.82, 0.58), "winter": (0.9, 0.88, 0.8)}
#: How bright the light shafts glow (the LightShaft material's nits where it is fully there), by season: in winter's
#: cloud they are faint.
SHAFT_NITS = {"summer": 700.0, "autumn": 600.0, "winter": 250.0}
#: Real-time render settings kept in the main file, <Name>.usda (Isaac Sim applies them on open): the dynamic sky
#: lights little but by its sun, so shade under trees would be black without fill and bounce light.
RENDER_SETTINGS = {
    # Leaves pass light (SimPBR transmission) in real-time path tracing, as grim.foliage.core renders.
    "rtx:rendermode": "RealTimePathTracing",
    # Little fill light under the trees: the shade stays dark, so the sunlit haze shows against it.
    "rtx:sceneDb:ambientLightIntensity": {"summer": 0.1, "autumn": 0.12, "winter": 0.25},
    "rtx:indirectDiffuse:enabled": True,
    "rtx:indirectDiffuse:scalingFactor": {"summer": 1.5, "autumn": 1.6, "winter": 2.5},
    "rtx:post:histogram:enabled": False,
    # Haze in the air (RTX's global volumetric effects), lit by the sun where it comes through the
    # canopy: shafts of sunlight between the trees. Strongly forward scattering (g 0.87), so they show
    # looking towards the sun; at full resolution, or the haze smears over leaves against the sky.
    # Distances are in metres (the stage's units). A render setting, not geometry: lidar does not see it.
    "rtx:raytracing:globalVolumetricEffects:enabled": True,
    "rtx:raytracing:globalVolumetricEffectsFullRes:enabled": True,
    "rtx:raytracing:inscattering:densityMult": 1.0,
    "rtx:raytracing:inscattering:maxDistance": 120.0,
    "rtx:raytracing:inscattering:atmosphereHeight": 40.0,
    "rtx:raytracing:inscattering:depthSlices": 128,
    "rtx:raytracing:inscattering:pixelRatio": 4,
    "rtx:raytracing:inscattering:anisotropyFactor": {"summer": 0.87, "autumn": 0.87, "winter": 0.7},
    "rtx:raytracing:inscattering:singleScatteringAlbedo": Gf.Vec3f(0.98, 0.98, 0.98),
    "rtx:raytracing:inscattering:transmittanceMeasurementDistance": {"summer": 80.0, "autumn": 70.0, "winter": 170.0},
    "rtx:raytracing:inscattering:transmittanceColor": Gf.Vec3f(0.65, 0.67, 0.7),
    # Light through the church's glass: a ray may pass several panes and leaves.
    "rtx:rtpt:maxSpecularAndTransmissionBounces": 6,
    # The light shafts (--shafts) are partly there (fractional cut-out opacity), not all or nothing.
    "rtx:raytracing:fractionalCutoutOpacity": True,
}
MAP_CELL = 0.25  # metres per pixel of the site map
#: While a build hands parts to Blender (`blender.Handoff`), meshes named for it go there, not to the stage.
HANDOFF: blender.Handoff | None = None
#: How deep snow lies on open ground in winter (m), before drifts.
SNOW_DEPTH = 0.32


def log(msg: str) -> None:
    print(f"forestgen: {msg}", flush=True)


# --------------------------------------------------------------------------- small USD helpers


#: The build's materials (envirogen.looks.Looks), made per build in `build`.
LOOKS: Looks | None = None


def _unit(file: str) -> float:
    return eu.units_of(file)


def _place(prim: Usd.Prim, xyz=(0, 0, 0), turn: float = 0.0, scale: float = 1.0) -> None:
    """Placed, turned (degrees) and scaled, ahead of whatever transform the referenced file's prim has."""
    eu.place(prim, xyz, math.radians(turn), scale, suffix="forest")


def _tag(prim: Usd.Prim, base: str, coating: str = "none") -> None:
    eu.nonvisual(prim, base, coating)


def _texture_input(shader: UsdShade.Shader, name: str, file: str, raw: bool) -> None:
    set_input(shader, name, Tex(file, raw))


def _preview_material(stage, path: str, scan: str | None, colour=(0.4, 0.3, 0.2), rough=0.9, tag="none",
                      tile=1.0) -> UsdShade.Material:
    """A UsdPreviewSurface, textured with a scan (its colour and normal maps) by the mesh's `st`, or one colour."""
    return preview_material(stage, path, colour=colour, rough=rough, tag=tag, tile=tile, maps=("diff", "nor_gl"),
                            texset=LOOKS.texset(scan) if scan else None)


_bind = eu.bind


def _mesh(stage, path: str, points, counts, indices, st=None, normals=None) -> UsdGeom.Mesh:
    return eu.write_mesh(stage, path, MeshData(points, counts, indices, st, normals))


# --------------------------------------------------------------------------- the ground


def site_map(site: Site, season: str):
    """The ground material's top-down map (RGBA, rows bottom-up): see ForestGround.mdl; its origin and
    size; and in winter how deep the snow lies at each of its points (m), else None."""
    x0, y0, x1, y1 = site.extent
    xs = np.arange(x0, x1, MAP_CELL) + MAP_CELL / 2
    ys = np.arange(y0, y1, MAP_CELL) + MAP_CELL / 2
    gx, gy = np.meshgrid(xs, ys)
    noise = layout.Noise(site.options.seed + 101)
    into = site.inside(gx, gy)
    ragged = 1.6 * noise.fbm(gx, gy, 4, scale=3.0)
    floor = smoothstep(-1.5, 2.5, into + ragged)
    # How much each point is under a crown: conifers keep snow off; bare broadleaves let most through.
    conifer = np.zeros(gx.shape)
    broad = np.zeros(gx.shape)
    wells = np.zeros(gx.shape)
    for t in site.trees:
        r = t.crown * 0.9
        i0, i1 = np.searchsorted(xs, [t.x - r, t.x + r])
        j0, j1 = np.searchsorted(ys, [t.y - r, t.y + r])
        if i1 <= i0 or j1 <= j0:
            continue
        d = np.hypot(gx[j0:j1, i0:i1] - t.x, gy[j0:j1, i0:i1] - t.y)
        cover = np.clip(1 - d / max(r, 0.1), 0, 1) ** 0.7
        target = conifer if t.kind.habit in ("conifer", "shrub") else broad
        target[j0:j1, i0:i1] = np.maximum(target[j0:j1, i0:i1], cover)
        # A well in the snow round each trunk.
        rw = max(t.dbh, 0.2) * 2.5 + (0.8 if t.kind.habit == "conifer" else 0.2)
        wells[j0:j1, i0:i1] = np.maximum(wells[j0:j1, i0:i1], np.clip(1 - d / rw, 0, 1))
    if season == "winter":
        snow = 1.05 - 0.55 * conifer - 0.1 * broad - 0.6 * wells
        snow += 0.25 * noise.fbm(gx + 13, gy - 7, 4, scale=4.0)
        snow = np.clip(snow, 0, 1) * (0.8 + 0.2 * smoothstep(-2, -10, into)) + 0.45 * smoothstep(2, -6, into)
        snow = np.clip(snow, 0, 1)
        # Trodden paths: the route in and the ways to the things to survey, worn through to the ground
        # along the middle where most feet go, packed down to either side.
        trod = np.zeros(gx.shape)
        for way in [site.route, *site.paths]:
            if len(way) < 2:
                continue
            for q in _resample(np.asarray(way), MAP_CELL):
                i0, i1 = np.searchsorted(xs, [q[0] - 1.2, q[0] + 1.2])
                j0, j1 = np.searchsorted(ys, [q[1] - 1.2, q[1] + 1.2])
                d = np.hypot(gx[j0:j1, i0:i1] - q[0], gy[j0:j1, i0:i1] - q[1])
                trod[j0:j1, i0:i1] = np.maximum(trod[j0:j1, i0:i1], np.exp(-(d / 0.65) ** 2))
        wobble = 0.75 + 0.25 * noise.fbm(gx * 2.0 + 5, gy * 2.0 - 3, 3, scale=1.0)
        trodden = np.clip(trod * wobble, 0, 1)
        # How deep it fell: about SNOW_DEPTH where it lies fully, less under the trees and in the wells
        # round trunks, in gentle swells and the wind's small ripples; then drifted by the wind from
        # mostly one direction (drift.simulate): scoured off what is exposed, deep in the lee of what
        # stands up, banked at its windward foot; then trodden down along the paths, none on the
        # stream's ice; and slid off the roofs along their eaves.
        fell = 0.85 + 0.3 * (0.5 + 0.5 * noise.fbm(gx - 91, gy + 57, 3, scale=6.0))
        fell += 0.12 * noise.fbm(gx * 3 + 4, gy * 3 - 9, 2, scale=1.0)
        # None lies where the ground is steeper than snow holds (a cut bank, the mine's rock faces): it slides.
        hz = site.height(gx, gy)
        sy_, sx_ = np.gradient(hz, MAP_CELL)
        holds = smoothstep(math.tan(math.radians(50)), math.tan(math.radians(35)), np.hypot(sx_, sy_))
        depth = drift.simulate(site, gx, gy, SNOW_DEPTH * snow * fell * holds, site.options.wind) * holds
        depth = depth * (1 - 0.85 * trodden) + drift.eaves(site, gx, gy) * (1 - trodden)
        # Round a fallen log the snow lies lower: what fell on it stays on it (its own cap).
        for lg in site.logs:
            a, b = np.array(lg.a), np.array(lg.b)
            lo = np.minimum(a, b) - lg.radius - 0.8
            hi = np.maximum(a, b) + lg.radius + 0.8
            i0, i1 = np.searchsorted(xs, [lo[0], hi[0]])
            j0, j1 = np.searchsorted(ys, [lo[1], hi[1]])
            if i1 <= i0 or j1 <= j0:
                continue
            q = np.c_[gx[j0:j1, i0:i1].ravel(), gy[j0:j1, i0:i1].ravel()]
            d = layout._seg_dist_many(q, a, b).reshape(j1 - j0, i1 - i0)
            depth[j0:j1, i0:i1] *= 0.35 + 0.65 * smoothstep(lg.radius, lg.radius + 0.8, d)
        if site.stream is not None:
            dist, k = site.stream.nearest(gx, gy)
            depth *= smoothstep(0.2, 1.2, dist - site.stream.water_half()[k])
        # Banked up against the ruin's walls, as wind leaves it: deepest at the wall's foot.
        if site.ruin is not None:
            flatg = np.c_[gx.ravel(), gy.ravel()]
            bank = np.zeros(len(flatg))
            for wa, wb, wr in features.ruin_barriers(site.ruin):
                d = layout._seg_dist_many(flatg, wa, wb) - wr
                bank = np.maximum(bank, np.exp(-np.clip(d, 0, None) / 0.7) * (d > -0.02))
            wob = 0.7 + 0.3 * noise.fbm(gx * 1.5 - 7, gy * 1.5 + 2, 2, scale=1.0).ravel()
            depth += (0.3 * bank * wob).reshape(gx.shape)
        if site.church is not None:  # none under the chapel's roofs (its courtyard keeps its snow)
            under = site.church.bare(np.c_[gx.ravel(), gy.ravel()], 0.05).reshape(gx.shape)
            depth[under] = 0.0
            snow[under] = 0.0
        edge = np.minimum.reduce([gx - x0, x1 - gx, gy - y0, y1 - gy])
        depth *= smoothstep(0.0, 3.0, edge)
        tk = site.track
        if tk is not None:
            # Tyre tracks through the snow along the farm track: packed down, the gravel showing in places.
            lo, hi = tk.centre.min(0) - 3, tk.centre.max(0) + 3
            box = (gx > lo[0]) & (gx < hi[0]) & (gy > lo[1]) & (gy < hi[1])
            js, is_ = np.nonzero(box)
            off, kk = tk.nearest(gx[js, is_], gy[js, is_])
            a_ = np.abs(off)
            rut = np.exp(-((a_ - 0.85) / 0.22) ** 2) * (kk > 0) * (kk < len(tk.centre) - 1)
            road = (a_ < sitework.HALF) * (kk > 0) * (kk < len(tk.centre) - 1)
            depth[js, is_] *= (1 - 0.85 * rut) * (1 - 0.4 * road)
            trodden[js, is_] = np.maximum(trodden[js, is_], 0.9 * rut)
        snow = snow * (1 - 0.42 * trodden)  # packed down along the paths, still snow: a trough, not bare ground
    else:
        snow = np.zeros(gx.shape)
        depth = None
    second = smoothstep(-0.25, 0.35, noise.fbm(gx - 31, gy + 17, 4, scale=7.0) + 0.3 * conifer)
    lush = 0.5 + 0.35 * noise.fbm(gx + 57, gy + 3, 4, scale=11.0)
    lush = np.clip(lush - 0.15 * smoothstep(-12, -2, into) * (season == "autumn"), 0, 1)
    sh = site.shed
    if sh is not None:  # under the shed's roof: bare, trodden ground, no snow, no grass (and out a little)
        al, ac = sh.axes()
        pa = (gx - sh.centre[0]) * al[0] + (gy - sh.centre[1]) * al[1]
        pc = (gx - sh.centre[0]) * ac[0] + (gy - sh.centre[1]) * ac[1]
        d = np.hypot(np.maximum(np.abs(pa) - sitework.SHED_L / 2, 0), np.maximum(np.abs(pc) - sitework.SHED_D / 2, 0))
        if season == "winter":  # the snow lies right up to its eaves, easing down to its floor at their line
            under = 1 - smoothstep(0.3, 1.3, d)
        else:
            under = np.clip(1 - d / 2.5, 0, 1)
        floor = np.maximum(floor, under)
        snow = snow * (1 - under)
        lush = lush * (1 - under)
        if depth is not None:
            depth = depth * (1 - under)
    rgba = np.stack([floor, snow, second, lush], -1)
    return (rgba, (float(x0), float(y0)), (float(xs[-1] - x0 + MAP_CELL / 2), float(ys[-1] - y0 + MAP_CELL / 2)),
            depth)


def _ground_material(stage, path: str, season: str, origin, size, tag: str,
                     mask: str = "./assets/site_map.png") -> UsdShade.Material:
    meadow, floor, floor2 = SEASON[season][5]
    inputs = {}
    for key, scan in (("grass", meadow), ("floor", floor), ("floor2", floor2), ("snow", "snow_02")):
        ts = LOOKS.texset(scan)
        inputs |= {f"{key}_diffuse": Tex(ts.asset("diff")), f"{key}_normal": Tex(ts.asset("nor_gl"), raw=True),
                   f"{key}_height": Tex(ts.asset("disp"), raw=True), f"{key}_tile": float(TILES[scan])}
    inputs |= {"grass_tint": GRASS_TINT[season], "floor_tint": FLOOR_TINT[season], "floor2_tint": FLOOR_TINT[season],
               "snow_amount": 1.0 if season == "winter" else 0.0, "snow_roughness": 0.92, "mask_texture": Tex(mask, raw=True),
               "mask_origin": tuple(map(float, origin)), "mask_size": tuple(map(float, size))}
    # For renderers without MDL: a plain colour.
    colour = {"snow": (0.85, 0.87, 0.9), "dirt": (0.25, 0.19, 0.12)}.get(tag, (0.25, 0.3, 0.12))
    return mdl_material(stage, path, "./assets/ForestGround.mdl", inputs=inputs, fallback=dict(colour=colour, rough=0.9),
                        tag=tag)


def _ground(stage, site: Site, season: str, rgba, origin, size, depth=None) -> None:
    x0, y0, x1, y1 = site.extent
    if HANDOFF is not None:
        _ground_to_blender(stage, site, season, rgba, origin, size, depth)
    elif depth is None:
        h = site.heights
        ny, nx = h.shape
        xs = np.linspace(x0, x1, nx)
        ys = np.linspace(y0, y1, ny)
        gx, gy = np.meshgrid(xs, ys)
    else:
        # Snow lying on the ground: the surface at the site map's points (and the ground's edges),
        # raised by how deep the snow is there.
        mh, mw = depth.shape
        xs = np.r_[x0, origin[0] + (np.arange(mw) + 0.5) * MAP_CELL, x1]
        ys = np.r_[y0, origin[1] + (np.arange(mh) + 0.5) * MAP_CELL, y1]
        gx, gy = np.meshgrid(xs, ys)
        h = site.height(gx, gy) + np.pad(depth, 1, mode="edge")
        ny, nx = h.shape
    if HANDOFF is None:
        _ground_mesh(stage, site, season, rgba, origin, size, gx, gy, xs, ys, h)
    _plain(stage, site, season)


def _ground_mesh(stage, site, season, rgba, origin, size, gx, gy, xs, ys, h) -> None:
    mesh = heightfield_mesh(xs, ys, h, uv_scale=None)
    # Which material each face is, for lidar: what the site map says most of it is.
    c = mesh.face_centres()
    mh, mw = rgba.shape[:2]
    i = np.clip(((c[:, 0] - origin[0]) / size[0] * mw).astype(int), 0, mw - 1)
    j = np.clip(((c[:, 1] - origin[1]) / size[1] * mh).astype(int), 0, mh - 1)
    floor, snow = rgba[j, i, 0], rgba[j, i, 1]
    mesh.groups = np.where(snow > 0.5, 2, np.where(floor > 0.5, 1, 0))
    mesh.group_names = list(GROUND_TAGS)
    tags = {"Meadow": "dead_leaf_grass" if season == "winter" else "leaf_grass", "ForestFloor": "dirt", "Snow": "snow"}
    mats = {name: _ground_material(stage, f"/Forest/Looks/Ground{name}", season, origin, size, tags[name])
            for name in mesh.subsets()}
    eu.write_mesh(stage, "/Forest/Ground/Terrain", mesh, materials=mats)


GROUND_TAGS = ("Meadow", "ForestFloor", "Snow")


def _ground_to_blender(stage, site, season, rgba, origin, size, depth) -> None:
    """The terrain for Blender to make: heights (with the snow on them) at the site map's points."""
    x0, y0, x1, y1 = site.extent
    mh, mw = rgba.shape[:2]
    xs = np.r_[x0, origin[0] + (np.arange(mw) + 0.5) * MAP_CELL, x1]
    ys = np.r_[y0, origin[1] + (np.arange(mh) + 0.5) * MAP_CELL, y1]
    gx, gy = np.meshgrid(xs, ys)
    h = site.height(gx, gy) + (np.pad(depth, 1, mode="edge") if depth is not None else 0.0)
    tk = site.track
    if tk is not None:
        # Wheel ruts worn into the carriageway, a grass strip between them.
        near = np.abs(gx - tk.centre[:, 0].mean()) < 1e9
        box = ((gx > tk.centre[:, 0].min() - 3) & (gx < tk.centre[:, 0].max() + 3)
               & (gy > tk.centre[:, 1].min() - 3) & (gy < tk.centre[:, 1].max() + 3) & near)
        js, is_ = np.nonzero(box)
        off, _ = tk.nearest(gx[js, is_], gy[js, is_])
        a_ = np.abs(off)
        _, kk = tk.nearest(gx[js, is_], gy[js, is_])
        inner = (kk > 0) & (kk < len(tk.centre) - 1)
        if season == "winter":
            h[js, is_] -= 0.06 * np.exp(-((a_ - 0.85) / 0.2) ** 2) * (a_ < sitework.HALF)
        else:  # under the track's own surface (Blender's): out of its way
            h[js, is_] -= 0.25 * np.clip((sitework.HALF + 0.05 - a_) / 0.15, 0, 1) * inner
    HANDOFF.arrays.update(terrain_x=xs, terrain_y=ys, terrain_z=h.astype(np.float32),
                          ground_x=np.linspace(x0, x1, site.heights.shape[1]),
                          ground_y=np.linspace(y0, y1, site.heights.shape[0]), ground_z=site.heights)
    tags = {"Meadow": "dead_leaf_grass" if season == "winter" else "leaf_grass", "ForestFloor": "dirt", "Snow": "snow"}
    mats = {}
    for name, tag in tags.items():
        mats[name] = str(_ground_material(stage, f"/Forest/Looks/Ground{name}", season, origin, size, tag).GetPath())
    mats["Track"] = str(_preview_material(stage, "/Forest/Looks/TrackGravel", "gravel_ground_01", (0.9, 0.88, 0.84), 0.9,
                                          "gravel", tile=1.6).GetPath())

    def faces(centres):
        i = np.clip(((centres[:, 0] - origin[0]) / size[0] * mw).astype(int), 0, mw - 1)
        j = np.clip(((centres[:, 1] - origin[1]) / size[1] * mh).astype(int), 0, mh - 1)
        floor, snow_ = rgba[j, i, 0], rgba[j, i, 1]
        which = np.where(snow_ > 0.5, 2, np.where(floor > 0.5, 1, 0))
        names = np.array(GROUND_TAGS + ("Track",))[which]
        if site.track is not None and season != "winter":
            off, k = site.track.nearest(centres[:, 0], centres[:, 1])
            on = (np.abs(off) < sitework.HALF + 0.1) & (k > 0) & (k < len(site.track.centre) - 1)
            strip = np.abs(off) < 0.35  # the grass between the ruts
            names = np.where(on & ~strip, "Track", names)
        return names, mats

    HANDOFF.terrain_faces = faces


def _plain(stage, site: Site, season: str) -> None:
    x0, y0, x1, y1 = site.extent
    tags = [("Meadow", "dead_leaf_grass" if season == "winter" else "leaf_grass"),
            ("ForestFloor", "dirt"), ("Snow", "snow")]
    origin, size = (0.0, 0.0), (1.0, 1.0)
    # The plain beyond: a ring of flat ground out to 1.5 km, at the terrain's level edge.
    far = 1500.0
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (-far, -far), (far, -far), (far, far), (-far, far)]
    plain = _mesh(stage, "/Forest/Ground/Plain", [(x, y, 0.0) for x, y in ring], [4, 4, 4, 4],
                  [0, 4, 5, 1, 1, 5, 6, 2, 2, 6, 7, 3, 3, 7, 4, 0],
                  normals=[(0, 0, 1)] * 8)
    # Its own map, of one value: the site map's edge would be smeared out across it.
    k = 2 if season == "winter" else (1 if site.options.opening == "clearing" else 0)
    _bind(plain.GetPrim(), _ground_material(stage, "/Forest/Looks/GroundPlain", season, (0.0, 0.0), (1.0, 1.0),
                                            tags[k][1], "./assets/plain_map.png"))


# --------------------------------------------------------------------------- trees


#: How brightly light comes through a leaf from behind (grim.foliage.core's translucency, 0..1).
TRANSLUCENT = 1.0


def _variant(kind: sp.Kind, folder: Path, season: str = "summer") -> str:
    """The tree's file to reference: one written beside the build over NVIDIA's own, with its leaves
    made to pass light (grim.foliage.core.leaves) and, for the forest's interior, its lower branches
    taken off. Edits in the referenced file reach every instance of it, which edits on a tree
    instanced in the scene could not."""
    pruned = f"_pruned_{int(round(kind.prune * 100))}cm" if kind.prune else ""
    file = folder / "assets" / f"{kind.name.lower()}{pruned}.usda"  # layers lowercase
    if file.exists():
        return os.path.relpath(file, folder)
    layer = eu.layer_stack(file, [str(kind.path)], like=kind.path)
    said = f"{kind.name}, its leaves passing light"
    if kind.prune:
        said += (f", with the branches that start below {kind.prune:.1f} m (at scale {kind.scale}) hidden,"
                 " as in a dense stand")
        for inst_path, ids in hidden(kind.path, kind.prune / kind.scale):
            spec = Sdf.CreatePrimInLayer(layer, inst_path)
            spec.specifier = Sdf.SpecifierOver
            attr = Sdf.AttributeSpec(spec, "invisibleIds", Sdf.ValueTypeNames.Int64Array)
            attr.default = Vt.Int64Array(ids)
    layer.documentation = f"{said}. Written by forestgen."
    leaves = _foliage()[2]
    stage = Usd.Stage.Open(layer)
    found = leaves.materials(stage, [stage.GetDefaultPrim().GetPath()])
    left = leaves.translucent(found, leaves.Look(brightness=TRANSLUCENT))
    if left:
        log(f"{kind.name}: {len(left)} leaf materials left opaque")
    if season == "winter":
        # Snow on its branches and needles; a deciduous tree's leaves gone, whatever the season left.
        deciduous = kind.habit not in ("conifer", "shrub")
        made, gone, kept = snow.cover(stage, snow.materials(stage, stage.GetDefaultPrim().GetPath()), "./Snowy.mdl",
                                      deciduous, leaves)
        if kept:
            log(f"{kind.name}: {kept} materials left without snow (inside instances, or not OmniPBR)")
    layer.Save()
    return os.path.relpath(file, folder)


def _snowy_file(file: Path, folder: Path) -> str:
    """A copy of `file` (by reference, as a sublayer) with snow on it, beside the build."""
    out = folder / "assets" / "snowy" / f"{file.stem}.usda"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        layer = eu.layer_stack(out, [str(file)], like=file)
        stage = Usd.Stage.Open(layer)
        snow.cover(stage, snow.materials(stage, stage.GetDefaultPrim().GetPath()), "../Snowy.mdl", False, _foliage()[2])
        layer.Save()
    return str(out)


ROLE_FOLDER = {"interior": "Canopy", "edge": "TreeLine", "under": "Understorey", "meadow": "Opening",
               "backdrop": "Surround"}


def _trees(stage, site: Site, folder: Path) -> list[tuple[Sdf.Path, layout.Tree]]:
    made = []
    for k, t in enumerate(site.trees):
        group = ROLE_FOLDER[t.role]
        path = Sdf.Path(f"/Forest/Trees/{group}/T{k:04d}_{t.kind.name}")
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.GetReferences().AddReference(_variant(t.kind, folder, site.options.season))
        prim.SetInstanceable(True)
        _place(prim, (t.x, t.y, t.z), t.turn, t.scale * _unit(str(t.kind.path)))
        prim.CreateAttribute("forest:species", Sdf.ValueTypeNames.String, custom=True).Set(t.kind.name)
        prim.CreateAttribute("forest:dbh", Sdf.ValueTypeNames.Float, custom=True).Set(round(t.dbh, 3))
        prim.CreateAttribute("forest:height", Sdf.ValueTypeNames.Float, custom=True).Set(round(t.height, 2))
        made.append((path, t))
    for group in ROLE_FOLDER.values():
        if stage.GetPrimAtPath(f"/Forest/Trees/{group}"):
            Usd.ModelAPI(stage.GetPrimAtPath(f"/Forest/Trees/{group}")).SetKind(Kind.Tokens.group)
    return made


#: Summer's grass, x its planned height by tuft: grazed pasture, the tall grass not yet run up.
SUMMER_GRASS = {"Meadow": 0.55, "Seeding": 0.55, "Woodland": 0.6, "Weed": 0.6, "Rough": 0.75}
#: Summer's clumps of tall grass (not the lupins), x their planned size.
SUMMER_CLUMPS = 0.7


def _tufts(stage, site: Site, path: str, sc: layout.Scatter, keep: np.ndarray, o, folder: Path, lift=None) -> None:
    """Grass tufts (grass.TUFTS) where the plan put them; in snow, the tallest poke through."""
    if o.season == "winter":
        # Dead stalks poking through the snow, here and there: the tall tufts only, sparsely.
        tall = np.isin(sc.index, [grass.NAMES.index(n) for n in ("Weed", "Straw", "Seeding", "Meadow")])
        keep = tall & (np.random.default_rng(o.seed).random(len(keep)) < 0.06)
    # Flowers only in their season.
    out_of_season = [grass.NAMES.index(n) for n in ("Daisy", "Buttercup", "Clover") if n not in grass.FLOWERING[o.season]]
    keep = keep & ~np.isin(sc.index, out_of_season)
    xy, idx = sc.xy[keep], sc.index[keep]
    z = sc.z[keep] + (lift(xy) * 0.75 if lift is not None and len(xy) else 0.0)  # stalks standing out of the snow
    size = sc.size[keep]
    if o.season == "summer":  # grazed and growing: the tall grass shorter than it stands in autumn
        short = np.array([SUMMER_GRASS.get(n, 1.0) for n in grass.NAMES])
        size = size * short[idx]
    grass.write(stage, path, xy, z, site.normal(xy[:, 0], xy[:, 1]) if len(xy) else np.zeros((0, 3)),
                idx, np.radians(sc.turn[keep]), size, o.season, folder, o.seed)


def _scatter(stage, path: str, sc: layout.Scatter, keep: np.ndarray | None = None) -> list[Sdf.Path]:
    """A point instancer of NVIDIA plants; returns its prototypes' paths."""
    if keep is not None:
        sc = layout.Scatter(sc.kinds, sc.xy[keep], sc.index[keep], sc.size[keep], sc.turn[keep], sc.z[keep])
    if not len(sc.xy):
        return []
    protos = [eu.reference_prototype(stage, path, kind.name, kind.path, scale=kind.scale) for kind in sc.kinds]
    eu.write_instancer(stage, path, protos, np.c_[sc.xy, sc.z], orientations=eu.quat.yaw(np.radians(sc.turn)),
                       scales=sc.size, proto_indices=sc.index)
    return protos


# --------------------------------------------------------------------------- deadwood and rocks


def _log_mesh(lg: layout.Log, rng, sides: int = 14, snow: bool = False):
    """A fallen log: a bent, tapering tube on the ground, with its ends; and, in snow, a cap on top."""
    a = np.array([*lg.a, lg.za])
    b = np.array([*lg.b, lg.zb])
    axis = b - a
    length = float(np.linalg.norm(axis))
    u = axis / length
    side = np.cross(u, [0, 0, 1.0])
    side /= max(np.linalg.norm(side), 1e-6)
    up = np.cross(side, u)
    n = max(8, int(length / 0.25) + 1)
    t = np.linspace(0, 1, n)
    bend = rng.uniform(-0.04, 0.04) * length * np.sin(np.pi * t)
    radius = lg.radius * (1 - 0.25 * t) * (1 + 0.04 * np.sin(t * length * 3.1 + rng.uniform(0, 6)))
    flat = 1 - 0.18 * lg.decay  # a rotten log has slumped
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    centres = a + np.outer(t, axis) + np.outer(bend, side)
    ring = (np.cos(ang)[None, :, None] * side[None, None] + flat * np.sin(ang)[None, :, None] * up[None, None])
    pts = centres[:, None, :] + radius[:, None, None] * ring
    st = np.stack(np.meshgrid(ang / (2 * np.pi) * 2 * np.pi * lg.radius / 0.9, t * length / 0.9), -1)
    idx = np.arange(n * (sides + 1)).reshape(n, sides + 1)
    quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    body = (pts.reshape(-1, 3), quads, st.reshape(-1, 2))
    # Ends: a fan each.
    ends = []
    for k, c in ((0, centres[0]), (n - 1, centres[-1])):
        rim = pts[k, :-1]
        ends.append((c, rim, k == 0))
    cap = None
    if snow and lg.decay < 0.9:
        # Snow along the top of the log: thickest on the ridge, thinning to nothing at its sides and at
        # both ends, so it closes onto the bark rather than standing off it as a shell.
        top = np.linspace(-1.5, 1.5, 13) + np.pi / 2
        across = np.clip(np.cos(top - np.pi / 2), 0, 1) ** 1.5
        along = np.sin(np.pi * t) ** 0.35
        thick = 0.003 + 0.075 * across[None, :] * along[:, None] * (1 - 0.5 * lg.decay)
        ring2 = (np.cos(top)[None, :, None] * side[None, None] + flat * np.sin(top)[None, :, None] * up[None, None])
        cpts = centres[:, None, :] + (radius[:, None, None] + thick[:, :, None]) * ring2
        m = cpts.shape[0]
        cidx = np.arange(m * len(top)).reshape(m, len(top))
        cq = np.stack([cidx[:-1, :-1], cidx[1:, :-1], cidx[1:, 1:], cidx[:-1, 1:]], -1).reshape(-1, 4)
        cst = np.stack(np.meshgrid(top / 2.6, t * length / 2.6), -1).reshape(-1, 2)
        cap = (cpts.reshape(-1, 3), cq, cst)
    return body, ends, cap


def _stump_mesh(s: layout.Stump, sides: int = 14, snow: bool = False):
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    hs = np.array([-0.15, 0.0, 0.12, s.height])
    rs = s.radius * np.array([1.3, 1.22, 1.05, 1.0])
    pts = np.stack([s.x + rs[:, None] * np.cos(ang), s.y + rs[:, None] * np.sin(ang),
                    s.z + hs[:, None] + 0 * ang], -1)
    st = np.stack(np.meshgrid(ang * s.radius / 0.9, hs / 0.9), -1)
    idx = np.arange(4 * (sides + 1)).reshape(4, sides + 1)
    quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    top = (np.array([s.x, s.y, s.z + s.height]), pts[-1, :-1])
    cap = None
    if snow:
        rr = s.radius * np.array([0.98, 0.8, 0.4, 0.0])
        zz = s.z + s.height + np.array([0.0, 0.045, 0.07, 0.075])
        cpts = np.stack([s.x + rr[:, None] * np.cos(ang), s.y + rr[:, None] * np.sin(ang), zz[:, None] + 0 * ang], -1)
        cidx = np.arange(4 * (sides + 1)).reshape(4, sides + 1)
        cq = np.stack([cidx[:-1, :-1], cidx[:-1, 1:], cidx[1:, 1:], cidx[1:, :-1]], -1).reshape(-1, 4)
        cap = (cpts.reshape(-1, 3), cq, (cpts[..., :2].reshape(-1, 2)) / 1.5)
    return (pts.reshape(-1, 3), quads, st.reshape(-1, 2)), top, cap


class _Batch:
    """Many small meshes gathered into one."""

    def __init__(self):
        self.pts, self.faces, self.counts, self.st = [], [], [], []
        self.n = 0

    def quads(self, pts, quads, st):
        self.pts.append(pts)
        self.faces.append(quads.ravel() + self.n)
        self.counts.append(np.full(len(quads), 4))
        self.st.append(st)
        self.n += len(pts)

    def fan(self, centre, rim, flip=False):
        pts = np.vstack([centre[None], rim])
        k = len(rim)
        tri = np.array([[0, 1 + i, 1 + (i + 1) % k] for i in range(k)])
        if flip:
            tri = tri[:, ::-1]
        uv = (pts[:, :2] - centre[:2]) / 0.5 + 0.5
        self.pts.append(pts)
        self.faces.append(tri.ravel() + self.n)
        self.counts.append(np.full(k, 3))
        self.st.append(uv)
        self.n += len(pts)

    def write(self, stage, path, mat, blender_name: str | None = None, group: str = "Deadwood"):
        if not self.pts:
            return
        if HANDOFF is not None and blender_name:
            HANDOFF.part(blender_name, group, np.vstack(self.pts), np.concatenate(self.counts),
                         np.concatenate(self.faces), np.vstack(self.st), str(mat.GetPath()))
            return
        m = _mesh(stage, path, np.vstack(self.pts), np.concatenate(self.counts), np.concatenate(self.faces),
                  st=np.vstack(self.st))
        _bind(m.GetPrim(), mat)


def _deadwood(stage, site: Site, season: str, rng) -> None:
    snow = season == "winter" and HANDOFF is None  # Blender builds snow up on them itself
    bark = _preview_material(stage, "/Forest/Looks/Bark", "bark_brown_02", (0.85, 0.8, 0.75), 0.9, "bark")
    rotten = _preview_material(stage, "/Forest/Looks/RottenBark", "bark_brown_02", (0.55, 0.5, 0.42), 0.95, "bark")
    wood = _preview_material(stage, "/Forest/Looks/EndGrain", None, (0.2, 0.13, 0.07), 0.85, "wood")
    snowmat = _preview_material(stage, "/Forest/Looks/SnowCap", "snow_02", (1, 1, 1), 0.92, "snow")
    fresh, old, ends, caps = _Batch(), _Batch(), _Batch(), _Batch()
    for lg in site.logs:
        body, fans, cap = _log_mesh(lg, rng, snow=snow)
        (old if lg.decay > 0.6 else fresh).quads(*body)
        for c, rim, first in fans:
            ends.fan(c, rim, flip=first)
        if cap:
            caps.quads(*cap)
    for s in site.stumps:
        body, top, cap = _stump_mesh(s, snow=snow)
        fresh.quads(*body)
        ends.fan(*top)
        if cap:
            caps.quads(*cap)
    fresh.write(stage, "/Forest/Deadwood/Logs", bark, "Logs")
    old.write(stage, "/Forest/Deadwood/RottenLogs", rotten, "RottenLogs")
    ends.write(stage, "/Forest/Deadwood/Ends", wood, "LogEnds")
    caps.write(stage, "/Forest/Deadwood/Snow", snowmat)


def _rocks(stage, site: Site, season: str, folder: Path) -> None:
    root = sp.VEGETATION

    def ref(file: Path) -> str:
        return _snowy_file(file, folder) if season == "winter" else str(file)

    for k, r in enumerate(site.rocks):
        file = root / f"{r.file}.usda"
        eu.reference(stage, f"/Forest/Rocks/Boulder{k:03d}", ref(file), xyz=(r.x, r.y, r.z), yaw=math.radians(r.turn),
                     scale=r.scale * _unit(str(file)), in_metres=False)
    stones = site.stones if season != "winter" else site.stones[::4]
    if not stones:
        return
    files = sorted({s.file for s in stones})
    protos = [eu.reference_prototype(stage, "/Forest/Rocks/Stones", f.split("/")[-1], ref(root / f"{f}.usda"),
                                     scale=_unit(str(root / f"{f}.usda")), in_metres=False) for f in files]
    eu.write_instancer(stage, "/Forest/Rocks/Stones", protos, [(s.x, s.y, s.z) for s in stones],
                       orientations=eu.quat.yaw(np.radians([s.turn for s in stones])), scales=[s.scale for s in stones],
                       proto_indices=[files.index(s.file) for s in stones])


# --------------------------------------------------------------------------- things to survey


#: NVIDIA's Base Materials pack (OmniPBR materials with their textures beside them).
MATERIALS = Path(os.environ.get("FORESTGEN_MATERIALS", "/opt/omniverse/data/packs/Base_Materials/Materials/Base"))


#: vMaterials' murky water with Perlin-noise waves (trenchgen's puddles use it too).
WATER_MDL = Path(os.environ.get("FORESTGEN_WATER", "/opt/omniverse/data/packs/vMaterials_2_4_0/Materials/vMaterials_2/"
                                "Liquids/Water_Murky_Perlinwaves.mdl"))


def _pack_material(stage, path: str, name: str, colour, tag: str) -> UsdShade.Material:
    """One of the Base Materials pack's, read where it is, with a plain colour for renderers without MDL."""
    return mdl_material(stage, path, str(MATERIALS / f"{name}.mdl"), sub_id=name.split("/")[-1], tag=tag,
                        fallback=dict(colour=colour, rough=0.1 if tag == "water" else 0.85))


def _boxes(stage, path: str, boxes: features.Boxes, mat: UsdShade.Material, blender_name: str | None = None,
           group: str = "") -> None:
    made = boxes.arrays()
    if made is None:
        return
    pts, counts, idx, st = made
    if HANDOFF is not None and blender_name:
        HANDOFF.part(blender_name, group, pts, counts, idx, st, str(mat.GetPath()), smooth=False)
        return
    _bind(_mesh(stage, path, pts, counts, idx, st=st).GetPrim(), mat)


def _features(stage, site: Site, season: str) -> None:
    """The stream and its footbridge, the ruined cottage, the fence, the trig and the boundary pegs
    (`features`), each under `/Forest/Features`."""
    rng = np.random.default_rng(site.options.seed + 502)
    st = site.stream
    if st is not None:
        pts, counts, idx, uv = features.water_mesh(st)
        mesh = _mesh(stage, "/Forest/Features/Stream/Water", pts, counts, idx, st=uv,
                     normals=np.tile([0.0, 0.0, 1.0], (len(pts), 1)))
        mat = _pack_material(stage, "/Forest/Looks/StreamWater", "Natural/Water_Opaque", (0.01, 0.02, 0.03), "water")
        if WATER_MDL.exists() and season != "winter":
            # Rippled, murky water, as trenchgen's puddles: vMaterials' Perlin waves, a volume too. (Under
            # winter's bright sky it reflects nearly white, like snow: then the pack's plain dark water.)
            sh = UsdShade.Shader(stage.GetPrimAtPath("/Forest/Looks/StreamWater/Shader"))
            sh.SetSourceAsset(Sdf.AssetPath(str(WATER_MDL)), "mdl")
            sh.SetSourceAssetSubIdentifier("Water_Murky_Perlin_Green_Lake_Min", "mdl")
            out = sh.GetOutput("out")
            mat.CreateVolumeOutput("mdl").ConnectToSource(out)
            mat.CreateDisplacementOutput("mdl").ConnectToSource(out)
        _bind(mesh.GetPrim(), mat)
        if st.bridge_at >= 0:
            logs, planks = features.bridge_meshes(st, rng)
            _boxes(stage, "/Forest/Features/Footbridge/Timbers", logs, UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/Bark")),
                   "BridgeTimbers", "Footbridge")
            _boxes(stage, "/Forest/Features/Footbridge/Deck", planks,
                   _preview_material(stage, "/Forest/Looks/Planks", "weathered_planks", (0.9, 0.88, 0.85), 0.85, "wood"),
                   "BridgeDeck", "Footbridge")
    if site.ruin is not None and HANDOFF is not None:
        r = site.ruin
        HANDOFF.ruin = {"centre": list(map(float, r.centre)), "floor": r.floor, "thick": r.thick, "length": r.length,
                        "width": r.width, "column": features.COLUMN,
                        "walls": [{"name": w["name"], "a": list(map(float, w["a"])), "b": list(map(float, w["b"])),
                                   "heights": [float(h) for h in w["heights"]]} for w in r.walls],
                        "chimney": {"centre": list(map(float, r.chimney["centre"])), "along": r.chimney["along"],
                                    "across": r.chimney["across"], "height": r.chimney["height"],
                                    "yaw": r.chimney["yaw"]} if r.chimney else None}
        _preview_material(stage, "/Forest/Looks/RuinStone", "rock_boulder_dry", (0.8, 0.78, 0.74), 0.9, "stone", tile=1.0)
        _preview_material(stage, "/Forest/Looks/RuinCore", "forest_floor", (0.32, 0.28, 0.24), 0.95, "stone")
    elif site.ruin is not None:
        stone, _ = features.ruin_meshes(site.ruin, np.random.default_rng(site.options.seed + 501))
        _boxes(stage, "/Forest/Features/Ruin/Stonework", stone,
               _pack_material(stage, "/Forest/Looks/Stonework", "Stone/Fieldstone", (0.45, 0.43, 0.4), "stone"))
    sv = site.survey
    if sv is not None:
        timber = _pack_material(stage, "/Forest/Looks/Timber", "Wood/Timber", (0.4, 0.33, 0.25), "wood")
        posts, wires = features.fence_meshes(sv, rng)
        _boxes(stage, "/Forest/Features/Fence/Posts", posts, timber, "FencePosts", "Fence")
        _boxes(stage, "/Forest/Features/Fence/Wire", wires,
               _preview_material(stage, "/Forest/Looks/Wire", None, (0.42, 0.42, 0.4), 0.45, "steel"))
        legs, concrete, white, black = features.trig_meshes(sv) if HANDOFF is None else (features.Boxes(),) * 4
        _boxes(stage, "/Forest/Features/Trig/Legs", legs, timber)
        _boxes(stage, "/Forest/Features/Trig/Block", concrete,
               _preview_material(stage, "/Forest/Looks/Concrete", None, (0.55, 0.54, 0.5), 0.9, "concrete"))
        _boxes(stage, "/Forest/Features/Trig/Vanes", white,
               _preview_material(stage, "/Forest/Looks/WhitePaint", None, (0.85, 0.85, 0.83), 0.6, "painted_wood"))
        _boxes(stage, "/Forest/Features/Trig/Band", black,
               _preview_material(stage, "/Forest/Looks/BlackPaint", None, (0.03, 0.03, 0.03), 0.6, "painted_wood"))
        wood, top, tape = features.peg_meshes(sv, rng)
        _boxes(stage, "/Forest/Features/Pegs/Pegs", wood,
               _preview_material(stage, "/Forest/Looks/PegTimber", None, (0.62, 0.5, 0.36), 0.9, "wood"))
        _boxes(stage, "/Forest/Features/Pegs/Tops", top,
               _preview_material(stage, "/Forest/Looks/BluePaint", None, (0.05, 0.2, 0.7), 0.6, "painted_wood"))
        _boxes(stage, "/Forest/Features/Pegs/Tape", tape,
               _preview_material(stage, "/Forest/Looks/FlaggingTape", None, (1.0, 0.15, 0.55), 0.5, "plastic"))
    if HANDOFF is not None:
        _works_to_blender(stage, site)
    if season == "winter":
        _winter_features(stage, site)
    if stage.GetPrimAtPath("/Forest/Features"):
        Usd.ModelAPI(stage.GetPrimAtPath("/Forest/Features")).SetKind(Kind.Tokens.group)


def _works_to_blender(stage, site: Site) -> None:
    """What a surveyor measures (`sitework`), for Blender to build; and the materials it is made of."""
    w = HANDOFF.works
    tr = site.trig
    if tr is not None:
        w["trig"] = {"mark": tr.mark, "legs": tr.legs, "apex": tr.apex, "mast_top": tr.mast_top, "turn": tr.turn,
                     "refs": tr.refs}
    w["targets"] = [list(map(float, p)) for p in site.targets]
    tk = site.track
    if tk is not None:
        w["track"] = {"centre": tk.centre, "level": tk.level, "half": sitework.HALF}
        w["gravel_disp"] = str(LOOKS.texset("gravel_ground_01").file("disp"))
        mat = UsdShade.Material.Define(stage, "/Forest/Looks/TrackSurface")
        sh = UsdShade.Shader.Define(stage, "/Forest/Looks/TrackSurface/Shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset(Sdf.AssetPath("./assets/TrackSurface.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("TrackSurface", "mdl")
        for key, scan, kinds in (("gravel", "gravel_ground_01", ("diffuse", "normal", "height", "rough")),
                                 ("mud", "brown_mud_rocks_01", ("diffuse", "normal"))):
            for kind in kinds:
                short = {"diffuse": "diff", "normal": "nor_gl", "height": "disp", "rough": "rough"}[kind]
                _texture_input(sh, f"{key}_{kind}", LOOKS.texset(scan).asset(short), kind != "diffuse")
        sh.CreateInput("wetness", Sdf.ValueTypeNames.Float).Set({"summer": 0.45, "autumn": 0.85}.get(site.options.season, 0.7))
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
        pv = UsdShade.Shader.Define(stage, "/Forest/Looks/TrackSurface/Preview")
        pv.CreateIdAttr("UsdPreviewSurface")
        pv.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.42, 0.38, 0.33))
        mat.CreateSurfaceOutput().ConnectToSource(pv.ConnectableAPI(), "surface")
        _tag(mat.GetPrim(), "gravel")
    if tk is not None and tk.culvert:
        c = tk.culvert
        w["culvert"] = {k: c[k] for k in ("centre", "along", "invert", "road", "length")}
    if site.gate:
        w["gate"] = site.gate
    sp = site.stockpile
    if sp is not None:
        w["stockpile"] = {"origin": sp.origin, "cell": sp.cell}
        HANDOFF.arrays["stockpile_h"] = sp.heights.astype(np.float32)
    pl = site.power
    if pl is not None:
        heading = np.array([math.cos(pl.heading), math.sin(pl.heading), 0.0])
        tops = pl.tops()
        guys = []
        for k, sgn in ((0, -1), (len(tops) - 1, 1)):
            anchor = tops[k][:2] + heading[:2] * sgn * 6.5
            guys.append([tops[k] - [0, 0, 1.1], [*anchor, float(site.height(*anchor)) + 0.1]])
        w["power"] = {"heading": pl.heading, "bases": [list(q[:3]) for q in pl.poles], "tops": tops,
                      "conductors": [pl.conductor(k, side) for k in range(len(tops) - 1) for side in (-1, 1)],
                      "guys": guys}
    if site.church is not None:
        _church_to_blender(stage, site)
    if site.adit is not None:
        _adit_to_blender(stage, site)
    if site.hut is not None:
        _hut_to_blender(stage, site)
    if site.shed is not None:
        sh = site.shed
        winter = site.options.season == "winter"
        HANDOFF.works["shed"] = sitework.shed_job(sh, winter)
        shows = sh.dirt_mask & (sitework.shed_winter_mask(sh) if winter else True)  # in winter, snow past its eaves
        HANDOFF.arrays["shed_z"] = np.where(shows, sh.dirt_z, np.nan).astype(np.float32)
        HANDOFF.arrays["shed_stones"] = sh.dirt_stones.astype(np.float32)
        # Its ground as the worksites' is: GroundBlend over the surfaces painted on it, grouped by tile.
        from envirogen.field import Grid, ops
        from envirogen.looks.ground import ground_groups, ground_materials

        grid = Grid(sh.dirt_lo, sitework.DIRT_CELL, sh.dirt_z.shape)
        dominant, names = ops.dominant(sh.dirt_layers)
        of_cell, groups = ground_groups(sh.dirt_layers, dominant, names, cell=sitework.DIRT_CELL)
        mats = ground_materials(LOOKS, Path(stage.GetRootLayer().realPath).parent, grid, sh.dirt_layers, groups,
                                prefix="ShedGround")
        HANDOFF.shed_ground = (grid, of_cell, [str(m.GetPath()) for m in mats])
        HANDOFF.materials["ShedDirt"] = str(mats[0].GetPath())
        for name, scan, colour, rough, tag in (
                ("ShedSteel", "rusty_metal_02", (0.75, 0.55, 0.45), 0.6, "oxidized_steel"),
                ("ShedSheets", "rusty_metal_sheet", (0.85, 0.72, 0.62), 0.55, "oxidized_steel"),
                ("ShedTarp", None, (0.05, 0.22, 0.6), 0.6, "plastic")):
            _preview_material(stage, f"/Forest/Looks/{name}", scan, colour, rough, tag, tile=1.0)
    pt = site.plot
    if pt is not None:
        trees = []
        for k, tag in pt.trees:
            t = site.trees[k]
            m = layout.measured(t.kind)
            a = math.radians(t.turn)
            off = np.array([m.trunk_x * math.cos(a) - m.trunk_y * math.sin(a),
                            m.trunk_x * math.sin(a) + m.trunk_y * math.cos(a)]) * t.scale
            trees.append({"x": t.x + off[0], "y": t.y + off[1], "z": t.z, "dbh": t.dbh, "tag": tag})
        w["plot"] = {"centre": pt.centre, "radius": pt.radius, "trees": trees}
    mats = (("TrigTimber", "weathered_planks", (0.62, 0.58, 0.52), 0.85, "wood"),
            ("Concrete", "concrete_floor_02", (0.85, 0.84, 0.8), 0.9, "concrete"),
            ("WhitePaint", None, (0.82, 0.82, 0.8), 0.55, "painted_wood"),
            ("BlackPaint", None, (0.03, 0.03, 0.03), 0.55, "painted_wood"),
            ("Bronze", None, (0.55, 0.38, 0.18), 0.35, "brass"),
            ("Galvanised", "metal_plate", (0.75, 0.76, 0.76), 0.45, "steel"),
            ("Aluminium", None, (0.72, 0.73, 0.74), 0.35, "aluminum"),
            ("CulvertBore", None, (0.05, 0.05, 0.05), 0.9, "concrete"),
            ("Gravel", "gravel_ground_01", (0.8, 0.79, 0.76), 0.92, "gravel"),
            ("PoleTimber", "weathered_planks", (0.48, 0.42, 0.35), 0.85, "wood"),
            ("Porcelain", None, (0.45, 0.32, 0.22), 0.25, "marble"),
            ("Conductor", None, (0.35, 0.35, 0.36), 0.4, "aluminum"),
            ("PlotPaint", None, (0.95, 0.78, 0.05), 0.6, "painted_wood"),
            ("PegTimber", None, (0.62, 0.5, 0.36), 0.9, "wood"),
            ("FlaggingTape", None, (1.0, 0.15, 0.55), 0.5, "plastic"),
            ("Timber", None, (0.4, 0.33, 0.25), 0.85, "wood"))
    for name, scan, colour, rough, tag in mats:
        if not stage.GetPrimAtPath(f"/Forest/Looks/{name}"):
            _preview_material(stage, f"/Forest/Looks/{name}", scan, colour, rough, tag, tile=1.0)
    if not stage.GetPrimAtPath("/Forest/Looks/RuinStone"):
        _preview_material(stage, "/Forest/Looks/RuinStone", "rock_boulder_dry", (0.8, 0.78, 0.74), 0.9, "stone", tile=1.0)
    # Metal and paint: their numbers as such.
    for name, metal in (("Bronze", 1.0), ("Galvanised", 1.0), ("Aluminium", 1.0), ("Conductor", 1.0)):
        preview_shader(UsdShade.Material(stage.GetPrimAtPath(f"/Forest/Looks/{name}"))).CreateInput(
            "metallic", Sdf.ValueTypeNames.Float).Set(metal)


def _simpbr(stage, path: str, texture: str, opacity: str | None = None, tint=(1.0, 1.0, 1.0), ratio=0.5,
            glow=1.4, rough=0.6, tag="none") -> UsdShade.Material:
    """A translucent SimPBR material (as grim.foliage.core makes leaves): `texture` its colour, `opacity`
    a mask to cut it out by."""
    inputs = {"diffuse_texture": Tex(texture), "diffuse_tint": tint, "reflection_roughness_constant": rough,
              "enable_transmission": True, "opacity_ratio": ratio, "opacity_multiplier": glow}
    if opacity:
        inputs |= {"enable_opacity": True, "opacity_texture": Tex(opacity, raw=True), "enable_opacity_cutout": True,
                   "alpha_cutout_cutoff": 0.5}
    return mdl_material(stage, path, "SimPBR.mdl", inputs=inputs, fallback=dict(colour=(0.1, 0.25, 0.08)), tag=tag)


#: How bright the light the sun throws through a window is (its rect light's nits, at the sun square on),
#: and the faint glow every window lets in from the sky.
#: The sun's light: a distant light's intensity times pi is the lux it gives (as beamng2usd found against
#: RTX renders); the skies' sun is 5000. A window spot's beam: shaping focus (cos^focus), radius.
SUN_LUX = 5000.0 * math.pi
WINDOW_FOCUS, WINDOW_SPOT_R = 300.0, 0.03
#: How brightly the chapel's glass glows from the sky behind it (nits), as the eye sees windows from inside.
GLASS_GLOW = {"figure": 60.0, "oculus_w": 45.0, "porch": 40.0, "*": 25.0}
#: The haze inside the chapel, thinner than the forest's: through a few metres of it, looking at a bright
#: window, the forest's would veil the glass.
INSIDE_SETTINGS = "/rtx/raytracing/inscattering/densityMult=0.2"
#: A candle gives about 1 cd; a lantern here, glazed and trimmed bright, about 14 (radiance = cd / (pi r^2)).
CANDLE_CD, LANTERN_CD = 1.2, 14.0
#: A painting's light: the lux on its middle, and its beam's focus (cos^focus; the light's intensity is
#: raised by (focus + 1) / 2 so the middle gets its lux whatever the focus).
PICTURE_LUX, PICTURE_FOCUS = 250.0, 2.0
#: The windows with a robin in their glass.
ROBINS = ("porch", "aisle_2")
#: The daylight each window lets in, as a soft rect light filling its opening on the room's side (RTX's
#: real-time rays to the sky stop at glass, so without it a room is lit only where the sun comes in).
#: The sky's luminance seen through the trees round the clearing (nits), the share old glass passes, and
#: the share of the sun on its glass that it scatters into the room (StainedGlass.mdl's `scatter`).
SKY_NITS, GLASS_PASSES, GLASS_SCATTERS = 2500.0, 0.35, 0.3
#: The share of the sun on a window's glass the spotlights carry straight through (the rest of what old
#: glass passes, it scatters: the window's rect light carries that).
SUN_THROUGH = 0.2


def _unseen(light) -> None:
    """A light the camera does not see (only what it lights): its glow is the flame's or the glass's."""
    light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool, custom=False).Set(False)


def _hole_half_at(o, z: float) -> float:
    """Half an opening's width at z (as the Blender step's `hole_half`)."""
    w, sill, spring, arch = o["width"], o["sill"], o["spring"], o["arch"]
    if arch in ("circle", "rose"):
        dz = z - spring
        return math.sqrt(max((w / 2) ** 2 - dz * dz, 0.0))
    if z < sill:
        return 0.0
    if z <= spring:
        return w / 2
    if arch == "flat":
        return 0.0
    dz = z - spring
    return max(math.sqrt(max(w * w - dz * dz, 0.0)) - w / 2, 0.0) if arch == "pointed" else math.sqrt(max((w / 2) ** 2 - dz * dz, 0.0))


#: A 40 W lamp's luminous intensity (cd): about 450 lm all round.
BULB_CD = 35.0
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")


def _font(size: int):
    from PIL import ImageFont

    return ImageFont.truetype(str(FONT), size) if FONT.exists() else ImageFont.load_default(size)


def _sign_image(file: Path, rng) -> None:
    """The DANGER sign at the cutting: white enamel, a red band, black capitals; rust where the enamel
    has chipped, streaks run down from its two bolts."""
    from PIL import ImageDraw

    w, h = 1000, 600
    im = Image.new("RGB", (w, h), (232, 228, 214))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 190], fill=(178, 28, 24))
    d.text((w / 2, 98), "DANGER", font=_font(140), fill=(240, 236, 224), anchor="mm")
    d.text((w / 2, 330), "OLD MINE WORKINGS", font=_font(78), fill=(20, 20, 20), anchor="mm")
    d.text((w / 2, 460), "KEEP OUT", font=_font(110), fill=(20, 20, 20), anchor="mm")
    a = np.asarray(im, float)
    yy, xx = np.mgrid[0:h, 0:w]
    rust = np.zeros((h, w))
    for _ in range(40):  # chips, rusted
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(4, 22)
        rust = np.maximum(rust, np.clip(1.2 - np.hypot(xx - cx, yy - cy) / r, 0, 1))
    for bx in (60, w - 60):  # streaks from the bolts
        rust = np.maximum(rust, 0.55 * np.exp(-((xx - bx - 8 * np.sin(yy / 40)) / 14) ** 2) * (yy > 60) * np.exp(-(yy - 60) / 380))
    rust = np.clip(rust + 0.12 * (yy > h - 30), 0, 1)[..., None]
    grime = 0.9 + 0.1 * np.random.default_rng(int(rng.integers(1 << 30))).random((h, w, 1))
    a = (a * (1 - rust) + np.array([118, 62, 30]) * rust) * grime
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(file)


def _plate_image(file: Path, name: str) -> None:
    """A station's name painted on the rock: a rough white patch, black stencilled letters."""
    from PIL import ImageDraw

    w, h = 256, 160
    im = Image.new("RGB", (w, h), (92, 86, 78))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10, 12, w - 10, h - 12], 18, fill=(226, 224, 216))
    d.text((w / 2, h / 2 + 4), name, font=_font(96), fill=(18, 18, 18), anchor="mm")
    im.save(file)


def _adit_to_blender(stage, site: Site) -> None:
    """The adit, for Blender to build (the hill and the cutting are in the ground already); the materials
    it is made of, the sign's and the station plates' pictures, and a light in each bulb that is not
    broken."""
    ad = site.adit
    job = sitework.adit_job(ad, site.height)
    HANDOFF.works["adit"] = job
    folder = Path(stage.GetRootLayer().realPath).parent
    (folder / "assets" / "adit").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(site.options.seed + 1300)
    _sign_image(folder / "assets" / "adit" / "sign.png", rng)
    for name, *_ in ad.marks:
        _plate_image(folder / "assets" / "adit" / f"{name}.png", name)
        path = f"/Forest/Looks/AditNo_{name}"
        preview_material(stage, path, diffuse=f"./assets/adit/{name}.png", rough=0.7, tag="stone", coating="paint")
        HANDOFF.materials[f"AditNo_{name}"] = path
    preview_material(stage, "/Forest/Looks/AditSign", diffuse="./assets/adit/sign.png", rough=0.45, tag="steel",
                     coating="paint")
    for name, scan, colour, rough, tag in (
            ("AditRock", "rock_boulder_dry", (0.62, 0.58, 0.52), 0.9, "stone"),
            ("AditQuartz", "rock_boulder_dry", (1.6, 1.58, 1.5), 0.45, "stone"),
            ("AditFloor", "brown_mud_rocks_01", (0.62, 0.56, 0.5), 0.8, "mud"),
            ("AditTimber", "rough_wood", (0.5, 0.42, 0.34), 0.9, "wood"),
            ("AditIron", "rusty_metal_02", (0.8, 0.62, 0.5), 0.6, "oxidized_steel"),
            ("AditRope", None, (0.52, 0.42, 0.28), 0.95, "fabric"),
            ("AditCable", None, (0.03, 0.03, 0.03), 0.5, "rubber"),
            ("AditBulb", None, (1.0, 0.86, 0.6), 0.2, "clear_glass"),
            ("AditPrism", None, (0.95, 0.55, 0.05), 0.4, "plastic"),
            ("AditPrismGlass", None, (0.55, 0.57, 0.6), 0.03, "clear_glass")):
        _preview_material(stage, f"/Forest/Looks/{name}", scan, colour, rough, tag, tile=1.0)
    if not stage.GetPrimAtPath("/Forest/Looks/StreamWater"):  # no stream: still the water in its drain
        _preview_material(stage, "/Forest/Looks/StreamWater", None, (0.02, 0.025, 0.03), 0.05, "water")
    preview_shader(UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/AditBulb"))).CreateInput(
        "emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(4.0, 2.9, 1.5))
    root = "/Forest/AditLights"
    for k, (x, y, z, lit) in enumerate(ad.bulbs):
        if not lit:
            continue
        lt = UsdLux.SphereLight.Define(stage, f"{root}/Bulb{k:02d}")
        _unseen(lt)
        lt.CreateRadiusAttr(0.022)
        lt.CreateIntensityAttr(BULB_CD / (math.pi * 0.022 ** 2))
        lt.CreateEnableColorTemperatureAttr(True)
        lt.CreateColorTemperatureAttr(2600.0)
        UsdLux.ShadowAPI.Apply(lt.GetPrim())
        UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(x, y, z))


def _hut_to_blender(stage, site: Site) -> None:
    """The woodcutter's hut for Blender to build; its materials; its windows' pale green leaded quarries
    (glass.quarries, as the chapel's plain windows, through StainedGlass); the lantern lit inside it."""
    hut = site.hut
    HANDOFF.works["hut"] = sitework.hut_job(hut)
    folder = Path(stage.GetRootLayer().realPath).parent
    gdir = folder / "assets" / "glass"
    gdir.mkdir(parents=True, exist_ok=True)
    for k, (_, _, _, w, h, key) in enumerate(hut.windows):
        file = gdir / f"{key}.png"
        args = (w, h, site.options.seed + 50 + k, file, "flat", h)
        cached(cache_key("forestgen glass", "quarries", [a for a in args if a is not file], code=(glass,)),
               {"png": file}, make=lambda args=args: glass.quarries(*args))
        path = f"/Forest/Looks/Glass_{key}"
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset(Sdf.AssetPath("./assets/StainedGlass.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("StainedGlass", "mdl")
        _texture_input(sh, "glass", f"./assets/glass/{key}.png", False)
        sh.CreateInput("glow", Sdf.ValueTypeNames.Float).Set(GLASS_GLOW["figure"])  # lamplit: they glow green
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
        pv = UsdShade.Shader.Define(stage, f"{path}/Preview")
        pv.CreateIdAttr("UsdPreviewSurface")
        pv.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.7, 0.8, 0.66))
        pv.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(pv.ConnectableAPI(), "surface")
        _tag(mat.GetPrim(), "glass")
        HANDOFF.materials[f"Glass_{key}"] = path
    for name, scan, colour, rough, tag in (
            ("HutBoards", "weathered_planks", (0.78, 0.72, 0.62), 0.85, "wood"),
            ("HutFrame", "rough_wood", (0.5, 0.4, 0.3), 0.85, "wood"),
            ("HutLining", "dark_wooden_planks", (0.45, 0.38, 0.32), 0.85, "wood"),
            ("HutLogs", "rough_wood", (0.85, 0.68, 0.48), 0.9, "wood")):
        _preview_material(stage, f"/Forest/Looks/{name}", scan, colour, rough, tag, tile=1.0)
    lt = UsdLux.SphereLight.Define(stage, "/Forest/HutLights/Lantern")
    _unseen(lt)
    lt.CreateRadiusAttr(0.012)
    lt.CreateIntensityAttr(3 * LANTERN_CD / (math.pi * 0.012 ** 2))  # a good paraffin lamp, turned up
    lt.CreateEnableColorTemperatureAttr(True)
    lt.CreateColorTemperatureAttr(1800.0)
    q = hut.to_world(0.0, 0.0)
    UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(q[0], q[1], hut.floor_z() + 1.95))


def _church_lights(stage, site: Site, job) -> None:
    """A light in each flame; and behind each window the sun is on, the sun through its glass, in its
    colours, along the sun's rays."""
    ch = site.church
    root = "/Forest/Features/Church/Lights"
    folder = Path(stage.GetRootLayer().realPath).parent
    for k, (x, y, z, h, r) in enumerate(job["candles"]):
        lt = UsdLux.SphereLight.Define(stage, f"{root}/Candle{k:02d}")
        _unseen(lt)
        lt.CreateRadiusAttr(0.006)
        lt.CreateIntensityAttr(CANDLE_CD / (math.pi * 0.006 ** 2))
        lt.CreateEnableColorTemperatureAttr(True)
        lt.CreateColorTemperatureAttr(1850.0)
        UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(x, y, z + h + 0.022))
    for k, (x, y, z, _) in enumerate(job["lanterns"]):
        lt = UsdLux.SphereLight.Define(stage, f"{root}/Lantern{k:02d}")
        _unseen(lt)
        lt.CreateRadiusAttr(0.012)
        lt.CreateIntensityAttr(LANTERN_CD / (math.pi * 0.012 ** 2))
        lt.CreateEnableColorTemperatureAttr(True)
        lt.CreateColorTemperatureAttr(1800.0)
        UsdGeom.Xformable(lt).AddTranslateOp().Set(Gf.Vec3d(x, y, z + 0.12))
    for p in job.get("paintings", []):
        # A picture light: a warm spot in the hood over the painting, aimed down at its middle, bright enough
        # to give it about 250 lux, a gallery's, over the room's daylight.
        c, n = np.asarray(p["centre"], float), np.r_[p["into"], 0.0]
        hood = c + n * 0.45 + np.array([0, 0, p["height"] / 2 + 0.09 + 0.03 + 0.12])
        aim = c + n * 0.07 - np.array([0, 0, 0.1])
        d = float(np.linalg.norm(aim - hood))
        cos_on = float(n @ (hood - aim)) / d
        cd = PICTURE_LUX * d * d / max(cos_on, 0.2)
        lt = UsdLux.SphereLight.Define(stage, f"{root}/Picture_{p['name']}")
        _unseen(lt)
        lt.CreateRadiusAttr(0.02)
        lt.CreateIntensityAttr(float(cd * (PICTURE_FOCUS + 1) / 2 / (math.pi * 0.02 ** 2)))
        lt.CreateEnableColorTemperatureAttr(True)
        lt.CreateColorTemperatureAttr(2900.0)
        UsdLux.ShadowAPI.Apply(lt.GetPrim())
        sh = UsdLux.ShapingAPI.Apply(lt.GetPrim())
        sh.CreateShapingConeAngleAttr(70.0)
        sh.CreateShapingConeSoftnessAttr(0.4)
        sh.CreateShapingFocusAttr(PICTURE_FOCUS)
        eye = Gf.Vec3d(*map(float, hood))
        m = Gf.Matrix4d().SetLookAt(eye, Gf.Vec3d(*map(float, aim)), Gf.Vec3d(0, 0, 1))
        UsdGeom.Xformable(lt).AddTransformOp().Set(m.GetInverse())
    sun = sun_direction(site.options.season)
    travel = -np.asarray(sun) / np.linalg.norm(sun)
    flat = travel[:2] / max(np.linalg.norm(travel[:2]), 1e-6)
    for w in job["walls"]:
        a, b = np.asarray(w["a"]), np.asarray(w["b"])
        wu = (b - a) / np.linalg.norm(b - a)
        out = np.array([wu[1], -wu[0]])
        thick = w["thick"]
        for o in w["openings"]:
            if "glass" not in o or o["glass"] in job.get("boarded", ()):
                continue
            key = o["glass"]
            if o["arch"] == "circle":
                zc, hgt = o["spring"], o["width"]
            else:
                apex = o["spring"] + (o["width"] / 2 if o["arch"] == "round" else 0.0)
                zc, hgt = (o["sill"] + apex) / 2, apex - o["sill"]
            facing = float(-out @ flat)  # > 0: the sun's rays come in through it
            strength = max(facing, 0) * min(1.0, sun[2] * 2.5)
            img = np.asarray(Image.open(folder / "assets" / "glass" / f"{key}.png").convert("RGB"), float) / 255
            ih, iw = img.shape[:2]
            cos_in = max(float(travel @ np.r_[-out, 0.0]), 0.0)
            # The daylight through it: a rect light over the opening, just inside it, facing into the room,
            # the glass's colour, as bright as the sky through the glass plus the sun the glass scatters.
            glassy = img[img.max(-1) > 0.08].reshape(-1, 3)
            if len(glassy):
                col = glassy.mean(0)
                lum = float(col @ [0.2126, 0.7152, 0.0722])
                sunlit = SUN_LUX * cos_in * GLASS_SCATTERS / math.pi if strength > 0.25 else 0.0
                nits = (SKY_NITS * GLASS_PASSES + sunlit) * lum
                hue = col / max(lum, 1e-3)
                rw = o["width"] - 0.08
                rh = hgt - 0.08
                if o["arch"] == "circle":
                    rw = rh = o["width"] * 0.8  # the square of the same area as the round window
                elif o["arch"] == "round":
                    rh = hgt - o["width"] * 0.2  # the arch's head is a little less than a rectangle
                lt = UsdLux.RectLight.Define(stage, f"{root}/Day_{key}")
                _unseen(lt)
                lt.CreateWidthAttr(float(rw))
                lt.CreateHeightAttr(float(rh))
                lt.CreateColorAttr(Gf.Vec3f(*np.clip(hue / max(hue.max(), 1.0), 0, 1).tolist()))
                lt.CreateIntensityAttr(float(nits * max(hue.max(), 1.0)))
                UsdLux.ShadowAPI.Apply(lt.GetPrim())
                # Its X along the wall, Y up, Z out of the room: a rect light shines down its -Z, inward.
                pos = np.r_[a + wu * o["s"] - out * (thick / 2 + 0.03), ch.ground + zc]
                m = Gf.Matrix4d(wu[0], wu[1], 0, 0, 0, 0, 1, 0, out[0], out[1], 0, 0, *map(float, pos), 1)
                UsdGeom.Xformable(lt).AddTransformOp().Set(m)
            # The sun through it: a grid of narrow spotlights in the glass, each the colour of the glass
            # where it is, all along the sun's rays, so the window throws its colours into the haze and
            # onto the floor. (RTX's real-time rays to the sun stop at glass, so it would throw none.)
            if strength <= 0.25:  # the sun barely on it
                continue
            nx = max(2, round(o["width"] / 0.2))
            nz = max(3, round(hgt / 0.28))
            zlo = zc - hgt / 2
            for i in range(nx):
                for j in range(nz):
                    fu, fv = (i + 0.5) / nx, (j + 0.5) / nz
                    sx = (fu - 0.5) * o["width"]
                    zz = zlo + fv * hgt
                    if abs(sx) > _hole_half_at(o, zz) - 0.04:
                        continue
                    cell = img[int((1 - (j + 1) / nz) * ih):int((1 - j / nz) * ih), int(i / nx * iw):int((i + 1) / nx * iw)]
                    glassy = cell[cell.max(-1) > 0.08]  # the glass, not its lead
                    if len(glassy) < 4:
                        continue
                    col = glassy.mean(0)
                    lum = float(col @ [0.2126, 0.7152, 0.0722])
                    # Just inside the room, clear of the reveal (behind the glass they are shut in; against the
                    # wall they glare on the brick beside), shining on along the sun's rays.
                    pos = np.r_[a + wu * (o["s"] + sx) - out * (thick / 2 + 0.12), ch.ground + zz]
                    # Physical: the sunlight falling on this cell of glass, less what the glass takes, sent as
                    # a beam of this focus (its flux is I * 2 pi / (focus + 1)), from a sphere of radius r.
                    area = (o["width"] / nx) * (hgt / nz)
                    # Old glass, dusty and a little frosted, passes a fifth of the sun straight through.
                    flux = SUN_LUX * cos_in * area * lum * SUN_THROUGH
                    cd = flux * (WINDOW_FOCUS + 1) / (2 * math.pi)
                    lt = UsdLux.SphereLight.Define(stage, f"{root}/Sun_{key}_{i}_{j}")
                    _unseen(lt)
                    lt.CreateRadiusAttr(WINDOW_SPOT_R)
                    hue = col / max(float(col @ [0.2126, 0.7152, 0.0722]), 1e-3)  # luminance 1: the colour alone
                    lt.CreateColorAttr(Gf.Vec3f(*np.clip(hue / max(hue.max(), 1.0), 0, 1).tolist()))
                    lt.CreateIntensityAttr(float(cd / (math.pi * WINDOW_SPOT_R ** 2) * max(hue.max(), 1.0)))
                    UsdLux.ShadowAPI.Apply(lt.GetPrim())
                    sh = UsdLux.ShapingAPI.Apply(lt.GetPrim())
                    sh.CreateShapingConeAngleAttr(180.0)
                    sh.CreateShapingFocusAttr(WINDOW_FOCUS)
                    eye = Gf.Vec3d(*map(float, pos))
                    m = Gf.Matrix4d().SetLookAt(eye, eye + Gf.Vec3d(*map(float, travel)), Gf.Vec3d(0, 0, 1))
                    UsdGeom.Xformable(lt).AddTransformOp().Set(m.GetInverse())


def _church_to_blender(stage, site: Site) -> None:
    """The chapel for Blender to build (`sitework.church_job`), its glass drawn, its ivy's leaves, its lights,
    and what it is made of."""
    ch = site.church
    folder = Path(stage.GetRootLayer().realPath).parent
    job = sitework.church_job(ch, np.random.default_rng(site.options.seed + 600))
    HANDOFF.works["chapel"] = job
    gdir = folder / "assets" / "glass"
    gdir.mkdir(parents=True, exist_ok=True)
    seed = site.options.seed * 31
    pdir = folder / "assets" / "paintings"
    pdir.mkdir(parents=True, exist_ok=True)
    for p in job.get("paintings", []):
        how = painting.make(p["name"], pdir / f"{p['name']}.png")
        print(f"forestgen: painting {p['name']}: {how}", flush=True)
        path = f"/Forest/Looks/Painting_{p['name']}"
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)  # oil under old varnish
        st = UsdShade.Shader.Define(stage, f"{path}/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, f"{path}/picture")
        tex.CreateIdAttr("UsdUVTexture")
        _texture_input(tex, "file", f"./assets/paintings/{p['name']}.png", False)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    openings = [o for w in job["walls"] for o in w["openings"]] + job["tower"]["openings"]
    for o in openings:
        key = o.get("glass")
        if not key:
            continue
        seed += 1
        file = gdir / f"{key}.png"
        top = o["spring"] + (o["width"] / 2 if o["arch"] == "round" else 0.0)
        if o["arch"] == "circle":
            draw, args = glass.rose, (o["width"], seed, file)
        elif key == "figure":  # the great east window over the altar: a Minion in glory
            draw, args = glass.holy_minion, (o["width"], o["spring"] + o["width"] / 2 - o["sill"], o["spring"] - o["sill"], seed, file)
        elif key in ROBINS:  # cheerful ones: one to greet whoever comes in, one to look across at from the nave
            draw, args = glass.robin, (o["width"], top - o["sill"], o["spring"] - o["sill"], seed, file, o["arch"])
        else:
            draw, args = glass.quarries, (o["width"], top - o["sill"], seed, file, o["arch"], o["spring"] - o["sill"])
        # Each pane drawn once for its shape and seed (the Minion takes seconds), kept until glass.py changes.
        cached(cache_key("forestgen glass", draw.__name__, [a for a in args if a is not file], code=(glass,)),
               {"png": file}, make=lambda draw=draw, args=args: draw(*args))
        path = f"/Forest/Looks/Glass_{key}"
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset(Sdf.AssetPath("./assets/StainedGlass.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("StainedGlass", "mdl")
        _texture_input(sh, "glass", f"./assets/glass/{key}.png", False)
        sh.CreateInput("glow", Sdf.ValueTypeNames.Float).Set(GLASS_GLOW.get(key, GLASS_GLOW["*"]))
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
        pv = UsdShade.Shader.Define(stage, f"{path}/Preview")
        pv.CreateIdAttr("UsdPreviewSurface")
        pv.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.4)
        mat.CreateSurfaceOutput().ConnectToSource(pv.ConnectableAPI(), "surface")
        _tag(mat.GetPrim(), "glass")
        HANDOFF.materials[f"Glass_{key}"] = path
    _church_lights(stage, site, job)
    glass.ivy_leaf(folder / "assets" / "ivy_leaf.png", folder / "assets" / "ivy_leaf_alpha.png")
    _simpbr(stage, "/Forest/Looks/IvyLeaf", "./assets/ivy_leaf.png", "./assets/ivy_leaf_alpha.png", (2.3, 2.3, 2.1),
            ratio=0.6, glow=1.0, rough=0.35, tag="leaf")
    Image.new("RGB", (8, 8), (236, 170, 96)).save(gdir / "lantern.png")  # smoked amber glass
    for path, mdl, sub, inputs in (("/Forest/Looks/LanternGlass", "StainedGlass.mdl", "StainedGlass",
                                    {"glass": "./assets/glass/lantern.png"}),
                                   ("/Forest/Looks/Flame", "Flame.mdl", "Flame", {})):
        mat = UsdShade.Material.Define(stage, path)
        sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
        sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        sh.SetSourceAsset(Sdf.AssetPath(f"./assets/{mdl}"), "mdl")
        sh.SetSourceAssetSubIdentifier(sub, "mdl")
        for k_, v_ in inputs.items():
            _texture_input(sh, k_, v_, False)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
        _tag(mat.GetPrim(), "glass" if "Glass" in path else "none")
    for name, scan, colour, rough, tag in (
            ("WallRender", "painted_plaster_wall", (0.9, 0.68, 0.4), 0.92, "concrete"),
            ("WallBrick", "red_brick_03", (0.62, 0.46, 0.4), 0.9, "brick"),
            ("WallLime", "painted_plaster_wall", (0.82, 0.78, 0.7), 0.9, "concrete"),
            ("RoofSlates", "roof_slates_03", (0.5, 0.5, 0.55), 0.7, "stone"),
            ("RoofBoards", "dark_wooden_planks", (0.7, 0.62, 0.55), 0.8, "wood"),
            ("RoofTimber", "dark_wooden_planks", (0.55, 0.48, 0.42), 0.8, "wood"),
            ("FloorBrick", "herringbone_brick", (0.8, 0.7, 0.65), 0.85, "brick"),
            ("FloorStone", "cobblestone_floor_08", (0.85, 0.83, 0.8), 0.9, "stone"),
            ("Chairs", "wood_floor_worn", (1.15, 0.95, 0.7), 0.7, "wood"),
            ("Furniture", "dark_wooden_planks", (0.9, 0.8, 0.7), 0.75, "wood"),
            ("Altar", "rock_boulder_dry", (1.0, 0.96, 0.88), 0.85, "stone"),
            ("ChurchDressings", "rock_boulder_dry", (1.0, 0.95, 0.85), 0.85, "stone"),
            ("StairTimber", "dark_wooden_planks", (0.8, 0.7, 0.6), 0.8, "wood"),
            ("Boards", "weathered_planks", (0.75, 0.7, 0.62), 0.9, "wood"),
            ("BelfryStone", "rock_boulder_dry", (0.95, 0.9, 0.8), 0.85, "stone"),
            ("WellStones", "rock_boulder_dry", (0.8, 0.78, 0.72), 0.9, "stone"),
            ("ChurchIron", None, (0.04, 0.04, 0.04), 0.5, "steel"),
            ("Gilt", None, (0.85, 0.62, 0.22), 0.3, "brass"),
            ("Wax", None, (0.9, 0.84, 0.68), 0.45, "plastic")):
        _preview_material(stage, f"/Forest/Looks/{name}", scan, colour, rough, tag, tile=1.0)
    for name in ("Gilt",):
        preview_shader(UsdShade.Material(stage.GetPrimAtPath(f"/Forest/Looks/{name}"))).CreateInput(
            "metallic", Sdf.ValueTypeNames.Float).Set(1.0)
    # Laid stone (Stone.mdl), and the tower's stone (the stone-wall scan).
    _preview_material(stage, "/Forest/Looks/WallStones", "rock_boulder_dry", (0.75, 0.73, 0.68), 0.9, "stone", tile=1.0)
    sm = UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/WallStones"))
    ss = UsdShade.Shader.Define(stage, "/Forest/Looks/WallStones/Weathered")
    ss.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    ss.SetSourceAsset(Sdf.AssetPath("./assets/Stone.mdl"), "mdl")
    ss.SetSourceAssetSubIdentifier("Stone", "mdl")
    _texture_input(ss, "rock", LOOKS.texset("rock_boulder_dry").asset("diff"), False)
    _texture_input(ss, "rock_normal", LOOKS.texset("rock_boulder_dry").asset("nor_gl"), True)
    _texture_input(ss, "grain", LOOKS.texset("concrete_floor_02").asset("diff"), False)
    ss.CreateInput("ground", Sdf.ValueTypeNames.Float).Set(float(ch.ground))
    sm.CreateSurfaceOutput("mdl").ConnectToSource(ss.CreateOutput("out", Sdf.ValueTypeNames.Token))
    _preview_material(stage, "/Forest/Looks/TowerStone", "stone_wall", (0.85, 0.82, 0.76), 0.9, "stone", tile=1.0)
    # Brick (Brick.mdl), its mortar, the creeper's leaves (green in summer, red in autumn).
    _preview_material(stage, "/Forest/Looks/Mortar", "concrete_floor_02", (0.4, 0.38, 0.35), 0.95, "concrete", tile=1.0)
    _preview_material(stage, "/Forest/Looks/Brick", "red_brick_03", (0.8, 0.6, 0.5), 0.9, "brick", tile=1.0)
    bm = UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/Brick"))
    bs = UsdShade.Shader.Define(stage, "/Forest/Looks/Brick/Weathered")
    bs.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    bs.SetSourceAsset(Sdf.AssetPath("./assets/Brick.mdl"), "mdl")
    bs.SetSourceAssetSubIdentifier("Brick", "mdl")
    _texture_input(bs, "grain", LOOKS.texset("concrete_floor_02").asset("diff"), False)
    bs.CreateInput("moss", Sdf.ValueTypeNames.Float).Set(0.6)
    bm.CreateSurfaceOutput("mdl").ConnectToSource(bs.CreateOutput("out", Sdf.ValueTypeNames.Token))
    season_tint = {"autumn": (3.0, 1.1, 0.5)}.get(site.options.season, (1.7, 2.3, 1.3))
    _simpbr(stage, "/Forest/Looks/CreeperLeaf", "./assets/ivy_leaf.png", "./assets/ivy_leaf_alpha.png", season_tint,
            ratio=0.55, glow=1.2, rough=0.5, tag="leaf")
    # The render outside: weathered (Render.mdl), over its plain look for renderers without MDL.
    mat = UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/WallRender"))
    sh = UsdShade.Shader.Define(stage, "/Forest/Looks/WallRender/Weathered")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("./assets/Render.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("Render", "mdl")
    _texture_input(sh, "diffuse", LOOKS.texset("painted_plaster_wall").asset("diff"), False)
    _texture_input(sh, "normal", LOOKS.texset("painted_plaster_wall").asset("nor_gl"), True)
    sh.CreateInput("ground", Sdf.ValueTypeNames.Float).Set(float(ch.ground))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    if not stage.GetPrimAtPath("/Forest/Looks/Galvanised"):
        _preview_material(stage, "/Forest/Looks/Galvanised", "metal_plate", (0.75, 0.76, 0.76), 0.45, "steel", tile=1.0)
    for name in ("Bronze", "Bark"):
        if not stage.GetPrimAtPath(f"/Forest/Looks/{name}"):
            _preview_material(stage, f"/Forest/Looks/{name}", None, (0.5, 0.4, 0.3), 0.6, "wood")


def _snow_caps(stage, site: Site) -> None:
    """Snow lying on things, as solid caps: along the ruin's wall tops and on its chimney, on each fence
    post, and along both edges of the footbridge's deck (its middle trodden clear)."""
    rng = np.random.default_rng(site.options.seed + 503)
    caps = features.Boxes(2.6)
    ruin = site.ruin
    if ruin is not None:
        for wall in ruin.walls:
            a, b, h = np.asarray(wall["a"]), np.asarray(wall["b"]), wall["heights"]
            u = (b - a) / np.linalg.norm(b - a)
            yaw = math.atan2(u[1], u[0])
            for k, hk in enumerate(h):
                if hk <= 0:
                    continue
                c = a + u * (k + 0.5) * features.COLUMN
                t = float(rng.uniform(0.07, 0.14))
                top = ruin.floor + hk
                caps.box(np.r_[c, top + t / 2], (features.COLUMN + 0.01, ruin.thick + 0.05, t), yaw)
                caps.box(np.r_[c, top + t + 0.02], (features.COLUMN + 0.01, ruin.thick * 0.6, 0.04), yaw)
        ch = ruin.chimney
        if ch:
            caps.box(np.r_[ch["centre"], ruin.floor + ch["height"] + 0.78], (ch["along"] * 0.8, ch["across"] * 0.92, 0.1),
                     ch["yaw"])
    sv = site.survey
    if sv is not None:
        for post in sv.posts:
            if post is None:
                continue
            x, y, z, h, lean, d = post
            up = features._lean(post)
            top = np.array([x, y, z]) + up / np.linalg.norm(up) * h
            caps.box(top + [0, 0, 0.03], (0.13, 0.13, 0.06), rng.uniform(0, math.pi))
    st = site.stream
    if st is not None and st.bridge_at >= 0:
        a, b = st.bridge
        u = (b - a) / np.linalg.norm(b - a)
        side = np.array([-u[1], u[0]])
        yaw = math.atan2(u[1], u[0])
        length = float(np.linalg.norm(b - a))
        for sgn in (-1, 1):
            c = (a + b) / 2 + side * sgn * (st.bridge_width / 2 - 0.15)
            caps.box(np.r_[c, st.deck + 0.05], (length, 0.28, 0.06), yaw)
    made = caps.arrays()
    if made is not None:
        pts, counts, idx, uv = made
        _bind(_mesh(stage, "/Forest/Features/SnowCaps", pts, counts, idx, st=uv).GetPrim(),
              UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/SnowCap")))


def _winter_features(stage, site: Site) -> None:
    """Snow on the ruin's stones, the timber and the bridge's deck; the stream frozen over."""
    if HANDOFF is not None:
        # Blender builds the snow up on things itself: here only the drifts' material, and the ice.
        _preview_material(stage, "/Forest/Looks/SnowDrift", "snow_02", (1, 1, 1), 0.92, "snow", tile=1.0)
        _ice(stage)
        return
    leaves = _foliage()[2]
    for path in ("/Forest/Looks/Stonework", "/Forest/Looks/Timber"):
        mat = UsdShade.Material(stage.GetPrimAtPath(path))
        if mat:
            snow.cover(stage, [mat], "./assets/Snowy.mdl", False, leaves)
    planks = UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/Planks"))
    if planks:
        snow.write(stage, planks, "./assets/Snowy.mdl", {
            "diffuse_texture": Sdf.AssetPath(LOOKS.texset("weathered_planks").asset("diff")),
            "diffuse_tint": (0.9, 0.88, 0.85)}, False, False)
    _snow_caps(stage, site)
    _ice(stage)


def _ice(stage) -> None:
    water = UsdShade.Material(stage.GetPrimAtPath("/Forest/Looks/StreamWater"))
    if water:
        sh = UsdShade.Shader.Define(stage, "/Forest/Looks/StreamWater/Ice")
        sh.SetSourceAsset(Sdf.AssetPath("./assets/StreamIce.mdl"), "mdl")
        sh.SetSourceAssetSubIdentifier("StreamIce", "mdl")
        _texture_input(sh, "snow_diffuse", LOOKS.texset("snow_02").asset("diff"), False)
        _texture_input(sh, "snow_height", LOOKS.texset("snow_02").asset("disp"), True)
        water.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
        _tag(water.GetPrim(), "ice")


# --------------------------------------------------------------------------- light through the canopy


def _shafts(stage, found: list, sun: np.ndarray, season: str, eyes: list) -> int:
    """Drawn shafts of sunlight through gaps in the canopy (`light`), as well as the haze's own (off by
    default: the haze in RENDER_SETTINGS does it better): glowing planes, partly there,
    which cast no shadow and are not seen by secondary rays. In `/Forest/Atmosphere`, so a lidar
    run can hide them. None passes close by a camera."""
    found = light.clear_of(found, sun, eyes)
    made = light.planes(found, sun)
    if made is None:
        return 0
    pts, counts, idx, st, bright = made
    mesh = _mesh(stage, "/Forest/Atmosphere/LightShafts", pts, counts, idx, st=st)
    mesh.CreateDoubleSidedAttr(True)
    prim = mesh.GetPrim()
    pv = UsdGeom.PrimvarsAPI(prim)
    pv.CreatePrimvar("shaft_brightness", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex).Set(
        Vt.FloatArray.FromNumpy(bright.astype(np.float32)))
    for name in ("doNotCastShadows", "invisibleToSecondaryRays"):
        pv.CreatePrimvar(name, Sdf.ValueTypeNames.Bool).Set(True)
    prim.SetDocumentation(f"{len(found)} shafts of sunlight through the canopy, for the eye only: hide "
                          "/Forest/Atmosphere for lidar and for semantic ground truth.")
    mat = UsdShade.Material.Define(stage, "/Forest/Looks/LightShaft")
    sh = UsdShade.Shader.Define(stage, "/Forest/Looks/LightShaft/Shader")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath("./assets/LightShaft.mdl"), "mdl")
    sh.SetSourceAssetSubIdentifier("LightShaft", "mdl")
    sh.CreateInput("intensity", Sdf.ValueTypeNames.Float).Set(SHAFT_NITS[season])
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.CreateOutput("out", Sdf.ValueTypeNames.Token))
    _tag(mat.GetPrim(), "none")
    _bind(prim, mat)
    return len(found)


# --------------------------------------------------------------------------- cameras


def sun_direction(season: str) -> np.ndarray:
    """Towards the sun, in the stage (Z up, north +Y as simtools.weather sets the sky): from the
    season's date and hour."""
    date, hour = SEASON[season][0], SEASON[season][1]
    if str(SIMTOOLS) not in sys.path:
        sys.path.insert(0, str(SIMTOOLS))
    try:
        from simtools import weather  # noqa: PLC0415

        found = weather.sun(LATITUDE, hour, date)
        el, az = math.radians(found["Elevation"]), math.radians(found["Azimuth"])
    except ImportError:
        el, az = math.radians(40), math.radians(60)
    # As the sky's sun ends up on the stage: azimuth from +X, anticlockwise.
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def cameras(site: Site, sun: np.ndarray | None = None, shafts: list | None = None
            ) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Views of the site: (eye, target, focal length mm on a 36 mm film). Two look towards the sun
    through the leaves, which glow with it behind them; one of them from where the route sees most
    shafts of light ahead."""
    route = site.route
    if len(route) < 2:
        route = np.array([[0.0, -10.0], [0.0, 10.0]])
    dense = _resample(route, 0.5)
    start = dense[0]
    # Into the forest: square to the tree line where the route sets off.
    into = layout._gradient(site, start)
    across = np.array([into[1], -into[0]])

    def eye_at(p, height):
        return np.array([p[0], p[1], float(site.height(*p)) + height])

    views = {}
    # From out over the opening, 45 degrees off the line into the forest: the sun is behind the trees,
    # and looking straight at it through the haze would see only glare.
    back = start - 30 * into - 30 * across
    views["overview"] = (eye_at(back, 20), eye_at(start + 12 * into, 3), 24.0)
    stand = _open_meadow(site, start - 14 * into + 6 * across, room=1.5, out=-8)
    views["tree_line"] = (eye_at(stand, 1.7), eye_at(start + 10 * into - 4 * across, 5.0), 24.0)
    # Low in the meadow, looking along it: the grass and flowers close up.
    low = _open_meadow(site, start - 9 * into - 5 * across)
    views["meadow"] = (eye_at(low, 1.1), eye_at(low + 10 * across + 2 * into, 0.3), 28.0)
    # Where the route goes in through the tree line, looking along it.
    k = int(np.argmax(site.inside(dense[:, 0], dense[:, 1]) > -1.5))
    views["way_in"] = (eye_at(dense[k], 1.7), eye_at(dense[min(len(dense) - 1, k + 16)], 1.6), 20.0)
    mid = dense[len(dense) // 2]
    nxt = dense[min(len(dense) - 1, len(dense) // 2 + 12)]
    views["in_forest"] = (eye_at(mid, 1.65), eye_at(nxt, 1.5), 18.0)
    deep = dense[int(len(dense) * 0.8)]
    sun = np.array([0.3, 0.5, 0.8]) if sun is None else sun
    up_eye = eye_at(deep, 1.6)
    # Up into the canopy, a little off the sun so it is behind leaves, not in the middle of the view.
    # Mostly straight up, leaning towards the sun: leaves overhead lit through from behind.
    toward = np.array([sun[0] * 0.6, sun[1] * 0.6, 1.0])
    views["canopy"] = (up_eye, up_eye + 12 * toward / np.linalg.norm(toward), 14.0)
    # At eye height under the trees, facing the sun: the light through the leaves overhead and ahead.
    flat = np.array([sun[0], sun[1]]) / max(np.hypot(sun[0], sun[1]), 1e-6)
    at = dense[int(len(dense) * 0.4)]
    if shafts:
        xy = np.array([[sh.x, sh.y] for sh in shafts])

        def seen(p):
            d = xy - p
            dist = np.linalg.norm(d, axis=1)
            ahead = (d @ flat) / np.maximum(dist, 1e-6)
            return int(np.sum((dist > 5) & (dist < 25) & (ahead > 0.8)))

        # A tree's reach: its crown where that comes down into the view, else what it has at walking height.
        trunks = np.array([[t.x, t.y, max(t.walk, 0.7 * t.crown)] for t in site.trees if t.height > 2.5])

        def blocked(p):
            # How much stands in the first 12 m of the view, the nearest counting most.
            d = trunks[:, :2] - p
            along = d @ flat
            off = np.abs(d @ np.array([-flat[1], flat[0]]))
            hit = (along > -0.5) & (along < 12.0) & (off < trunks[:, 2] + 0.6)
            return float(np.sum((12.0 - along[hit]) / 12.0))

        o = site.options

        def room_ahead(p):  # the site, not the trees round it, in front
            q = p + 20 * flat
            return abs(q[0]) < o.width / 2 and abs(q[1]) < o.depth / 2

        candidates = [q for q in dense[len(dense) // 5:] if room_ahead(q)] or list(dense)
        at = max(candidates, key=lambda q: 0.25 * seen(q) - blocked(q))
    eye = eye_at(at, 1.65)
    views["against_sun"] = (eye, eye + np.array([*(10 * flat), 10 * min(max(math.tan(math.asin(sun[2])) * 0.4, 0.2), 0.4)]), 18.0)
    looking_back = dense[int(len(dense) * 0.6)]
    views["back_out"] = (eye_at(looking_back, 1.65), eye_at(start - 10 * into, 2.5), 20.0)
    # Down at the floor near a log, if there is one near the route.
    if site.logs:
        p = np.array(min(site.logs, key=lambda lg: np.linalg.norm(np.array(lg.a) - mid)).a)
        views["floor"] = (eye_at(p - 2.5 * into + 1.0 * across, 1.7), eye_at(p, 0.1), 24.0)
    # The things to survey, each from a clear spot.
    st = site.stream
    if st is not None and st.bridge_at >= 0:
        b = st.bridge_at
        mid = st.centre[b]
        # From the footbridge, looking down along the water as it runs out of the trees.
        down = st.centre[min(len(st.centre) - 1, b + 22)]
        views["stream"] = (np.array([*mid, st.deck + 1.6]), np.array([*down, float(st.surface[min(len(st.centre) - 1, b + 22)])]), 20.0)
    if site.ruin is not None:
        c = np.array(site.ruin.centre)
        views["ruin"] = (eye_at(_clear_spot(site, c, -flat, 10.0), 1.7), eye_at(c, 1.4), 22.0)
    sv = site.survey
    if sv is not None and sv.trig is not None:
        c = np.array(sv.trig[:2])
        at = _open_meadow(site, c - 4.5 * into + 2 * across, room=1.0, out=-6)
        views["trig"] = (eye_at(at, 2.3), np.array([*c, sv.trig[2] + 1.2]), 24.0)
    # What a surveyor measures, each seen as they would come to it.
    tk = site.track
    if tk is not None:
        intos = site.inside(tk.centre[:, 0], tk.centre[:, 1])
        k = int(np.argmin(np.abs(intos + 26)))
        ahead = min(len(tk.centre) - 1, k + 22)
        views["track"] = (np.array([*tk.centre[k], tk.level[k] + 1.65]), np.array([*tk.centre[ahead], tk.level[ahead] - 0.2]), 22.0)
        c = tk.culvert
        if c:
            along = np.asarray(c["along"])
            out = np.asarray(c["centre"]) + along * (c["length"] / 2 + 6.0)
            side = np.array([-along[1], along[0]])
            eye = out + side * 1.2
            views["culvert"] = (np.array([*eye, c["surface"] + 1.3]),
                                np.array([*(np.asarray(c["centre"]) + along * c["length"] / 2), c["invert"] + 0.4]), 24.0)
    sp = site.stockpile
    if sp is not None:
        mid = (sp.a + sp.b) / 2
        to = mid - tk.centre[int(np.argmin(np.linalg.norm(tk.centre - mid, axis=1)))] if tk is not None else np.array([0, 1.0])
        to /= max(np.linalg.norm(to), 1e-6)
        eye = mid - to * (sp.half + 9.0)
        views["stockpile"] = (eye_at(eye, 1.7), eye_at(mid, 1.2), 24.0)
    pl = site.power
    if pl is not None:
        tops = pl.tops()
        k = len(tops) // 2
        base = np.array(pl.poles[k][:2])
        u = np.array([math.cos(pl.heading), math.sin(pl.heading)])
        v = np.array([-u[1], u[0]])
        eye = base - v * 6.0 + u * 5.0  # beside a pole, looking up at its crossarm and on along the wires
        views["powerline"] = (eye_at(eye, 1.6), tops[k] - [0, 0, 0.8], 20.0)
    pt = site.plot
    if pt is not None:
        # Close to the biggest tagged tree, looking at its tag and paint ring, the centre peg beyond.
        big = max(pt.trees, key=lambda kt: site.trees[kt[0]].dbh)
        t = site.trees[big[0]]
        to = pt.centre - np.array([t.x, t.y])
        to /= max(np.linalg.norm(to), 1e-6)
        eye = np.array([t.x, t.y]) + to * 3.2 + np.array([-to[1], to[0]]) * 1.2
        views["plot"] = (eye_at(eye, 1.6), np.array([t.x, t.y, float(site.height(t.x, t.y)) + 1.4]), 24.0)
    ch = site.church
    if ch is not None:
        G = ch.ground

        def at(x, y, z):
            q = ch.world(x, y)
            return np.array([float(q[0]), float(q[1]), float(G + z)])

        views["church"] = (_clear_view(site, (-6.0, -1.0, 5.0), range(195, 250, 5)), at(-6.0, -1.0, 5.0), 22.0)
        views["church_south"] = (_clear_view(site, (0.0, -4.0, 4.5), range(262, 320, 5)), at(0.0, -4.0, 4.5), 22.0)
        views["nave"] = (at(-8.0, 0.0, 1.8), at(8.5, 0.0, 3.0), 18.0)
        views["church_door"] = (at(7.4, 1.5, 2.3), at(-9.0, -1.0, 1.5), 18.0)
        views["window"] = (at(3.5, -1.2, 1.6), at(8.8, 0.0, 4.2), 24.0)
        views["aisle"] = (at(-8.0, -5.7, 1.7), at(6.5, -5.4, 1.8), 18.0)
        views["painting"] = (at(-1.9, 1.3, 1.7), at(-1.0, 4.2, 2.3), 24.0)  # the Ecce Homo, under its light
        views["robin"] = (at(-1.2, 0.8, 1.7), at(-2.3, -7.2, 2.3), 24.0)  # across the arcade to the robin
        views["cloister"] = (at(-7.6, 5.2, 1.6), at(-7.6, 15.5, 1.5), 18.0)
        views["courtyard"] = (at(-5.2, 7.4, 1.6), at(1.2, 12.5, 2.2), 18.0)
        views["tower_stair"] = (at(ch.TOWER[0] + 0.2, ch.TOWER[1], 0.6), at(ch.TOWER[0], ch.TOWER[1], 8.5), 14.0)
    c = np.array([0.0, 0.0])
    views["aerial"] = (eye_at(c, 120.0) + np.array([0, -0.01, 0]), eye_at(c, 0.0), 24.0)
    ad = site.adit
    if ad is not None:  # from the cutting; from inside looking back at the daylight; on round the bend
        u, v = ad.axes()
        s_, fl = ad.along(), ad.floor_at()

        def in_adit(at, up):
            k = int(np.argmin(np.abs(s_ - at)))
            return np.array([*ad.centre[k], fl[k] + up])

        eye = ad.portal - u * 11.0 + v * 1.2
        views["adit"] = (np.array([*eye, float(site.height(*eye)) + 1.7]), np.array([*ad.portal, ad.floor + 1.5]), 22.0)
        views["adit_inside"] = (in_adit(7.0, 1.6), np.array([*ad.portal, ad.floor + 1.3]), 18.0)
        views["adit_deep"] = (in_adit(9.5, 1.6), in_adit(20.0, 1.3), 16.0)
    hut = site.hut
    if hut is not None:  # from the opening, looking at its front and windows
        eye = hut.to_world(-hut.side * 1.8, sitework.HUT_D / 2 + 6.0)  # on its path, at the opening's edge
        views["hut"] = (np.array([*eye, hut.ground + 1.6]), np.array([*hut.to_world(0.0, 0.0), hut.floor_z() + 1.3]), 22.0)
    sh = site.shed
    if sh is not None:  # from out in the open at a corner; under the roof by a column, across the pile
        eye = sh.to_world(-sitework.SHED_L / 2 - 5.5, -sitework.SHED_D / 2 - 5.5)  # in the apron kept clear of plants
        views["shed"] = (np.array([*eye, sh.ground + 1.8]), np.array([*sh.to_world(2.0, 0.0), sh.ground + 4.0]), 14.0)
        eye = sh.to_world(sitework.SHED_L / 2 - 2.0, sitework.SHED_D / 2 - 1.0)
        views["shed_under"] = (np.array([*eye, sh.ground + 1.7]), np.array([*sh.to_world(-6.0, -3.0), sh.ground + 3.0]), 18.0)
    return views


def _clear_spot(site: Site, target: np.ndarray, toward: np.ndarray, dist: float) -> np.ndarray:
    """A point `dist` m from `target`, as near the `toward` side as can be had with no trunk, wall or
    water in the way (looking at the target from it)."""
    toward = toward / max(np.linalg.norm(toward), 1e-6)
    base = math.atan2(toward[1], toward[0])
    things = [(np.array([t.x, t.y]), max(t.walk, 0.3) + 0.3) for t in site.trees if t.height > 1.0]
    best, worst = None, np.inf
    for k in range(25):
        a = base + (k + 1) // 2 * (1 if k % 2 else -1) * math.radians(12)
        p = target + dist * np.array([math.cos(a), math.sin(a)])
        hit = sum(1.0 for q, r in things if layout._seg_dist(q, p, target + (p - target) * 0.25) < r)
        hit += sum(5.0 for a2, b2, r, _ in site.barriers if layout._seg_dist(p, a2, b2) < r + 0.5)
        if hit == 0:
            return p
        if hit < worst:
            best, worst = p, hit
    return best


def _clear_view(site: Site, target_local, bearings, dist: float = 21.0) -> np.ndarray:
    """A place in the chapel's clearing to see it from: `dist` from the middle of its footprint, at the first
    of these bearings (degrees, in its frame) with no tree and nothing of it in the way."""
    ch = site.church
    mid = np.array([-1.75, 4.35])
    target = np.r_[ch.world(*target_local[:2]), ch.ground + target_local[2]]
    trunks = np.array([[t.x, t.y, max(t.walk, 0.6 * t.crown) + 0.4] for t in site.trees if t.height > 2.0])
    best, worst = None, np.inf
    for b in bearings:
        for d in (dist, dist - 2.5, dist + 2.0):
            a = math.radians(b)
            q = ch.world(*(mid + d * np.array([math.cos(a), math.sin(a)])))
            seg = np.linspace(0, 0.8, 9)
            pts = q[None] + seg[:, None] * (target[:2] - q)[None]
            dmin = np.min(np.linalg.norm(trunks[None, :, :2] - pts[:, None], axis=2) - trunks[None, :, 2])
            if ch.clearance(q) < 3:
                continue
            if dmin > 0:
                return np.r_[q, float(site.height(*q)) + 1.7]
            if -dmin < worst:
                best, worst = q, -dmin
    q = best if best is not None else ch.world(*(mid + dist * np.array([0.0, -1.0])))
    return np.r_[q, float(site.height(*q)) + 1.7]


def _open_meadow(site: Site, near: np.ndarray, room: float = 2.5, out: float = -10) -> np.ndarray:
    """The point of the opening nearest `near` with no clump of tall grass or flowers within `room` m,
    and well out from the trees."""
    o = site.options
    cell = 0.5
    xs = np.arange(-o.width / 2, o.width / 2, cell) + cell / 2
    ys = np.arange(-o.depth / 2, o.depth / 2, cell) + cell / 2
    gx, gy = np.meshgrid(xs, ys)
    taken = np.zeros(gx.shape, bool)
    xy = site.clumps.xy
    if len(xy):
        i = ((xy[:, 0] - xs[0]) / cell).round().astype(int)
        j = ((xy[:, 1] - ys[0]) / cell).round().astype(int)
        ok = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys))
        taken[j[ok], i[ok]] = True
    r = int(math.ceil(room / cell))
    grown = taken.copy()
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di * di + dj * dj <= r * r:
                grown |= np.roll(np.roll(taken, dj, 0), di, 1)
    for t in site.trees:  # and clear of the young trees out in the open
        grown |= np.hypot(gx - t.x, gy - t.y) < t.crown + 1.0
    flat_grid = np.c_[gx.ravel(), gy.ravel()]
    for a2, b2, r, _ in site.barriers:  # and off the fence, out of the stream
        grown |= (layout._seg_dist_many(flat_grid, a2, b2) < r + 1.0).reshape(gx.shape)
    free = ~grown & (site.inside(gx, gy) < out)  # out of the trees' shadow
    if not free.any():
        return near
    d = np.where(free, np.hypot(gx - near[0], gy - near[1]), np.inf)
    j, i = np.unravel_index(int(np.argmin(d)), d.shape)
    return np.array([gx[j, i], gy[j, i]])


def _resample(route: np.ndarray, step: float) -> np.ndarray:
    return geom2d.resample(route[:, :2], step, keep_end=False)


#: Preview exposure (film ISO) for views of the open and views under the trees, by season.
OPEN_ISO = {"summer": 70.0, "autumn": 110.0, "winter": 35.0}
UNDER_ISO = {"summer": 520.0, "autumn": 540.0, "winter": 200.0}
#: Views the preview path traces: inside the church, lit by its windows and flames alone.
PATH_TRACED = ("nave", "church_door", "window", "aisle", "cloister", "tower_stair", "painting", "robin",
               "adit_inside", "adit_deep")
UNDER_VIEWS = ("in_forest", "canopy", "back_out", "floor", "against_sun", "ruin", "plot", "stockpile", "adit")


def _camera(stage, name: str, eye, target, focal: float, season: str, site: Site | None = None) -> None:
    iso = UNDER_ISO[season] if name in UNDER_VIEWS else OPEN_ISO[season]
    if site is not None and name in UNDER_VIEWS and float(site.inside(eye[0], eye[1])) < 2.0:
        iso = OPEN_ISO[season]  # an under-the-trees view that stands out in the open (a clearing's route)
    if name in PATH_TRACED:
        # Inside, lit by its windows' daylight: about the exposure under the trees (the window view, which
        # looked right at 1.2, sets it); the tower's stair is lit by lanterns alone.
        # The adit's are lit by its bulbs: looking back out at the daylight, and round the bend by them alone.
        iso = UNDER_ISO[season] * {"aisle": 1.4, "tower_stair": 5.0, "cloister": 0.8, "adit_inside": 3.0,
                                   "adit_deep": 9.0}.get(name, 1.2)
    if name in ("way_in", "stream", "shed_under", "hut"):
        iso = (OPEN_ISO[season] * UNDER_ISO[season]) ** 0.5
    # Exposure on the camera itself, as RTX reads it (Isaac Sim and ovrtx alike): ISO, 1/50 s, f/5.
    eu.look_at(stage, f"/Forest/Cameras/{name}", eye, target, focal=focal, aperture=36.0, aspect=36.0 / 20.25,
               iso=iso, path_traced=name in PATH_TRACED, settings=INSIDE_SETTINGS if name in PATH_TRACED else "")


# --------------------------------------------------------------------------- season and sky


def _foliage():
    if str(FOLIAGE) not in sys.path:
        sys.path.insert(0, str(FOLIAGE))
    os.environ.setdefault("SIM_DATA", str(sp.VEGETATION.parent))
    from grim.foliage.core import leaves, litter, season  # noqa: PLC0415

    # NVIDIA's fallen leaves beside its trees (joinpath with an absolute part takes it whole).
    litter.DEBRIS = (str(sp.VEGETATION / "Debris"),)
    return season, litter, leaves


def _season(stage, site: Site, made, protos: list[Sdf.Path], name: str) -> None:
    season, litter, leaves = _foliage()
    from grim.foliage.core import year  # noqa: PLC0415

    day = year.day_of(SEASON[name][0])
    changing = [(p, t) for p, t in made if t.kind.habit not in ("conifer", "shrub")]
    t0 = time.time()
    groups = [
        ([p for p, t in changing if t.role != "backdrop"], LITTER[name]),
        ([p for p, t in changing if t.role == "backdrop"], 0.0),
    ]
    prepared = []
    for paths, amount in groups:
        if paths:
            prepared += season.apply(stage, paths, day=day, latitude=LATITUDE, land=False, litter=amount,
                                     variation=0.6)
    # Where the fallen leaves land: on the ground as planned (no rays needed).
    landed = 0
    for tree in prepared:
        if tree.unlanded:
            starts = litter.starts(tree, tree.seed)
            if starts is None:
                continue
            heights = site.height(starts[:, 0], starts[:, 1])
            normals = site.normal(starts[:, 0], starts[:, 1])
            season.landed(tree, heights, normals)
            landed += len(starts)
    if prepared:
        season.step(prepared, day)
        _translucent_tints(stage, season, leaves, year, prepared, day)
    # Grasses and ferns through the year too (prototypes of the instancers).
    if protos:
        try:
            season.apply(stage, protos, day=day, latitude=LATITUDE, land=False, litter=0.0, variation=0.3)
        except Exception as e:  # noqa: BLE001
            log(f"grass season skipped: {e}")
    log(f"season: {name}, {year.named(day, LATITUDE)}: {len(changing)} trees, {landed:,} fallen leaves "
        f"({time.time() - t0:.0f} s)")


def _translucent_tints(stage, season, leaves, year, prepared, day: float) -> None:
    """Colour translucent leaves for the day in each kind's class.

    grim.foliage.core tints a translucent leaf on the tree itself, which USD does not allow
    inside an instance; the class every tree of a kind inherits reaches inside, so the same
    tint (season._show_translucent's) is written there.
    """
    done = set()
    for tree in prepared:
        kind = tree.kind
        if kind.path in done or not kind.leaves:
            continue
        done.add(kind.path)
        after = (year.after_midsummer(day, tree.latitude) - kind.late) % year.YEAR
        for leaf in kind.leaves:
            drained, tint = season._colour(kind, leaf, after)
            mean = np.array(leaf.mean)
            alone = tint * (mean + (year.luma(mean) - mean) * drained) / np.maximum(mean, 1e-3)
            weighted = leaf.base / leaves.REFLECTED * np.clip(alone, 0.02, 12.0)
            at = kind.path.AppendPath(leaf.inside).GetParentPath().AppendChild(leaves.SHADER)
            stage.OverridePrim(at).CreateAttribute(season.TINT, Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*weighted.tolist()))


def _sky(stage, folder: Path, name: str) -> None:
    if str(SIMTOOLS) not in sys.path:
        sys.path.insert(0, str(SIMTOOLS))
    try:
        from simtools import weather  # noqa: PLC0415
    except ImportError:
        log("no simtools: no sky (set SIMTOOLS)")
        return
    date, hour, sky, clouds, haze, _ = SEASON[name]
    weather.asset(folder)
    said = weather.apply(stage, weather.Weather(sky=sky, time=hour, date=date, latitude=LATITUDE,
                                                longitude=LONGITUDE, clouds=clouds, haze=haze),
                         asset_usd=f"./{weather.ASSET}")
    log(f"sky: {said}")


# --------------------------------------------------------------------------- the whole


def build(o: layout.Options, folder: Path) -> Path:
    t0 = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "assets").mkdir(exist_ok=True)
    site = layout.plan(o)
    for line in site.notes:
        log(line)
    log(f"planned ({time.time() - t0:.0f} s)")
    rng = np.random.default_rng(o.seed + 7)

    # What the layers read: the ground's material and scans, the site map.
    for mdl in ("ForestGround.mdl", "LightShaft.mdl", "Snowy.mdl", "StreamIce.mdl", "TrackSurface.mdl", "StainedGlass.mdl", "Flame.mdl", "Render.mdl", "Brick.mdl", "Stone.mdl"):
        shutil.copy(HERE / "assets" / mdl, folder / "assets" / mdl)
    rgba, origin, size, depth = site_map(site, o.season)
    if depth is not None:  # the snow's depth over the bare ground, for a snow survey to be checked against
        np.savez_compressed(folder / "snow_depth.npz", depth=depth.astype(np.float32), origin=np.asarray(origin),
                            cell=MAP_CELL)  # fmt: skip
        site.snow = {"wind_from_deg": o.wind, "file": "snow_depth.npz", "cell_m": MAP_CELL,
                     "origin": [round(float(v), 3) for v in origin], "mean_m": round(float(depth.mean()), 3),
                     "max_m": round(float(depth.max()), 3), "p99_m": round(float(np.percentile(depth, 99)), 3)}
    Image.fromarray((np.clip(rgba[::-1], 0, 1) * 255).astype(np.uint8), "RGBA").save(folder / "assets/site_map.png")
    beyond = (255 * (o.opening == "clearing"), 255 * (o.season == "winter"), 128, 110)
    Image.new("RGBA", (4, 4), beyond).save(folder / "assets/plain_map.png")

    # The forest itself.
    stage, root = eu.new_stage(folder / "forest.usdc", "/Forest", kind="assembly")
    layer = stage.GetRootLayer()
    global HANDOFF, LOOKS
    # Texture sets are linked into textures/ from the shared store as materials name them.
    LOOKS = Looks(stage, "/Forest/Looks", out_dir=folder)
    HANDOFF = blender.Handoff() if blender.available() else None
    _ground(stage, site, o.season, rgba, origin, size, depth)
    made = _trees(stage, site, folder)
    protos = []
    winter = o.season == "winter"
    n_grass = len(site.grass.xy)
    keep_grass = rng.random(n_grass) < (0.05 if winter else 1.0)
    lift = None
    if depth is not None:
        def lift(xy, depth=depth, origin=origin):
            i = np.clip(((xy[:, 0] - origin[0]) / MAP_CELL).astype(int), 0, depth.shape[1] - 1)
            j = np.clip(((xy[:, 1] - origin[1]) / MAP_CELL).astype(int), 0, depth.shape[0] - 1)
            return depth[j, i]
    _tufts(stage, site, "/Forest/Opening/Grass", site.grass, keep_grass, o, folder, lift)
    keep_clumps = rng.random(len(site.clumps.xy)) < (0.0 if winter else 1.0)  # green on snow looks wrong
    if winter or o.season == "autumn":
        lupin = [k for k, kind in enumerate(site.clumps.kinds) if kind.habit == "flower"]
        keep_clumps &= ~np.isin(site.clumps.index, lupin)
    clumps = site.clumps
    if o.season == "summer":
        tall = np.array([kind.habit != "flower" for kind in clumps.kinds])[clumps.index] if len(clumps.xy) else []
        clumps = dataclasses.replace(clumps, size=np.where(tall, clumps.size * SUMMER_CLUMPS, clumps.size))
    protos += _scatter(stage, "/Forest/Opening/Clumps", clumps, keep_clumps)
    if not winter:
        protos += _scatter(stage, "/Forest/Floor/Ferns", site.ferns)
    keep_floor = rng.random(len(site.floor_grass.xy)) < (0.05 if winter else 1.0)
    _tufts(stage, site, "/Forest/Floor/Grass", site.floor_grass, keep_floor, o, folder, lift)
    _deadwood(stage, site, o.season, rng)
    _rocks(stage, site, o.season, folder)
    _features(stage, site, o.season)
    sun = sun_direction(o.season)
    # Where the sun gets through the canopy: for a camera to look at, and drawn shafts if asked for.
    gaps, _ = light.shafts(site, sun, o.season)
    views = cameras(site, sun, gaps)
    if o.shafts > 0:
        drawn = gaps[:max(1, int(len(gaps) * o.shafts))]
        log(f"{_shafts(stage, drawn, sun, o.season, [e for e, _, _ in views.values()])} light shafts drawn")
    for name, (eye, target, focal) in views.items():
        _camera(stage, name, eye, target, focal, o.season, site)
    eu.custom(root, "forest:season", o.season)
    eu.custom(root, "forest:route", np.c_[site.route, site.height(site.route[:, 0], site.route[:, 1])])
    layer.Save()
    log(f"forest written ({time.time() - t0:.0f} s)")
    layers = ["./season.usdc", "./sky.usda", "./forest.usdc"]
    if HANDOFF is not None:
        HANDOFF.known_materials = {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdShade.Material)}
        HANDOFF.run(folder, o.season, o.seed)
        site.measured = HANDOFF.measured
        layers.append("./features.usdc")
        HANDOFF = None

    # The season and the sky, each in a layer of its own over it.
    eu.new_layer(folder / "season.usdc").Save()
    eu.new_layer(folder / "sky.usda").Save()
    main = folder / f"{folder.name}.usda"  # the file to open, named as its folder
    top = eu.layer_stack(main, layers, default_prim="Forest", mpu=1.0, up="Z",
                         custom={"renderSettings": {k: (v[o.season] if isinstance(v, dict) else v)
                                                    for k, v in RENDER_SETTINGS.items()}},
                         doc=f"A forest edge in {o.season} ({o.forest}, opening: {o.opening}, seed {o.seed}), "
                             "written by forestgen. Open or sublayer this file; do not reference it.")
    whole = Usd.Stage.Open(top)
    whole.SetEditTarget(Usd.EditTarget(Sdf.Layer.Find(str(folder / "season.usdc"))))
    _season(whole, site, made, protos, o.season)
    whole.SetEditTarget(Usd.EditTarget(Sdf.Layer.Find(str(folder / "sky.usda"))))
    _sky(whole, folder, o.season)
    for f in ("season.usdc", "sky.usda", main.name):
        Sdf.Layer.Find(str(folder / f)).Save()
    gnss.gnss_layer(folder)

    plan.draw(site, folder / "plan.png", {k: (e, t) for k, (e, t, _) in views.items()})
    plan.write(site, folder, {k: (e, t) for k, (e, t, _) in views.items()})
    # What lidar sees each material as and each object's class (envirogen.tagging, as its builds do).
    from envirogen.tagging import tag

    said = tag(main)
    log(f"tagged: {sum(said['tagged'].values())} materials ({said['decided']} decided, {said['kept']} kept), "
        f"{sum(said['classes'].values())} objects labelled; untagged {dict(said['unknown']) or 'none'}")  # fmt: skip
    log(f"built {main} ({time.time() - t0:.0f} s)")
    return main
