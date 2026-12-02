"""The site drawn from above (`plan.png`) and written down (`plan.json`, `trees.csv`).

The drawing: the ground shaded by height with 1 m contours, the opening pale, each
tree's crown as a ring and its trunk as a dot (coloured by where it stands: canopy,
tree line, understorey, out in the open, round the site), logs, stumps, boulders,
the surveyor's route and the cameras.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from envirogen.export import strider
from PIL import Image, ImageDraw

from . import features, sitework
from .layout import Site

ROLE_COLOURS = {
    "interior": (34, 110, 50),
    "edge": (150, 120, 30),
    "under": (90, 170, 80),
    "meadow": (200, 160, 40),
    "backdrop": (80, 100, 80),
}
CONIFER = (20, 70, 60)


def draw(site: Site, file: Path, cameras: dict | None = None, px: float = 8.0) -> None:
    """`px` pixels to a metre."""
    x0, y0, x1, y1 = site.extent
    w, h = int((x1 - x0) * px), int((y1 - y0) * px)

    def at(x, y):
        return ((x - x0) * px, (y1 - y) * px)

    # Ground: shaded by height, the opening paler, contours every metre.
    ny, nx = site.heights.shape
    hts = site.heights[::-1]
    into = site.into[::-1]
    lo, hi = float(hts.min()), float(hts.max())
    t = (hts - lo) / max(hi - lo, 1e-6)
    forest = np.clip(into / 3 + 0.5, 0, 1)
    g = np.stack([
        (205 - 60 * forest) * (0.85 + 0.15 * t),
        (215 - 40 * forest) * (0.85 + 0.15 * t),
        (175 - 60 * forest) * (0.85 + 0.15 * t),
    ], -1)
    contour = np.abs(np.diff(np.floor(hts), axis=0, prepend=np.floor(hts[:1]))) + np.abs(
        np.diff(np.floor(hts), axis=1, prepend=np.floor(hts[:, :1])))
    g[contour > 0] *= 0.8
    img = Image.fromarray(g.astype(np.uint8)).resize((w, h), Image.BILINEAR)
    d = ImageDraw.Draw(img, "RGBA")
    o = site.options
    d.rectangle([at(-o.width / 2, o.depth / 2), at(o.width / 2, -o.depth / 2)], outline=(60, 60, 60), width=2)

    st = site.stream
    if st is not None:
        half = st.water_half()
        for k in range(len(st.centre) - 1):
            d.line([at(*st.centre[k]), at(*st.centre[k + 1])], fill=(60, 120, 200, 255),
                   width=max(2, int(2 * half[k] * px)))
        if st.bridge_at >= 0:
            d.line([at(*st.bridge[0]), at(*st.bridge[1])], fill=(120, 80, 40, 255), width=int(st.bridge_width * px))
    if site.ruin is not None:
        for a, b, r in features.ruin_barriers(site.ruin):
            d.line([at(*a), at(*b)], fill=(90, 90, 95, 255), width=max(2, int(2 * r * px)))
    sv = site.survey
    if sv is not None:
        for i, j in sv.spans:
            d.line([at(*sv.posts[i][:2]), at(*sv.posts[j][:2])], fill=(70, 50, 30, 255), width=1)
        for q in sv.posts:
            if q is not None:
                x, y = at(q[0], q[1])
                d.rectangle([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(70, 50, 30, 255))
        if site.trig is not None:
            for q in site.trig.refs:
                x, y = at(*q[:2])
                d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(0, 0, 0, 255))
        if sv.trig:
            x, y = at(*sv.trig[:2])
            d.polygon([(x, y - 9), (x - 8, y + 6), (x + 8, y + 6)], outline=(0, 0, 0, 255), width=2)
            d.text((x + 10, y - 6), "trig", fill=(0, 0, 0, 255))
        for x, y, _, name in sv.pegs:
            x, y = at(x, y)
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(240, 60, 160, 255))
            d.text((x + 6, y - 6), name, fill=(150, 20, 90, 255))
    tk = site.track
    if tk is not None:
        d.line([at(*q) for q in tk.centre], fill=(150, 140, 120, 255), width=int(2 * 1.6 * px))
        d.line([at(*q) for q in tk.centre], fill=(110, 100, 85, 255), width=1)
        c = tk.culvert
        if c:
            u = np.asarray(c["along"]) * c["length"] / 2
            d.line([at(*(c["centre"] - u)), at(*(c["centre"] + u))], fill=(80, 80, 80, 255), width=int(0.6 * px) + 2)
    sp = site.stockpile
    if sp is not None:
        d.line([at(*sp.a), at(*sp.b)], fill=(120, 110, 95, 255), width=int(2 * sp.half * px))
        d.text((at(*sp.b)[0] + 8, at(*sp.b)[1]), f"stockpile {sp.volume:.0f} m3", fill=(60, 50, 40, 255))
    pl = site.power
    if pl is not None:
        for k in range(len(pl.poles) - 1):
            for side in (-1, 1):
                w = pl.conductor(k, side, 8)
                d.line([at(*q[:2]) for q in w], fill=(40, 40, 40, 200), width=1)
        for k, q in enumerate(pl.poles):
            x, y = at(q[0], q[1])
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(90, 60, 30, 255))
            d.text((x + 5, y + 4), f"P{k + 1}", fill=(60, 40, 20, 255))
    if site.gate:
        g = site.gate
        d.line([at(*g["hinge"][:2]), at(*g["latch"][:2])], fill=(140, 140, 150, 255), width=3)
    for k, q in enumerate(site.targets):
        x, y = at(*q)
        d.rectangle([x - 4, y - 4, x + 4, y + 4], fill=(0, 0, 0, 255), outline=(255, 255, 255, 255))
        d.text((x + 6, y - 6), f"GCP{k + 1}", fill=(0, 0, 0, 255))
    ch = getattr(site, "church", None)
    if ch is not None:
        for a_, b_, r_ in ch.barriers():
            d.line([at(*a_), at(*b_)], fill=(150, 70, 50, 255), width=max(2, int(2 * r_ * px)))
        x, y = at(*ch.centre)
        d.text((x - 18, y - 6), "church", fill=(110, 40, 30, 255))
    ad = getattr(site, "adit", None)
    if ad is not None:  # its tunnel under the hill (dotted), the shaft, the spads; the cutting and rails
        pts = [at(*q) for q in ad.centre[::2]]
        for k in range(0, len(pts) - 1, 2):
            d.line([pts[k], pts[k + 1]], fill=(70, 50, 40, 255), width=max(2, int(1.0 * px)))
        u, _ = ad.axes()
        d.line([at(*(ad.portal - u * 14.5)), at(*ad.portal)], fill=(110, 80, 60, 255), width=2)
        x, y = at(*ad.shaft())
        d.rectangle([x - 5, y - 5, x + 5, y + 5], outline=(70, 50, 40, 255), width=2)
        for name, mx, my in ad.marks:
            x, y = at(mx, my)
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
        x, y = at(*ad.portal)
        d.text((x + 6, y - 6), "adit", fill=(70, 40, 25, 255))
    hut = getattr(site, "hut", None)
    if hut is not None:
        d.polygon([at(*q) for q in hut.corners()], fill=(150, 115, 80, 255), outline=(80, 55, 35, 255))
        x, y = at(*hut.centre)
        d.text((x + 10, y - 6), "hut", fill=(80, 55, 35, 255))
    sh = getattr(site, "shed", None)
    if sh is not None:  # its roof's outline, its columns, the pile's foot
        d.polygon([at(*q) for q in sh.corners()], outline=(120, 110, 100, 255))
        for a_, c_, _, _ in sh.columns:
            x, y = at(*sh.to_world(a_, c_))
            d.rectangle([x - 2, y - 2, x + 2, y + 2], fill=(90, 80, 70, 255))
        ys, xs = np.nonzero(sh.dirt_z > 0.3)  # the piles
        for j, i in zip(ys[::60], xs[::60]):
            d.point(at(sh.dirt_lo[0] + i * sitework.DIRT_CELL, sh.dirt_lo[1] + j * sitework.DIRT_CELL), fill=(150, 130, 100, 255))
        x, y = at(*sh.centre)
        d.text((x - 30, y - 6), f"ore shed {sh.pile_volume():.0f} m3", fill=(70, 60, 50, 255))
    pt = site.plot
    if pt is not None:
        x, y = at(*pt.centre)
        r = pt.radius * px
        d.ellipse([x - r, y - r, x + r, y + r], outline=(240, 60, 160, 255), width=2)
        d.text((x + r + 4, y), f"plot ({len(pt.trees)} trees)", fill=(150, 20, 90, 255))
    for s in site.ferns.xy[::3]:
        x, y = at(*s)
        d.point((x, y), fill=(60, 120, 60, 180))
    for lg in site.logs:
        d.line([at(*lg.a), at(*lg.b)], fill=(110, 75, 40, 255), width=max(2, int(2 * lg.radius * px)))
    for s in site.stumps:
        x, y = at(s.x, s.y)
        r = s.radius * px
        d.ellipse([x - r, y - r, x + r, y + r], fill=(140, 100, 60, 255))
    for r in site.rocks:
        x, y = at(r.x, r.y)
        rr = 0.13 * r.scale * px
        d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(130, 130, 130, 255))
    for tr in sorted(site.trees, key=lambda t: -t.height):
        x, y = at(tr.x, tr.y)
        col = CONIFER if tr.kind.habit == "conifer" and tr.role != "under" else ROLE_COLOURS[tr.role]
        rc = tr.crown * px
        d.ellipse([x - rc, y - rc, x + rc, y + rc], outline=col + (110,), width=1)
        rw = tr.walk * px
        d.ellipse([x - rw, y - rw, x + rw, y + rw], fill=col + (70,))
        rt = max(tr.dbh / 2 * px, 1.5)
        d.ellipse([x - rt, y - rt, x + rt, y + rt], fill=col + (255,))
    for way in site.paths:
        if len(way) > 1:
            d.line([at(*q) for q in way], fill=(220, 30, 120, 150), width=2)
    if len(site.route) > 1:
        d.line([at(*p) for p in site.route], fill=(220, 30, 120, 255), width=3)
        x, y = at(*site.route[0])
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(220, 30, 120, 255))
    for name, (eye, target) in (cameras or {}).items():
        x, y = at(eye[0], eye[1])
        tx, ty = at(target[0], target[1])
        ang = math.atan2(ty - y, tx - x)
        d.line([(x, y), (x + 18 * math.cos(ang), y + 18 * math.sin(ang))], fill=(0, 0, 200, 255), width=2)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(0, 0, 200, 255))
        d.text((x + 6, y + 4), name, fill=(0, 0, 120, 255))
    # A 10 m scale bar.
    d.rectangle([20, h - 30, 20 + 10 * px, h - 24], fill=(0, 0, 0, 255))
    d.text((20, h - 20), "10 m", fill=(0, 0, 0, 255))
    img.save(file)


def write(site: Site, folder: Path, cameras: dict) -> None:
    o = site.options
    rows = []
    for k, t in enumerate(site.trees):
        rows.append({
            "id": f"T{k:04d}", "species": t.kind.name, "role": t.role, "habit": t.kind.habit,
            "x": round(t.x, 3), "y": round(t.y, 3), "z": round(t.z, 3),
            "height": round(t.height, 2), "dbh": round(t.dbh, 3), "crown_radius": round(t.crown, 2),
            "scale": round(t.scale, 4), "turn": round(t.turn, 1), "walk_radius": round(t.walk, 2),
            "pruned_below": round(t.kind.prune * t.size, 2) if t.kind.prune else None,
        })
    with open(folder / "trees.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plan = {
        "options": vars(o),
        "extent": site.extent,
        "notes": site.notes,
        "trees": rows,
        "logs": [{"a": lg.a, "b": lg.b, "za": lg.za, "zb": lg.zb, "radius": lg.radius} for lg in site.logs],
        "stumps": [{"x": s.x, "y": s.y, "z": s.z, "radius": s.radius, "height": s.height} for s in site.stumps],
        "boulders": [{"x": r.x, "y": r.y, "z": r.z, "size": 0.26 * r.scale} for r in site.rocks],
        "route": [[round(float(x), 2), round(float(y), 2), round(float(site.height(x, y)), 2)] for x, y in site.route],
        "walkable": site.walkable,
        "paths": [[[round(float(x), 2), round(float(y), 2)] for x, y in way] for way in site.paths],
        "features": {**features.record(site.stream, site.ruin, site.survey),
                     **sitework.record(site, getattr(site, "measured", None))},
        "cameras": {k: {"eye": list(map(float, e)), "target": list(map(float, t))} for k, (e, t) in cameras.items()},
    }
    (folder / "plan.json").write_text(json.dumps(plan, indent=1))
    church = plan["features"].get("church") or {}
    env = environment(site, cameras)
    # strider's ready-made folder beside the scene (envirogen.export.strider): paths from there.
    env["gnss_layer"] = f"../{env['gnss_layer']}"
    env["zones"] = zones(church.get("rooms", {}), church.get("tower"),
                         [(r["x"], r["y"], r["crown_radius"], r["role"]) for r in rows], list(site.extent))
    for key in ("version", "scene", "up_axis", "meters_per_unit"):
        env.pop(key, None)
    strider.write_walks(folder / f"{folder.name}.usda", env)  # the file to open, named as its folder


#: Rooms of the chapel that are indoors: the "chapel" zone (the cloister and courtyard are open).
INDOORS = ("nave", "aisle", "porch", "sacristy")
#: How far past a forest tree's crown is still the forest, metres.
UNDER = 1.5


def zones(rooms: dict, tower: dict | None, trees: list[tuple[float, float, float, str]],
          extent: list[float] | None = None) -> list[dict]:
    """strider's zones for a build (scenery.Zone), in order: "chapel" (its indoor rooms, as
    `rooms` gives their corners, and its tower, `tower`'s centre and outer radius), then "forest"
    (within `UNDER` of the crown of any tree, (x, y, crown radius, role), not a lone meadow one),
    then "field": the rest of the build's `extent` (x0, y0, x1, y1)."""
    found = []
    indoor = [[[float(v) for v in p[:2]] for p in rooms[k]] for k in INDOORS if k in rooms]
    circles = []
    if tower:
        circles.append([float(tower["centre"][0]), float(tower["centre"][1]), float(tower["outer_radius_m"])])
    if indoor or circles:
        found.append({"name": "chapel", "polygons": indoor, "circles": circles})
    forest = [[round(x, 2), round(y, 2), round(r + UNDER, 2)] for x, y, r, role in trees if role != "meadow"]
    if forest:
        found.append({"name": "forest", "polygons": [], "circles": forest})
    if extent:
        x0, y0, x1, y1 = (float(v) for v in extent)
        found.append({"name": "field", "polygons": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], "circles": []})
    return found


def environment(site: Site, cameras: dict) -> dict:
    """strider's `walks.json` for the build (strider's scenery.environment): the scene, its bounds, a
    viewpoint for each camera, and a point of interest at each thing a surveyor comes to measure, so
    strider can bake a navmesh over the build and plan walks to them."""
    o = site.options
    x0, y0, x1, y1 = o.width / 2, o.depth / 2, 0, 0
    lo, hi = float(site.heights.min()) - 2, float(site.heights.max()) + 25
    pois = []

    def poi(name, xy, look=None, value=1.0, must=False):
        xy = [float(v) for v in xy[:2]]
        z = float(site.height(*xy))
        pois.append({"id": name, "kind": "look", "stand": [[*xy, z]], "path": [],
                     "look_at": [float(v) for v in look] if look is not None else None,
                     "value": value, "must": must, "stop": None})

    if site.trig is not None:
        m = site.trig.mark
        poi("trig", m[:2] + np.array([2.0, -2.0]), m, 2.0, True)
        for k, q in enumerate(site.trig.refs):
            poi(f"trig_RM{k + 1}", q[:2] + np.array([0.8, 0.0]), q)
    for k, q in enumerate(site.targets):
        poi(f"GCP{k + 1}", np.asarray(q) + np.array([1.0, 0.0]), [*q, float(site.height(*q))])
    if site.stockpile is not None:
        c = (site.stockpile.a + site.stockpile.b) / 2
        poi("stockpile", c + np.array([0.0, -(site.stockpile.half + 2.0)]), [*c, float(site.height(*c)) + 1.0], 1.5)
    if site.track is not None and site.track.culvert:
        c = site.track.culvert
        poi("culvert", np.asarray(c["centre"]), [*(np.asarray(c["centre"]) + np.asarray(c["along"]) * c["length"] / 2),
                                                 c["invert"]])  # on the road over it, looking at its outlet
    if site.plot is not None:
        poi("sample_plot", site.plot.centre, None, 1.5)
    if site.ruin is not None:
        poi("ruin", np.asarray(site.ruin.centre) + np.array([0.0, -6.0]), [*site.ruin.centre, site.ruin.floor + 1.5])
    ad = getattr(site, "adit", None)
    if ad is not None:  # its mouth, from the cutting (the tunnel is not in the walkable ground yet)
        u, _ = ad.axes()
        poi("adit", ad.portal - u * 3.0, [*ad.portal, ad.floor + 1.2], 2.0, True)
        for name, x, y in ad.control:  # where a traverse into it starts: GNSS in open sky
            poi(f"adit_{name}", np.array([x + 0.8, y]), [x, y, float(site.height(x, y))], 1.5, True)
        s_, fl = ad.along(), ad.floor_at()
        for name, x, y in ad.marks:  # in it, under each spad, looking up at it (no GNSS in there)
            k = int(np.argmin(np.hypot(ad.centre[:, 0] - x, ad.centre[:, 1] - y)))
            pois.append({"id": f"adit_{name}", "kind": "look", "stand": [[float(x), float(y), float(fl[k])]], "path": [],
                         "look_at": [float(x), float(y), float(fl[k]) + sitework.ADIT_H], "value": 1.5, "must": True,
                         "stop": None})
    hut = getattr(site, "hut", None)
    if hut is not None:  # at the forest's edge, from its path
        poi("hut", hut.to_world(0.0, sitework.HUT_D / 2 + 3.0), [*hut.centre, hut.floor_z() + 1.2], 1.5, False)
    sh = getattr(site, "shed", None)
    if sh is not None:  # the stockpile under the shed's roof, from its open side
        poi("ore_shed", sh.to_world(4.0, sitework.SHED_D / 2 + 4.0), [*sh.centre, sh.ground + 2.5], 2.0, True)
    ch = getattr(site, "church", None)
    if ch is not None:
        G = ch.ground
        for name, (x, y) in (("chapel_nave", (0.0, 0.0)), ("chapel_chancel", (7.0, 0.0)), ("chapel_aisle", (-2.0, -5.7)),
                             ("cloister", (-2.0, 5.4)), ("courtyard", (-4.5, 8.5)), ("tower_foot", (ch.TOWER[0] + 1.25, ch.TOWER[1]))):
            q = ch.world(x, y)
            pois.append({"id": name, "kind": "look", "stand": [[float(q[0]), float(q[1]), float(G + ch.floor)]], "path": [],
                         "look_at": None, "value": 1.5, "must": name == "chapel_nave", "stop": None})
        q = ch.world(ch.TOWER[0] - 0.4, ch.TOWER[1] + 0.6)
        pois.append({"id": "tower_landing", "kind": "look", "stand": [[float(q[0]), float(q[1]), float(G + 8.0)]],
                     "path": [], "look_at": None, "value": 2.0, "must": False, "stop": None})
    views = [{"name": k, "eye": [float(v) for v in e], "target": [float(v) for v in t], "focal": 24.0}
             for k, (e, t) in cameras.items()]
    return {"version": 1, "scene": "Forest.usda", "up_axis": "Z", "meters_per_unit": 1.0,
            "bounds": _bounds(site, lo, hi),
            # Canterbury, as the sky has it (build.LATITUDE, LONGITUDE); ellipsoidal height and the geoid
            # there (NZGeoid2016, about 12.5 m over the Canterbury plains).
            "geo": {"latitude": -43.53, "longitude": 172.64, "altitude": 20.0, "geoid": 12.5},
            "no_go": [], "decks": [], "obstacles": [], "pois": pois, "viewpoints": views,
            "bake_without": [], "gnss_layer": "gnss.usda", "extra": {"generator": "forestgen", "options": vars(o)}}


def _bounds(site: Site, lo: float, hi: float) -> list[float]:
    """Where strider bakes its navmesh and walks: the site, and what stands outside it that a surveyor
    goes to (the adit from its control marks to its cavern, the ore shed, the hut), with room round them."""
    o = site.options
    x0, y0, x1, y1 = -o.width / 2 - 2, -o.depth / 2 - 2, o.width / 2 + 2, o.depth / 2 + 2
    pts = []
    ad = getattr(site, "adit", None)
    if ad is not None:
        u, _ = ad.axes()
        pts += [*ad.centre, ad.portal - u * (sitework.CUT_LEN + 6.0), *[np.array([x, y]) for _, x, y in ad.control]]
        if ad.cavern:
            cu, cv = ad.cave_axes()
            c = np.array(ad.cavern[:2])
            pts += [c + cu * su * sitework.CAVE_RX + cv * sv * sitework.CAVE_RY for su in (-1, 1) for sv in (-1, 1)]
    for thing in (getattr(site, "shed", None), getattr(site, "hut", None)):
        if thing is not None:
            pts += list(thing.corners())
    if pts:
        p = np.array(pts)
        x0, y0 = min(x0, float(p[:, 0].min()) - 4.0), min(y0, float(p[:, 1].min()) - 4.0)
        x1, y1 = max(x1, float(p[:, 0].max()) + 4.0), max(y1, float(p[:, 1].max()) + 4.0)
    return [x0, y0, lo, x1, y1, hi]
