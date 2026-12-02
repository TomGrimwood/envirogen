"""A surveyor walking a built site with an R12i: a layer on top of a trenchgen build.

    $ISAAC_SIM/python.sh survey.py out/<words>/<name>.usd [--minutes 5]      (trenchgen survey runs this)

Where he goes is decided here, from plan.json: first round the material piles (sand, gravel,
topsoil) taken as one oval, walked past its four ends and stopping at two opposite ones to look;
then over the walkways without stopping and over a plate bridge, stopping halfway on it, while
there is time (each stop counted as the time it takes), improved by reversing stretches of the
order (2-opt). How he gets there is not: he is
an agent of NVIDIA's behaviour runtime (strider.behavior), walking the site's navmesh with its
motion library: told `move_to` each waypoint, walking on through those without a stop, and
`look_at` what is there where he stops. The places are ordered by how far he walks between
them on the navmesh. What he did is baked into
plain USD. Writes, in a new folder in the build's (survey/, then survey_2/ ..., never written
to again, so a capture reading one is never written under):

    <name>_survey.usda    open this: the site with Steve walking it
      subLayers = [ survey_walk.usd    Steve and his baked walk (a UsdSkel animation, his root keyed)
                    ../<name>.usd ]      the build, untouched
    survey_behavior.usda  what only the bake needed: the navmesh volume, the agent, the motion library
    survey_live.usda      the build with Steve as a live agent, for NVIDIA's Behavior Director in Isaac Sim
    survey.json           where he went (plan metres), where he stopped: debug_plan.py and the GUI draw it

`trenchgen survey` then fits the R12i into his hand and a sky with strider's fit_scene.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

FACE_BEYOND = 1.5  # metres further out than where he stands to look that he still faces the R12i at the piles
STANDOFF = 2.0     # metres off the foot of the material piles that he stands to look at them
APPROACH = 1.5     # metres out from where he stands that he comes from, so he faces what he looks at
LANDING = 1.2      # metres past each end of a walkway that he steps off onto
DETOUR = 10.0      # metres of extra walk a place may add (times what it is worth) to be worth going to
TURN = 4.0         # what turning right round costs, as metres of walking: keeps the loop flowing
EDGE = 0.45        # metres back from the lip the navmesh keeps him (but onto the plates and walkways)
# At each stop he plants the R12i on its tip, waits, then slowly rocks it left and right about the tip
# (strider's plant_pole); NVIDIA turns him to face what he looks at first, in about TURN_TO s.
TURN_TO = 1.0
BRIDGE_LEAN = 35.0   # degrees he tips it forward over a plate bridge (then sweeps it left and right), facing along the trench
SNAP = 1.5         # metres a place may be moved to land on the navmesh before it is left out
STILL = 6.0        # seconds he stands still with the R12i once he has it, before he sets off
SPEED = 1.4        # m/s, about how fast the motion library walks: for the time budget only
STEVE = Path("/opt/omniverse/data/characters/Steve/Steve.usd")
#: The navmesh, in metres: room for him between a walkway's rails (0.9 m); rough ground, the
#: slopes of the piles and spoil and steps up onto plates, walked over rather than round.
NAVMESH = {
    "agentMinHeight": 1.8,
    "agentMinRadius": 0.2,
    "agentMaxRadius": 0.35,
    "agentMaxStepHeight": 0.35,
    "agentMaxFloorSlope": 40.0,
    "agentMinIslandRadius": 1.0,
    "agentSamplingDistance": 0.2,   # NVIDIA's default: 0.1 made each step's path search twice as slow
}
NOT_GROUND = ("Grass", "Gravel")   # instanced tufts and stones the navmesh is to walk over, not round
BELOW = 0.2        # metres below ground that the trench is cut out of the navmesh from (decks over it stay)
TRENCH_STEP = 2.0  # metres of trench each exclude volume covers
RATE = 60.0
SMOOTH_XY = 0.25   # seconds his baked path is blurred over, to round off the navmesh's corners
SMOOTH_TURN = 0.4  # seconds his heading is blurred over, so he turns into a new way, not on the spot


# --- where he goes (plan metres, no Kit) ----------------------------------------------------------

def yard(piles: list[dict], towards) -> dict | None:
    """The material piles as one oval and the four places to look at it from, the ends of its long
    and short axes, STANDOFF off its edge, the first towards `towards`. Each place has alternatives
    turned up to 45 degrees round the oval, for when the end itself is not walkable; each
    alternative is (where he comes in from, where he stands)."""
    if not piles:
        return None
    rim = []
    for pile in piles:
        c, t = np.array(pile["c"]), np.array(pile.get("t", (1.0, 0.0)))
        n = np.array([-t[1], t[0]])
        for q in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            rim.append(c + t * pile["r"] * pile.get("e", 1.0) * math.cos(q) + n * pile["r"] * math.sin(q))
    rim = np.array(rim)
    mid = (rim.min(0) + rim.max(0)) / 2
    major = np.linalg.eigh(np.cov((rim - mid).T))[1][:, 1]
    base = math.atan2(major[1], major[0])
    d = np.asarray(towards, float) - mid
    first = min(range(4), key=lambda k: abs((math.atan2(d[1], d[0]) - base - k * math.pi / 2 + math.pi) % (2 * math.pi) - math.pi))
    ends = []
    for k in range(4):
        options = []
        for turn in (0, 15, -15, 30, -30, 45, -45):
            ang = base + (first + k) * math.pi / 2 + math.radians(turn)
            u = np.array([math.cos(ang), math.sin(ang)])
            edge = float(np.max((rim - mid) @ u))
            options.append((mid + u * (edge + STANDOFF + APPROACH), mid + u * (edge + STANDOFF)))
        ends.append(options)
    names = " and ".join(p.get("label", "pile").lower() for p in piles)
    top = max(p.get("top", 1.0) for p in piles)
    # its long axis, short of the ends by its half width (a round heap's is its centre), and how
    # near it he is round them: what he turns the R12i to face as he walks round
    along, across = (rim - mid) @ major, (rim - mid) @ np.array([-major[1], major[0]])
    half = float(np.abs(across).max())
    lo, hi = float(along.min()) + half, float(along.max()) - half
    lo, hi = (lo, hi) if lo < hi else ((lo + hi) / 2,) * 2
    return {"what": f"round the {names} piles", "kind": "views", "views": ends,
            "look": (float(mid[0]), float(mid[1]), top * 0.6), "c": mid, "must": True,
            "axis": (mid + major * lo, mid + major * hi), "reach": half + STANDOFF + FACE_BEYOND}


TRENCH_EVERY = 3.0  # metres between his waypoints along a trench
TRENCH_SHORTEST = 3.0  # metres: a run shorter than this he takes in passing, not walks
TRENCH_OFF = 0.4    # metres further back than EDGE that he walks beside a trench


def run_half_width(run: dict) -> float:
    """How far a run's outline reaches from its centre line, at most."""
    centre, outline = np.array(run["centre"]), np.array(run["outline"])
    return float(np.max(np.min(np.linalg.norm(outline[:, None] - centre[None], axis=2), axis=1)))


def along_trench(run: dict) -> dict | None:
    """A walk along a trench run, a pace back from its lip on the side the excavator works from
    (the far side if that is not walkable), stopping at its end to look in. Worth more the
    longer it is."""
    centre = np.array(run["centre"], float)
    if len(centre) < 2:
        return None
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]
    if s[-1] < TRENCH_SHORTEST:
        return None
    at = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / TRENCH_EVERY)) + 1))
    pts = np.c_[np.interp(at, s, centre[:, 0]), np.interp(at, s, centre[:, 1])]
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n = np.c_[-t[:, 1], t[:, 0]]                      # its left (+1, as layout's sides)
    side = run.get("work") or -run.get("spoil", 0) or 1
    off = run_half_width(run) + EDGE + TRENCH_OFF
    steps = [[p + side * off * m, p - side * off * m] for p, m in zip(pts, n)]
    end = pts[-1]
    return {"what": "along a trench", "kind": "line", "steps": steps, "look": (float(end[0]), float(end[1]), -0.5),
            "reversible": True, "value": 0.4 + float(s[-1]) / 25.0}


def stations(plan: dict, start) -> list[dict]:
    """Every place he might go, each worth `value` to him. A place is a list of steps walked in
    order, each a list of alternative points (plan xy, the first preferred), and what he looks at
    once there. He stops only at the material piles (twice) and halfway over a plate bridge;
    walkways he walks over end to end without stopping."""
    P = plan["props"]
    out = []
    piles = yard(P["piles"], start)
    if piles:
        out.append(piles)
    for x in P["crossings"]:
        if x["kind"] != "walkway":
            continue
        c, t = np.array(x["c"]), np.array(x["t"])
        n = np.array([-t[1], t[0]])
        L = x["half_across"] + LANDING
        out.append({"what": "over a walkway", "kind": "line", "steps": [[c - L * n], [c + L * n]], "look": None,
                    "reversible": True, "value": 0.6})
    for run in plan.get("runs", []):                 # along each trench, a pace back from its lip
        walk = along_trench(run)
        if walk:
            out.append(walk)
    plates = [x for x in P["crossings"] if x["kind"] == "plates"]
    if plates:                                       # over a plate bridge, stopping halfway to check it
        x = max(plates, key=lambda x: x["half_along"])
        c, t = np.array(x["c"]), np.array(x["t"])
        n = np.array([-t[1], t[0]])
        L = x["half_across"] + LANDING
        # halfway, a short step along the trench to stand square to the bridge (NVIDIA's look_at
        # turns him only as far as his head needs), looking on along it at his chest
        along = c + 3.5 * t
        out.append({"what": "over a plate bridge", "kind": "line",
                    "steps": [[c - L * n], [c - 0.5 * t], [c + 0.5 * t], [c + L * n]],
                    "looks": [None, None, (float(along[0]), float(along[1]), 1.3), None],
                    "look": None, "value": 0.6, "must": True})
    return out


def _ends(st: dict, flipped: bool):
    if st["kind"] == "views":
        return st["c"], st["c"]
    walked = st["steps"][::-1] if flipped else st["steps"]
    return np.asarray(walked[0][0]), np.asarray(walked[-1][0])


def _inner(st: dict) -> float:
    if st["kind"] == "views":
        return 2 * math.pi * float(np.linalg.norm(st["views"][0][0][1] - st["c"])) * 0.8
    pts = [np.asarray(s[0]) for s in st["steps"]]
    return float(sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:])))


def _stops(st: dict) -> int:
    """How many times he stops to look on this place."""
    if st["kind"] == "views":
        return 2
    looks = st.get("looks") or [st.get("look")]
    return sum(look is not None for look in looks)


def order(stations_: list[dict], start, budget_m: float, dist=None, stop_m: float = 0.0) -> list[tuple[dict, bool]]:
    """The places in walking order, each with whether it is walked backwards. Not everything: round
    the piles first, then one clean walk through what is worth it. Places are taken cheapest for
    what they are worth, onto its end or into it where that adds at most DETOUR m (times its
    value), while the walk stays in budget_m; turning back costs as if it were TURN m more walking, so the loop flows rather than
    doubling back. The order is then improved by reversing and moving stretches. `dist(a, b)` is
    how far he walks from a to b (plan xy); by default the straight line. Each stop to look counts
    as `stop_m` m more, the walking it takes the time of, so the budget is his time, not his walk."""
    dist = dist or (lambda a, b: float(np.linalg.norm(np.asarray(a) - np.asarray(b))))
    start = np.asarray(start, float)

    def flips(st):
        return (False, True) if st.get("reversible") else (False,)

    def cost(seq):
        total, pts = 0.0, [start]
        for st, fl in seq:
            a, b = _ends(st, fl)
            total += dist(pts[-1], a) + _inner(st) + stop_m * _stops(st)
            pts += [np.asarray(a, float), np.asarray(b, float)]
        for p, q, r in zip(pts, pts[1:], pts[2:]):        # how sharply he turns at each place
            u, v = q - p, r - q
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu > 0.3 and nv > 0.3:
                total += TURN * (1 - float(u @ v) / (nu * nv)) / 2
        return total

    seq = [(st, False) for st in stations_ if st["kind"] == "views"]
    fixed = len(seq)
    left = [st for st in stations_ if st["kind"] != "views"]
    now = cost(seq)
    while left:
        best = None
        for st in left:
            for fl in flips(st):
                for k in range(fixed, len(seq) + 1):
                    cand = seq[:k] + [(st, fl)] + seq[k:]
                    c = cost(cand)
                    rate = (c - now - stop_m * _stops(st)) / st["value"]   # the detour, not the stops
                    cap = math.inf if k == len(seq) or st.get("must") else DETOUR
                    if rate <= cap and (best is None or rate < best[0]):
                        best = (rate, cand, c, st)
        if best is None:
            break
        rate, cand, c, st = best
        if c * 1.15 > budget_m and not st.get("must"):
            left = [s for s in left if s.get("must")]   # out of time: only what he must still do
            continue
        seq, now = cand, c
        left = [s for s in left if s is not st]

    better = True                                          # 2-opt and moving one place (or-opt)
    while better:
        better = False
        for i in range(fixed, len(seq)):
            for j in range(i + 1, len(seq) + 1):
                rev = seq[:i] + [(st, not fl if st.get("reversible") else fl) for st, fl in seq[i:j][::-1]] + seq[j:]
                c = cost(rev)
                if c < now - 1e-6:
                    seq, now, better = rev, c, True
            item, rest = seq[i], seq[:i] + seq[i + 1:]
            for k in range(fixed, len(rest) + 1):
                cand = rest[:k] + [item] + rest[k:]
                c = cost(cand)
                if c < now - 1e-6:
                    seq, now, better = cand, c, True
                    break
    return seq


def steps(seq: list[tuple[dict, bool]], here) -> list[tuple[list, tuple | None, str]]:
    """The walk as steps: each the alternative points to go to, what to look at there (or None),
    and the place it is part of. The pile oval's ends are visited nearest first, then on round."""
    out = []
    here = np.asarray(here, float)
    for st, fl in seq:
        if st["kind"] == "views":
            ends = st["views"]
            first = min(range(4), key=lambda i: float(np.linalg.norm(ends[i][0][0] - here)))
            way = 1 if np.linalg.norm(ends[(first + 1) % 4][0][0] - ends[first][0][0]) <= \
                np.linalg.norm(ends[(first - 1) % 4][0][0] - ends[first][0][0]) else -1
            for k in range(4):
                options = ends[(first + way * k) % 4]
                out.append(([a for a, _ in options], None, st["what"]))        # in from further out ...
                # ... to stand facing the piles: stopping at two opposite ends, walking on past the others
                out.append(([v for _, v in options], st["look"] if k % 2 == 0 else None, st["what"]))
            here = ends[(first + way * 3) % 4][0][1]
        else:
            walked = st["steps"][::-1] if fl else st["steps"]
            looks = st.get("looks") or [None] * (len(walked) - 1) + [st["look"]]
            for options, look in zip(walked, looks[::-1] if fl else looks):
                out.append((options, look, st["what"]))
            here = np.asarray(walked[-1][0])
    return out


# --- running him, in Kit ---------------------------------------------------------------------------

def _gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    """x (rows over time) blurred by a Gaussian of sigma samples, its ends held."""
    if sigma <= 0 or len(x) < 3:
        return x
    k = np.arange(-int(3 * sigma), int(3 * sigma) + 1)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= w.sum()
    pad = len(k) // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    return np.stack([np.convolve(xp[:, j], w, mode="valid") for j in range(x.shape[1])], axis=1)


def smooth_root(layer, path, rate: float = RATE, along: float = SMOOTH_XY, turn: float = SMOOTH_TURN) -> int:
    """Round off his corners: the navmesh's paths go straight from corner to corner and the
    runtime follows them, turning on the spot. His keyed root (`path` in `layer`, a matrix per
    frame) gets its plan position blurred over `along` s and its heading over `turn` s; his
    height and his skeleton's animation are kept. Returns how many frames."""
    from pxr import Gf, Sdf

    attr = layer.GetAttributeAtPath(Sdf.Path(str(path)).AppendProperty("xformOp:transform"))
    times = sorted(layer.ListTimeSamplesForPath(attr.path))
    if len(times) < 3:
        return 0
    mats = [layer.QueryTimeSample(attr.path, t) for t in times]
    xy = np.array([[m[3][0], m[3][1]] for m in mats])
    yaw = np.unwrap(np.array([math.atan2(m[0][1], m[0][0]) for m in mats]))
    xy2 = _gauss(xy, along * rate)
    yaw2 = _gauss(yaw[:, None], turn * rate)[:, 0]
    # Written into a scratch layer the open stage doesn't watch, then copied over in one go:
    # set straight into `layer`, Kit took in each of the ~20k frames as a change on its own.
    scratch = Sdf.Layer.CreateAnonymous()
    Sdf.CreatePrimInLayer(scratch, attr.path.GetPrimPath())
    spec = Sdf.AttributeSpec(scratch.GetPrimAtPath(attr.path.GetPrimPath()), attr.path.name, Sdf.ValueTypeNames.Matrix4d)
    for t, m, p, a, b in zip(times, mats, xy2, yaw, yaw2):
        turned = Gf.Matrix4d(m)
        turned.SetTranslateOnly(Gf.Vec3d(0, 0, 0))
        turned = turned * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(b - a)))
        turned.SetTranslateOnly(Gf.Vec3d(float(p[0]), float(p[1]), m[3][2]))
        scratch.SetTimeSample(spec.path, t, turned)
    Sdf.CopySpec(scratch, spec.path, layer, attr.path)
    return len(times)


def new_volume(stage, parent, kind: int = 0):
    """A navmesh volume made by NVIDIA's CreateNavMeshVolumeCommand (include, or exclude with kind 1),
    found by the selection it leaves: the command names it NavMeshVolume, _01, _02 ... as it goes."""
    import omni.kit.commands
    import omni.usd

    omni.kit.commands.execute("CreateNavMeshVolumeCommand", parent_prim_path=parent, volume_type=kind)
    return stage.GetPrimAtPath(omni.usd.get_context().get_selection().get_selected_prim_paths()[-1])


def exclude_strip(stage, world, p, q, half_width: float, z0: float, z1: float) -> int:
    """Keep the navmesh off a strip from p to q (plan xy), half_width either side, from z0 up to z1,
    with NVIDIA's exclude volumes. They act as their axis-aligned bounds whatever their rotation,
    so a strip at an angle is covered by a chain of unturned boxes along it, each about as long as
    the strip is wide, whose bounds hug it. Returns how many boxes."""
    import omni.kit.commands
    from omni.anim.navigation.core.scripts.command import NAVMESH_VOLUME_EXCLUDE
    from pxr import Gf, UsdGeom

    p, q = np.asarray(p, float), np.asarray(q, float)
    length = float(np.linalg.norm(q - p))
    axis = (q - p) / length if length > 1e-6 else np.array([1.0, 0.0])
    across = np.array([-axis[1], axis[0]])
    pieces = max(1, math.ceil(length / max(half_width, 0.25)))
    for k in range(pieces):
        # each a little into the next, so no seam between them is left walkable
        a = p + axis * (length * k / pieces - 0.1)
        b = p + axis * (length * (k + 1) / pieces + 0.1)
        corners = np.array([c + across * w for c in (a, b) for w in (-half_width, half_width)])
        lo, hi = corners.min(0), corners.max(0)
        box = new_volume(stage, world, NAVMESH_VOLUME_EXCLUDE)
        half = float(UsdGeom.Boundable(box).GetExtentAttr().Get()[1][0])
        omni.kit.commands.execute("TransformPrim", path=box.GetPath(), new_transform_matrix=(
            Gf.Matrix4d(1.0).SetScale(Gf.Vec3d((hi[0] - lo[0]) / 2 / half, (hi[1] - lo[1]) / 2 / half, (z1 - z0) / 2 / half))
            * Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (z0 + z1) / 2))))
    return pieces


def trench_out(stage, world, plan: dict) -> int:
    """Cut the trench out of the navmesh, with NVIDIA's exclude volumes: one box every TRENCH_STEP
    along each run, as wide as its outline, from its floor up to BELOW under the ground, so its
    floor and scooped ends are no way through while the walkways and plates over it stay. Returns
    how many boxes."""
    import omni.kit.commands
    from omni.anim.navigation.core.scripts.command import NAVMESH_VOLUME_EXCLUDE
    from pxr import Gf, UsdGeom

    made = 0
    for run in plan["runs"]:
        centre, outline = np.array(run["centre"]), np.array(run["outline"])
        half_width = float(np.max(np.min(np.linalg.norm(outline[:, None] - centre[None], axis=2), axis=1))) + 0.3
        seg = np.diff(centre, axis=0)
        lengths = np.linalg.norm(seg, axis=1)
        s = np.r_[0, np.cumsum(lengths)]
        for a in np.arange(0, s[-1], TRENCH_STEP):
            b = min(a + TRENCH_STEP, s[-1])
            p, q = (np.array([np.interp(v, s, centre[:, k]) for k in range(2)]) for v in (a, b))
            if np.linalg.norm(q - p) < 1e-3:
                continue
            # past each end by its half width, so the scooped ends are covered too
            ext = half_width if a == 0 or b == s[-1] else 0.0
            d = (q - p) / np.linalg.norm(q - p)
            made += exclude_strip(stage, world, p - d * (ext if a == 0 else 0.0), q + d * (ext if b == s[-1] else 0.0),
                                  half_width, -BELOW - 4.0, -BELOW)
        # and the ground along its lips, so he walks a pace back from the edge, as a man does; not
        # where the plates and walkways cross (their stretch of the run, and a little either side)
        keep = []
        for x in plan["props"]["crossings"]:
            gap = np.linalg.norm(centre - np.array(x["c"]), axis=1)
            if gap.min() < 1.0:
                keep.append((s[int(np.argmin(gap))], x["half_along"] + 0.3))
        cuts = np.arange(0, s[-1] + 1e-9, 0.25)
        bare = np.array([all(abs(v - c) > w for c, w in keep) for v in cuts])
        # nor where any crossing's deck or landings pass near this run's lip: one landing by a
        # junction lands on the next run's, and the boxes' square bounds on a slant reach further
        decks = [np.array(x["c"]) + v * np.array([-x["t"][1], x["t"][0]]) for x in plan["props"]["crossings"]
                 for v in np.linspace(-(x["half_across"] + LANDING), x["half_across"] + LANDING, 25)]
        if decks:
            at = np.c_[np.interp(cuts, s, centre[:, 0]), np.interp(cuts, s, centre[:, 1])]
            bare &= np.linalg.norm(at[:, None] - np.array(decks)[None], axis=2).min(1) >= half_width - 0.3 + EDGE + 0.35
        k = 0
        while k < len(cuts):
            if not bare[k]:
                k += 1
                continue
            e = k
            while e + 1 < len(cuts) and bare[e + 1] and cuts[e + 1] - cuts[k] < TRENCH_STEP:
                e += 1
            if e > k:
                p, q = (np.array([np.interp(cuts[m], s, centre[:, j]) for j in range(2)]) for m in (k, e))
                made += exclude_strip(stage, world, p, q, half_width - 0.3 + EDGE, -BELOW - 4.0, 3.0)
            k = e if e > k else k + 1          # the next strip starts where this one ends
    return made


#: Site gear he walks on rather than round, by the start of its prim's name.
WALKED_ON = ("RoadPlates", "Walkway")
GEAR_LOW = 0.1     # metres: gear lower than this (bricks) is walked over
GEAR_SPREAD = 9.0  # square metres: a prim spread wider than this is boxed part by part (all the posts, signs)
GEAR_GAP = 0.5    # metres of gap along a piece of gear that splits it into two boxes
GEAR_PAD = 0.05    # metres round each piece of gear that is out of bounds


def gear_out(stage, world) -> int:
    """Keep him off the site gear (pipe stacks, pallets, tanks, the pump, posts, signs): a navmesh
    exclude volume round each piece, turned to lie along it, so he walks round it however rough
    the ground he may climb. A prim whose footprint is wider than GEAR_SPREAD is taken part by
    part. The plates and walkways (WALKED_ON) and gear under GEAR_LOW stay walked on. Returns how
    many boxes."""
    import omni.kit.commands
    from omni.anim.navigation.core.scripts.command import NAVMESH_VOLUME_EXCLUDE
    from pxr import Gf, Usd, UsdGeom

    every = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    xforms = UsdGeom.XformCache(0)
    boxes = []

    def points(prim):
        found = []
        for p in Usd.PrimRange(prim, every):
            if p.IsA(UsdGeom.Mesh):
                local = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float).reshape(-1, 3)
                if len(local):
                    m = np.array(xforms.GetLocalToWorldTransform(p))
                    found.append(local @ m[:3, :3] + m[3, :3])
        return np.vstack(found) if found else np.zeros((0, 3))

    def footprint(pts):
        """Middle, long axis, half sizes along and across it, and the z range."""
        xy = pts[:, :2]
        mid = (xy.min(0) + xy.max(0)) / 2
        axis = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0] if len(xy) > 2 else np.array([1.0, 0.0])
        across = np.array([-axis[1], axis[0]])
        u, v = (xy - mid) @ axis, (xy - mid) @ across
        centre = mid + axis * (u.max() + u.min()) / 2 + across * (v.max() + v.min()) / 2
        return centre, axis, np.ptp(u) / 2, np.ptp(v) / 2, pts[:, 2].min(), pts[:, 2].max()

    def apart(pts):
        """The points in pieces where they have a gap of GEAR_GAP along their long axis: two
        ladders in one mesh are two boxes, not one strip over the ground between them."""
        if len(pts) < 3:
            return [pts]
        xy = pts[:, :2]
        axis = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
        u = xy @ axis
        order_ = np.argsort(u)
        cuts = np.where(np.diff(u[order_]) > GEAR_GAP)[0] + 1
        if not len(cuts):
            return [pts]
        return [q for part in np.split(order_, cuts) for q in apart(pts[part])]

    def take(prim):
        pts = points(prim)
        if not len(pts):
            return
        if 4 * np.prod(footprint(pts)[2:4]) > GEAR_SPREAD and prim.GetFilteredChildren(every):
            for part in prim.GetFilteredChildren(every):
                take(part)
            return
        for piece in apart(pts):
            centre, axis, half_u, half_v, lo, hi = footprint(piece)
            if hi - lo < GEAR_LOW:
                continue
            if 4 * half_u * half_v > GEAR_SPREAD:
                continue        # one mesh spread wide (tape strung round the dig): its posts hold it
            boxes.append((centre, axis, half_u, half_v, lo, hi))

    site = stage.GetPrimAtPath(world.AppendChild("Site"))
    for prim in site.GetChildren() if site else []:
        if not prim.GetName().startswith(WALKED_ON):
            take(prim)
    made = 0
    for centre, axis, half_u, half_v, lo, hi in boxes:
        along = axis * (half_u + GEAR_PAD)
        made += exclude_strip(stage, world, centre - along, centre + along, half_v + GEAR_PAD, lo - 0.3, hi + 0.3)
    return made


def live_stage(folder: Path, build: Path, agent, figure, layer) -> Path:
    """survey_live.usda: the build with Steve as a live behaviour agent, for NVIDIA's Behavior
    Director in Isaac Sim (Window > Behavior): the agent layer over his walk and the build, with
    the navmesh settings of the bake, and the baked walk switched off so it is the runtime that
    moves him. He stands where the walk starts."""
    from pxr import Sdf, Usd
    live = layer("survey_live.usda")
    live.documentation = (f"{build.name} with Steve as a live behaviour agent (trenchgen survey.py): open in "
                          "Isaac Sim, press play, choose him in Window > Behavior > Behavior Director.")
    live.subLayerPaths[:] = ["./survey_behavior.usda", "./survey_walk.usd", os.path.relpath(build, folder)]
    live.customLayerData = {"navmeshSettings": NAVMESH}
    st = Usd.Stage.Open(live)
    st.SetEditTarget(live)
    order = st.GetPrimAtPath(figure).GetAttribute("xformOpOrder")
    order.Set([op for op in ("xformOp:translate",) if st.GetPrimAtPath(figure).HasAttribute(op)])
    skeleton = next(p for p in Usd.PrimRange(st.GetPrimAtPath(agent)) if p.GetTypeName() == "Skeleton")
    skeleton.GetRelationship("skel:animationSource").SetTargets([])
    for child in st.GetPrimAtPath(agent).GetChildren():
        if child.GetTypeName() == "SkelAnimation":
            child.SetActive(False)
    live.Save()
    return folder / "survey_live.usda"


def run(build: Path, minutes: float, strider_exts: Path, into: Path | None = None) -> int:
    """Bake the survey of `build` and write its layers (see the module's docstring). Returns 0 when done."""
    from simtools import headless, quiet

    app = headless.launch(enable=["strider.behavior"], ext_folders=[strider_exts])
    code = 1
    try:
        import carb
        import omni.anim.navigation.core as nav
        import omni.kit.commands
        import omni.usd
        from omni.anim.navigation.schema import NAV_MESH_EXCLUDE_API
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdSkel

        from strider import behavior
        from strider.anim.retarget.clips import add_character

        # a folder of its own (never the build's, nor an earlier survey's): what a capture of an
        # earlier survey reads is never written over
        folder = into or next(f for k in range(1, 10000)
                              if not (f := build.parent / ("survey" if k == 1 else f"survey_{k}")).exists())
        folder.mkdir(parents=True, exist_ok=True)
        if any(p.name != "survey.log" for p in folder.iterdir()):
            raise RuntimeError(f"{folder} has a survey in it already: each goes to a new folder.")
        site = os.path.relpath(build, folder)              # the build, as the survey's layers take it in
        plan = json.loads((build.parent / "plan.json").read_text())
        default_prim = Sdf.Layer.FindOrOpen(str(build)).defaultPrim

        def layer(name: str) -> Sdf.Layer:
            path = folder / name
            if path.exists():
                path.unlink()
            made = Sdf.Layer.CreateNew(str(path))
            made.timeCodesPerSecond = RATE
            made.framesPerSecond = RATE
            made.pseudoRoot.SetInfo("upAxis", "Z")
            made.pseudoRoot.SetInfo("metersPerUnit", 1.0)
            made.defaultPrim = default_prim
            return made

        walk, running, scene, baking = (layer(n) for n in (
            "survey_walk.usd", "survey_behavior.usda", f"{build.stem}_survey.usda", "survey_baking.usda"))
        scene.documentation = f"{build.name} with a surveyor walking it (trenchgen survey.py)."
        walk.documentation = "Steve and his walk round the site, baked from NVIDIA's behaviour runtime (trenchgen survey.py)."
        running.documentation = "What only baking the survey needed: navmesh volume, agent, motion library (trenchgen survey.py)."
        scene.subLayerPaths[:] = ["./survey_walk.usd", site]
        baking.subLayerPaths[:] = ["./survey_behavior.usda", "./survey_walk.usd", site]
        baking.customLayerData = {"navmeshSettings": NAVMESH}
        baking.Save()
        omni.usd.get_context().open_stage(str(folder / "survey_baking.usda"))
        app.update()
        stage = omni.usd.get_context().get_stage()
        world = stage.GetDefaultPrim().GetPath()

        # the navmesh: a volume over the site; the grass and gravel walked over, not round
        stage.SetEditTarget(Usd.EditTarget(running))
        lo = np.array(plan["grid"]["lo"])
        hi = lo + np.array(plan["grid"]["shape"][::-1]) * plan["grid"]["res"]
        volume = new_volume(stage, world)
        half = float(UsdGeom.Boundable(volume).GetExtentAttr().Get()[1][0])
        size, middle = (hi - lo) / 2 + 3.0, (hi + lo) / 2
        omni.kit.commands.execute("TransformPrim", path=volume.GetPath(), new_transform_matrix=(
            Gf.Matrix4d(1.0).SetScale(Gf.Vec3d(size[0] / half, size[1] / half, 4.0 / half))
            * Gf.Matrix4d(1.0).SetTranslate(Gf.Vec3d(middle[0], middle[1], 0.0))))
        trench_out(stage, world, plan)
        quiet.say(f"survey: {gear_out(stage, world)} pieces of site gear kept out of his way")
        for name in NOT_GROUND:
            prim = stage.GetPrimAtPath(world.AppendChild(name))
            if prim:
                omni.kit.commands.execute("ApplyNavMeshAPICommand", prim_path=prim.GetPath(), api=NAV_MESH_EXCLUDE_API)
        began = time.perf_counter()
        behavior.ensure_navmesh(app.update)
        navmesh = nav.acquire_interface().get_navmesh()
        quiet.say(f"survey: navmesh baked in {time.perf_counter() - began:.0f} s")
        # Once the navmesh is baked the tufts and stones are nothing to the agent, and the stage
        # keeps up with fewer prims: switched off for the bake (in its own layer only).
        for name in NOT_GROUND:
            prim = stage.GetPrimAtPath(world.AppendChild(name))
            if prim:
                prim.SetActive(False)

        def reaches(a, b) -> bool:
            """Whether the navmesh has a path from a to b that gets there (not to a patch beside it)."""
            path = navmesh.query_shortest_path(carb.Float3(*map(float, a)), carb.Float3(*map(float, b)))
            pts = path.get_points() if path else []
            return bool(pts) and math.hypot(pts[-1].x - b[0], pts[-1].y - b[1]) < 0.25

        def path_points(a, b) -> np.ndarray | None:
            """The navmesh's shortest path from a to b (x, y, z rows), or None."""
            path = navmesh.query_shortest_path(carb.Float3(*map(float, a)), carb.Float3(*map(float, b)))
            pts = path.get_points() if path else []
            return np.array([(q.x, q.y, q.z) for q in pts]) if pts else None

        def on_navmesh(xy) -> np.ndarray | None:
            closest = navmesh.query_closest_point(carb.Float3(float(xy[0]), float(xy[1]), 0.0))
            q = closest[0] if closest else None
            return None if q is None else np.array([q.x, q.y, q.z])

        far: dict = {}

        def walking(a, b) -> float:
            """How far he walks from a to b (plan xy) by the navmesh; three times the straight line
            where it has no path."""
            key = (round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2), round(float(b[1]), 2))
            if key not in far:
                straight = math.hypot(b[0] - a[0], b[1] - a[1])
                qa, qb = on_navmesh(a), on_navmesh(b)
                pts = path_points(qa, qb) if qa is not None and qb is not None else None
                far[key] = (float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum()) if pts is not None
                            and len(pts) > 1 else 3 * straight)
            return far[key]

        def snap(options, frm=None) -> np.ndarray | None:
            """The first of the alternatives with a navmesh point within SNAP of it that he can walk
            to from `frm`: the alternative itself, else the nearest such point round it."""
            for p in options:
                for r in np.arange(0.0, SNAP + 0.01, 0.25):
                    for ang in np.linspace(0, 2 * math.pi, 1 if r == 0 else 12, endpoint=False):
                        c = (float(p[0]) + r * math.cos(ang), float(p[1]) + r * math.sin(ang))
                        closest = navmesh.query_closest_point(carb.Float3(c[0], c[1], 0.0))
                        q = closest[0] if closest else None
                        if q is None or math.hypot(q.x - c[0], q.y - c[1]) > 0.1:
                            continue
                        q = np.array([q.x, q.y, q.z])
                        if frm is None or reaches(frm, q):
                            return q
            return None

        piles = [np.array(p["c"]) for p in plan["props"]["piles"]]
        start = snap([(piles[0] if piles else (lo + hi) / 2) + np.array([0.0, -6.0])])
        if start is None:
            raise RuntimeError("No navmesh near where he is to start.")
        stop_m = (behavior.plant_seconds() + TURN_TO) * SPEED   # each stop as the walk it has the time of
        walked = steps(order(stations(plan, start[:2]), start[:2], minutes * 60 * SPEED, dist=walking, stop_m=stop_m),
                       start[:2])

        # Steve, standing at the start, in the walk; made an agent in the bake-only layer
        stage.SetEditTarget(Usd.EditTarget(walk))
        figure = add_character(stage, STEVE, "Steve")
        UsdGeom.XformCommonAPI(figure).SetTranslate(Gf.Vec3d(*map(float, start)))
        agent = next(p for p in Usd.PrimRange(figure) if p.IsA(UsdSkel.Root)).GetPath()
        stage.SetEditTarget(Usd.EditTarget(running))
        behavior.set_up_agent(stage, agent)
        # An R12i for him to carry, so the runtime walks him holding one (its carry walks): only in
        # the bake. strider's fit puts the real one in that hand afterwards.
        pole = UsdGeom.Xform.Define(stage, world.AppendChild("SurveyPole")).GetPrim()
        pole.GetReferences().AddReference(str(strider_exts / "strider.sensors/data/poles/R12i/R12i.usda"))
        UsdGeom.XformCommonAPI(pole).SetTranslate(Gf.Vec3d(float(start[0]) + 0.6, float(start[1]), float(start[2])))
        behavior.set_up_prop(stage, pole.GetPath(), grip=pole.GetPath().AppendChild("Grip"), hand="Right")

        # The pole as his right hand holds it, its tip below the grip, and up: in the skeleton's space.
        from strider.anim.retarget import props
        skeleton = behavior.skeleton_of(stage.GetPrimAtPath(agent))
        cache = UsdGeom.XformCache()
        to_skeleton = cache.GetLocalToWorldTransform(skeleton).GetInverse()
        reach = (pole.GetChild("Grip").GetAttribute("xformOp:translate").Get()[2]
                 - pole.GetChild("Tip").GetAttribute("xformOp:translate").Get()[2])
        up = to_skeleton.TransformDir(Gf.Vec3d(0, 0, 1))
        hand, grip = props.hand_joint(skeleton, "Right"), props.grip_frame(stage, skeleton, "Right")
        length = (cache.GetLocalToWorldTransform(pole) * to_skeleton).TransformDir(Gf.Vec3d(0, 0, reach)).GetLength()

        # He turns the R12i in his hand to face what he is surveying, its camera across his way:
        # round the piles the nearest point on their long axis, while he is within its reach of
        # it; elsewhere the nearest trench, while he walks beside one.
        piled = yard(plan["props"]["piles"], start[:2])
        ditch = np.vstack([np.c_[np.interp(np.arange(0, L, 0.25), s, c[:, 0]), np.interp(np.arange(0, L, 0.25), s, c[:, 1])]
                           for c in (np.array(r["centre"], float) for r in plan["runs"]) if len(c) > 1
                           for s in [np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]] for L in [s[-1]]
                           if L > 0] or [np.zeros((0, 2))])
        ditch_reach = max((run_half_width(r) for r in plan["runs"]), default=0.0) + EDGE + TRENCH_OFF + 1.0
        holds = {}
        if piled or len(ditch):
            root_prim = stage.GetPrimAtPath(agent)
            S = np.array(cache.ComputeRelativeTransform(skeleton, root_prim)[0], np.float64)
            P = np.array(cache.GetLocalToWorldTransform(root_prim.GetParent()), np.float64)
            a0, a1 = (np.asarray(v, np.float64) for v in piled["axis"]) if piled else (None, None)

            def face(track, joints, still):
                # only while he walks: from just before each stop to just after it, held as it
                # was, so it has turned back before he plants it and wobbles it
                stopped = [(a - 0.4, b + 0.4) for a, b in still]

                def toward(k, hips):
                    if any(a <= track.seconds[k] <= b for a, b in stopped):
                        return None
                    M = S @ np.asarray(track.root_transforms[k], np.float64) @ P   # skeleton to world, row vectors
                    at = np.r_[hips, 1.0] @ M
                    q = None
                    if piled:
                        span = a1 - a0
                        u = float(np.clip((at[:2] - a0) @ span / (span @ span), 0, 1)) if span @ span > 1e-9 else 0.0
                        q = a0 + u * span
                        if math.hypot(at[0] - q[0], at[1] - q[1]) > piled["reach"]:
                            q = None
                    if q is None and len(ditch):
                        near = int(np.argmin(np.linalg.norm(ditch - at[:2], axis=1)))
                        if np.linalg.norm(ditch[near] - at[:2]) <= ditch_reach:
                            q = ditch[near]
                    if q is None:
                        return None
                    return (np.array([q[0], q[1], at[2], 1.0]) @ np.linalg.inv(M))[:3]
                # the R12i's camera looks along -Y of the grip frame as it sits in his hand
                turned = behavior.turn_pole(track, joints, hand, grip, np.array(up), toward, front=(0.0, -1.0, 0.0))
                quiet.say(f"survey: the R12i turned to face the piles or a trench for {turned / RATE:.0f} s of the walk")
            holds[agent] = face

        def plant(forward=False):
            def pose(track, joints, begin, end):
                behavior.plant_pole(track, joints, hand, grip, length, np.array(up), begin, end,
                                    lean=BRIDGE_LEAN if forward else behavior.LEAN, forward=forward)
            return pose

        look_seconds = behavior.plant_seconds() + TURN_TO
        tasks, stops, went, skipped = [behavior.task(agent, "pickup_object", target=str(pole.GetPath()), snap_to_hand=True)], [], [], 0
        here, moves = start, []
        for options, look, what in walked:
            point = snap(options, here)
            if point is None:
                q = on_navmesh(options[0])
                quiet.say(f"survey: no way to {what} at {np.round(options[0], 2).tolist()} from {np.round(here, 2).tolist()}; nearest navmesh {None if q is None else np.round(q, 2).tolist()}")
                skipped += 1
                continue
            here = point
            # on through each waypoint without slowing; braking only where he stops to look
            moves.append(len(tasks))
            tasks.append(behavior.task(agent, "move_to", target=tuple(map(float, point)), auto_brake=look is not None))
            if look is not None:
                tasks.append(behavior.task(agent, "look_at", target=look, duration=look_seconds))
                stops.append([round(float(point[0]), 2), round(float(point[1]), 2), what == "over a plate bridge"])
            if not went or went[-1] != what:
                went.append(what)
        if moves:
            tasks[moves[-1]] = behavior.task(agent, "move_to", target=tasks[moves[-1]].params["target"], auto_brake=True)
            # Still for STILL s with the R12i in hand, facing where he goes first (strider's `stand`).
            first = tasks[moves[0]].params["target"]
            tasks.insert(1, behavior.stand(agent, start, (first.x, first.y, first.z), STILL))
        quiet.say(f"survey: {len(tasks)} tasks through {len(went)} places ({skipped} points off the navmesh or out of his reach left out)")
        baked = behavior.bake(behavior.sequence(tasks), walk, rate=RATE, limit=minutes * 60 * 3 + 120,
                              update=app.update, carriers={agent: figure.GetPath()},
                              # his arms from Mixamo's pole walk once the R12i is in hand; the rest NVIDIA's
                              arms={agent: str(Path(STEVE).parent / "Motions" / "Iv_Pole_Walking.usd")},
                              # nothing over him while he stands still; the pole planted at every stop
                              looks={agent: [None] + [plant(fw) for *_, fw in stops]}, turn=TURN_TO,
                              holds=holds)
        smoothing = time.perf_counter()
        smooth_root(walk, figure.GetPath())
        smoothing = time.perf_counter() - smoothing
        walk.Save()
        scene.startTimeCode, scene.endTimeCode = 0, round(baked.seconds * RATE)
        scene.Save()
        running.Save()
        (folder / "survey_baking.usda").unlink(missing_ok=True)
        live_stage(folder, build, agent, figure.GetPath(), layer)

        # where he went, for the plan pictures
        played = Usd.Stage.Open(str(folder / f"{build.stem}_survey.usda"), Usd.Stage.LoadNone)
        root = UsdGeom.Xformable(played.GetPrimAtPath(agent))
        route = [[round(v, 2) for v in root.ComputeLocalToWorldTransform(float(t)).ExtractTranslation()[:2]]
                 for t in np.arange(0, baked.seconds * RATE, RATE * 0.3)]
        metres = float(sum(math.dist(a, b) for a, b in zip(route, route[1:])))
        (folder / "survey.json").write_text(json.dumps({
            "route": route, "stops": [{"xy": s[:2], "clip": "lean" if s[2] else "plant"} for s in stops], "places": went,
            "metres": round(metres, 1), "seconds": round(baked.seconds, 1), "minutes": minutes}))
        quiet.say(f"walk: {metres:.0f} m in {baked.seconds:.0f} s, baked in {baked.wall:.0f} s "
                  f"(updates {baked.updating:.0f} s, Fabric {baked.recording:.0f} s, writing {baked.writing:.0f} s, "
                  f"posing {baked.wall - baked.updating - baked.recording - baked.writing:.0f} s), smoothed in {smoothing:.1f} s")
        quiet.say(str(folder / f"{build.stem}_survey.usda"))
        code = 0
    except Exception:
        quiet.say("survey failed:\n" + traceback.format_exc())
    finally:
        quiet.done(code)
        app.close()
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("build", type=Path, help="out/<words>/<name>.usd")
    ap.add_argument("--minutes", type=float, default=5.0, help="about how long he walks (the piles, stacks and walkways always)")
    ap.add_argument("--strider", type=Path, default=Path.home() / "code" / "strider", help="the strider checkout")
    ap.add_argument("--into", type=Path, help="the new folder to write it in (default: survey/, survey_2/ ... in the build's folder)")
    args = ap.parse_args()
    return run(args.build.resolve(), args.minutes, args.strider / "exts", args.into.resolve() if args.into else None)


if __name__ == "__main__":
    sys.exit(main())
