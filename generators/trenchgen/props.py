"""Site clutter around a trench, as crews and surveyors leave it.

Steel road plates and a plywood walkway across the trench, a dewatering pump with its suction hose
into a puddle and a lay-flat discharge hose, a pipe stockpile on timber dunnage, fittings on a
pallet, a pile of bedding sand, survey pegs with flagging tape, profile boards with a string line,
barrier tape on pigtail posts round the dig, excavator tracks, and spray-paint marks (service locates, cut ends, peg rings).

Two steps. Before the ground is meshed, `Site.plan_runs` and `Site.plan_ground` change the height
field (tracks, the bedding pile, gaps in the spoil and flat bearing for plates) and pick where
everything goes. Afterwards `Site.build` makes the objects on the final surface (ray casts) and
`Site.paint_map` draws the paint marks, which the bake mixes into the ground texture.

Runs inside Blender (bmesh, mathutils).
"""
from __future__ import annotations

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from layout import (CHANNEL, FILL_REPOSE, KERB, KIT, PATH_UP, PLATE_L, REF_SIZE, ROAD_DOWN, SitePlan, fbm_np, fill_open, resample,
                    road_span, smoothstep)

# name: colour, roughness, metallic, lidar base, lidar coating
PROP_MATS = {
    "SteelPlate": ((0.075, 0.062, 0.052), 0.82, 0.15, "oxidized_steel", "none"),
    "Plywood": ((0.40, 0.29, 0.17), 0.85, 0.0, "wood", "none"),
    "Timber": ((0.33, 0.24, 0.15), 0.88, 0.0, "wood", "none"),
    "TimberPaint": ((0.95, 0.10, 0.45), 0.6, 0.0, "wood", "paint"),
    "BoardPaint": ((0.88, 0.88, 0.85), 0.6, 0.0, "wood", "paint"),
    "FlaggingTape": ((1.0, 0.10, 0.42), 0.5, 0.0, "plastic", "none"),
    "StringLine": ((0.95, 0.80, 0.05), 0.5, 0.0, "plastic", "none"),
    "PigtailSteel": ((0.36, 0.36, 0.37), 0.5, 0.9, "steel", "none"),
    "Asphalt": ((0.075, 0.075, 0.08), 0.9, 0.0, "asphalt", "none"),          # the road (asphalt_02 scan)
    "Concrete": ((0.42, 0.41, 0.38), 0.85, 0.0, "concrete", "none"),         # kerb and channel, footpath
    "RoadPaint": ((0.80, 0.80, 0.76), 0.6, 0.0, "asphalt", "paint"),
    "PumpFrame": ((0.025, 0.025, 0.025), 0.45, 0.3, "steel", "paint"),
    "PumpBody": ((0.52, 0.53, 0.55), 0.45, 0.8, "aluminum", "none"),
    "PumpTank": ((0.72, 0.04, 0.03), 0.35, 0.0, "steel", "paint"),
    "SuctionHose": ((0.10, 0.13, 0.10), 0.6, 0.0, "rubber", "none"),
    "LayFlatHose": ((0.05, 0.18, 0.60), 0.55, 0.0, "plastic", "none"),
    "Strainer": ((0.30, 0.30, 0.30), 0.5, 0.8, "steel", "none"),
    "Water": ((0.045, 0.035, 0.025), 0.25, 0.0, "water", "none"),
    "PipeCap": ((0.035, 0.035, 0.04), 0.5, 0.0, "plastic", "none"),
    "TimberSurvey": ((0.33, 0.24, 0.15), 0.85, 0.0, "wood", "none"),     # survey pink sprayed on
    "Tarp": ((0.018, 0.06, 0.2), 0.65, 0.0, "plastic", "none"),
    "SignBoard": ((0.62, 0.60, 0.55), 0.8, 0.0, "wood", "paint"),         # weathered white-painted ply
    "SignPaint": ((0.015, 0.015, 0.015), 0.7, 0.0, "wood", "paint"),      # sprayed lettering
    "Aluminium": ((0.60, 0.61, 0.62), 0.42, 0.85, "aluminum", "none"),     # ladder
    "LadderMud": ((0.28, 0.22, 0.16), 0.9, 0.0, "aluminum", "none"),       # its feet and lowest rungs
    "LadderFoot": ((0.03, 0.03, 0.03), 0.8, 0.0, "rubber", "none"),
}
# access ladder: lengths a single ladder is sold in (m), width over the stiles, rung spacing, how far
# (m, vertically) it stands past what it rests on, how much of it is muddy from the foot
LADDER_LENGTHS, LADDER_W, LADDER_RUNG, LADDER_ABOVE, LADDER_MUD = (2.4, 3.0, 3.6, 4.2, 4.8), 0.42, 0.3, 0.95, 0.5
# SimReady kit comes showroom clean: how much each copy of a kind (layout.KIT) is dulled towards dried mud (low, high)
GRIME = {"ibc": (0.35, 0.6), "drum": (0.25, 0.5), "jerrican": (0.3, 0.55), "pail": (0.45, 0.75), "tin": (0.4, 0.7),
         "pallet": (0.45, 0.75), "drumpallet": (0.35, 0.6), "crate": (0.4, 0.7), "carton": (0.3, 0.6)}
MUD = (0.42, 0.34, 0.25)
# spray paint by service (NZ utility colours); a pipe kind's service decides its locate marks
SERVICE_PAINT = {"pvc_blue": (0.05, 0.25, 0.95), "ductile_iron": (0.05, 0.25, 0.95), "pvc_red": (0.9, 0.05, 0.05),
                 "hdpe_black": (1.0, 0.45, 0.0), "pvc_orange": (0.1, 0.65, 0.15), "concrete": (0.1, 0.65, 0.15)}
SURVEY_PINK = (1.0, 0.15, 0.55)
# white line-marking chalk for the cut's edges: colour, line width (m), how far past the lip it was marked
MARK_WHITE, MARK_W, MARK_OUT = (0.93, 0.93, 0.89), 0.055, 0.1
# pigtail posts: a UV-stabilised plastic sleeve, white up the shaft and a bright, thicker head (the
# top PIGTAIL_HEAD m and the loop). Head colours (orange to yellow) with their shares; how sun-bleached and grubby a post is
# (DECAY levels, shares); kinked: knocked a few degrees off straight partway up; munted: loop squashed
PIGTAIL_HEADS = {"Orange": ((0.95, 0.20, 0.015), 0.6), "YellowOrange": ((0.95, 0.38, 0.015), 0.2),
                 "Yellow": ((0.95, 0.58, 0.02), 0.2)}
PIGTAIL_WHITE, CHALK, GRUB = (0.86, 0.87, 0.87), (0.70, 0.66, 0.58), (0.20, 0.155, 0.11)
DECAY = (0.4, 0.4, 0.2)                       # new, weathered, old and sun-rotted
PIGTAIL_HEAD, PIGTAIL_KINKED, PIGTAIL_KINK, PIGTAIL_MUNTED = 0.15, 0.3, (2.0, 3.0), 0.2


def _weathered(c, d, chalk=0.25):
    """A colour after d (0..2) levels of sun and dirt: bleached towards chalk, then dulled."""
    return tuple((x + (y - x) * chalk * d) * (1 - 0.08 * d) for x, y in zip(c, CHALK))


for _d in range(len(DECAY)):
    _white = _weathered(PIGTAIL_WHITE, _d, 0.4)
    PROP_MATS[f"PigtailWhite{_d}"] = (_white, 0.3 + 0.2 * _d, 0.0, "plastic", "none")
    PROP_MATS[f"PigtailMud{_d}"] = (tuple(w + (g - w) * 0.65 for w, g in zip(_white, GRUB)), 0.85, 0.0, "plastic", "none")
    for _name, (_c, _) in PIGTAIL_HEADS.items():
        PROP_MATS[f"PigtailHead{_name}{_d}"] = (_weathered(_c, _d), 0.3 + 0.2 * _d, 0.0, "plastic", "none")
    # caution tape: yellow, black print (make_trench.tape_material textures it; this colour is the fallback)
    PROP_MATS[f"BarrierTape{_d}"] = (_weathered((0.93, 0.66, 0.02), _d, 0.3), 0.35 + 0.1 * _d, 0.0, "plastic", "none")
# a pigtail post: loop radius, sleeve radius, loop centre height (low, high);
PIGTAIL_R, PIGTAIL_WIRE, PIGTAIL_H = 0.048, 0.0065, (0.80, 0.88)
PIGTAIL_HEAD_R = PIGTAIL_WIRE + 0.0035    # the head's sleeve is 7 mm thicker than the shaft's
PIGTAIL_LEAN, PIGTAIL_YAW = math.radians(8), math.radians(8)   # lean off upright, loop turned off the tape (+-)
PREVIEW_SUN = (0.331, -0.8, -0.5)   # which way the preview's sunlight travels (assets/preview_sky.usda)
TAPE_W, TAPE_REPEAT = 0.075, 0.3            # width (m); the print repeats every TAPE_REPEAT m
PAINT_RES, PAINT_MAX_PX = 0.01, 8192       # spray paint and boot prints: a top-down decal, m per pixel
SERVICE_CODE = {"pvc_blue": "W", "ductile_iron": "W", "pvc_red": "E", "hdpe_black": "T", "pvc_orange": "SW",
                "concrete": "SW"}
# a surveyor's hand-sprayed letters: strokes on a 0.6 x 1 box
GLYPHS = {
    "0": [[(0, 0), (0.6, 0), (0.6, 1), (0, 1), (0, 0)]], "1": [[(0.15, 0.8), (0.35, 1), (0.35, 0)], [(0.1, 0), (0.6, 0)]],
    "2": [[(0, 1), (0.6, 1), (0.6, 0.5), (0, 0.5), (0, 0), (0.6, 0)]], "3": [[(0, 1), (0.6, 1), (0.6, 0), (0, 0)], [(0.1, 0.5), (0.6, 0.5)]],
    "4": [[(0, 1), (0, 0.5), (0.6, 0.5)], [(0.45, 1), (0.45, 0)]], "5": [[(0.6, 1), (0, 1), (0, 0.5), (0.6, 0.5), (0.6, 0), (0, 0)]],
    "6": [[(0.6, 1), (0, 1), (0, 0), (0.6, 0), (0.6, 0.5), (0, 0.5)]], "7": [[(0, 1), (0.6, 1), (0.2, 0)]],
    "8": [[(0, 0), (0.6, 0), (0.6, 1), (0, 1), (0, 0)], [(0, 0.5), (0.6, 0.5)]], "9": [[(0.6, 0.5), (0, 0.5), (0, 1), (0.6, 1), (0.6, 0), (0, 0)]],
    "W": [[(0, 1), (0.12, 0), (0.3, 0.6), (0.48, 0), (0.6, 1)]], "E": [[(0.6, 1), (0, 1), (0, 0), (0.6, 0)], [(0, 0.5), (0.45, 0.5)]],
    "T": [[(0, 1), (0.6, 1)], [(0.3, 1), (0.3, 0)]], "S": [[(0.6, 1), (0, 1), (0, 0.5), (0.6, 0.5), (0.6, 0), (0, 0)]],
    "N": [[(0, 0), (0, 1), (0.6, 0), (0.6, 1)]], "D": [[(0, 0), (0, 1), (0.4, 1), (0.6, 0.7), (0.6, 0.3), (0.4, 0), (0, 0)]],
    "J": [[(0.6, 1), (0.6, 0), (0, 0), (0, 0.3)]], "P": [[(0, 0), (0, 1), (0.6, 1), (0.6, 0.5), (0, 0.5)]],
    "V": [[(0, 1), (0.3, 0), (0.6, 1)]], "C": [[(0.6, 1), (0, 1), (0, 0), (0.6, 0)]],
    "O": [[(0.1, 0), (0.5, 0), (0.6, 0.2), (0.6, 0.8), (0.5, 1), (0.1, 1), (0, 0.8), (0, 0.2), (0.1, 0)]],
    "L": [[(0, 1), (0, 0), (0.6, 0)]], "H": [[(0, 0), (0, 1)], [(0.6, 0), (0.6, 1)], [(0, 0.5), (0.6, 0.5)]],
    "I": [[(0.3, 0), (0.3, 1)]], "/": [[(0, 0), (0.6, 1)]], "+": [[(0, 0.5), (0.6, 0.5)], [(0.3, 0.2), (0.3, 0.8)]],
    ".": [[(0.25, 0), (0.35, 0.05)]],
}
# textured props: material -> (Poly Haven set, tile size in m, brightness)
PROP_TEX = {"Asphalt": ("asphalt_02", 2.5, 0.45), "SteelPlate": ("metal_plate", 1.0, 0.85), "Plywood": ("plywood", 1.2, 0.8),
            "Timber": ("rough_wood", 0.8, 0.75), "TimberSurvey": ("rough_wood", 0.8, 0.75)}
# walked and driven surfaces with their own texture laid once over them (worn in by make_trench):
# material name -> kind ("deck" or "plate"), base material (PROP_MATS / PROP_TEX), size (m), seed
SURFACES = {}
# model files, referenced (any units and up axis: fitted in finish to this longest side, Z up, standing)
BRICKS = ("/opt/omniverse/data/assets/Bricks/Brick_Red_LowPoly.usdz", "/opt/omniverse/data/assets/Bricks/Brick.usdz")
PUMP_MODEL = "/opt/omniverse/data/assets/Pumps/Water_Pump.usdz"      # a 3" trash pump; "WaterSide" is the pump end
MODEL_LENGTH = {**{b: 0.215 for b in BRICKS}, PUMP_MODEL: 0.65}
# murky trench water for RTX (vMaterials MDL); the plain Water colour is the fallback elsewhere
WATER_MDL = ("/opt/omniverse/data/packs/vMaterials_2_4_0/Materials/vMaterials_2/Liquids/Water_Murky_Perlinwaves.mdl",
             "Water_Murky_Perlinwaves_Rusty_Lake")
# spray paint over a texture: colour, blobs per tile, stroke marks per tile
PROP_SPRAY = {"TimberSurvey": ((1.0, 0.08, 0.45), 5, 0)}


CAM_FOCAL, CAM_APERTURE = 18.0, 20.955                   # preview cameras (mm), 16:9
TARP_SHARE = 0.5                 # chance a pipe stack is sheeted
PULLED_OUT = (0.15, 0.6)         # how far (m) a length on an open stack has been dragged along it
FITTINGS = (5, 12)               # how many fittings a pallet has left (fewest, most)
SPILLED = 0.12                   # chance a fitting has been knocked off onto the ground
TARP_STEP = 0.04                 # tarp mesh spacing (m)
TARP_SAMPLE = 2                  # surface samples per mesh step under it, each way


def fit_model(path, length):
    """A transform taking a model file to its longest side `length` m along x, Z up, standing on the
    origin (envirogen's, measured once per file)."""
    from envirogen.usd import fit_model as fit
    return fit(path, length)



def model_part(path, word):
    """Bounds (lo, hi) in fitted metres (fit_model with MODEL_LENGTH) of a model's meshes whose path
    has `word` in it."""
    from pxr import Usd, UsdGeom
    M = fit_model(path, MODEL_LENGTH[path])
    st = Usd.Stage.Open(path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    pts = [M.Transform(cache.ComputeWorldBound(p).ComputeAlignedRange().GetCorner(k))
           for p in st.Traverse() if p.IsA(UsdGeom.Mesh) and word in str(p.GetPath()) for k in range(8)]
    pts = np.array([tuple(p) for p in pts])
    return pts.min(0), pts.max(0)


def frame(t2):
    """Rotation with x along the plan direction t2, y to its left, z up."""
    t = Vector((t2[0], t2[1], 0.0)).normalized()
    n = Vector((-t.y, t.x, 0.0))
    return Matrix((t, n, Vector((0, 0, 1)))).transposed()


class Parts:
    """Geometry for one object, a material per face."""

    def __init__(self):
        self.bm = bmesh.new()
        self.mats = []

    def _tag(self, verts, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        mi = self.mats.index(mat)
        for f in {f for v in verts for f in v.link_faces}:
            f.material_index = mi

    def box(self, c, size, R=None, mat="Timber", uv=False):
        """uv: map one texture once over the box's top (u along its x, v along y), not box-tiled."""
        M = Matrix.Translation(Vector(c)) @ (R or Matrix.Identity(3)).to_4x4() @ Matrix.Diagonal((*size, 1.0))
        verts = bmesh.ops.create_cube(self.bm, size=1.0, matrix=M)["verts"]
        self._tag(verts, mat)
        if uv:
            layer = self.bm.loops.layers.uv.get("st") or self.bm.loops.layers.uv.new("st")
            Mi = M.inverted()
            for f in {f for v in verts for f in v.link_faces}:
                for lp in f.loops:
                    q = Mi @ lp.vert.co
                    lp[layer].uv = (q.x + 0.5, q.y + 0.5)

    def cyl(self, p0, p1, r, mat, segs=16, caps=True):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        q = Vector((0, 0, 1)).rotation_difference(d.normalized())
        M = Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4()
        v = bmesh.ops.create_cone(self.bm, cap_ends=caps, cap_tris=False, segments=segs, radius1=r, radius2=r,
                                  depth=d.length, matrix=M)["verts"]
        self._tag(v, mat)
        for f in {f for x in v for f in x.link_faces}:
            f.smooth = len(f.verts) == 4                       # round sides smooth, end caps flat

    def sweep(self, pts, profile, mat, caps=True, scale=None, smooth=True):
        """A profile (list of (side, up) offsets) swept along points; scale(k) sizes ring k."""
        pts = [Vector(p) for p in pts]
        rings = []
        for k, p in enumerate(pts):
            sc = scale(k) if scale else 1.0
            t = (pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]).normalized()
            up = Vector((0, 0, 1)) if abs(t.z) < 0.95 else Vector((1, 0, 0))
            side = t.cross(up).normalized()
            nrm = side.cross(t)
            rings.append([self.bm.verts.new(p + side * u * sc + nrm * v * sc) for u, v in profile])
        m = len(profile)
        new = [v for r in rings for v in r]
        for a, b in zip(rings[:-1], rings[1:]):
            for j in range(m):
                self.bm.faces.new((a[j], a[(j + 1) % m], b[(j + 1) % m], b[j])).smooth = smooth
        if caps:
            self.bm.faces.new(rings[0][::-1])
            self.bm.faces.new(rings[-1])
        self._tag(new, mat)

    def _mi(self, mat):
        if mat not in self.mats:
            self.mats.append(mat)
        return self.mats.index(mat)

    @staticmethod
    def frames(pts):
        """Tangents and a side vector carried along a path without twisting (parallel transport)."""
        n = len(pts)
        T = [(pts[min(k + 1, n - 1)] - pts[max(k - 1, 0)]).normalized() for k in range(n)]
        ref = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((1, 0, 0))
        S = [T[0].cross(ref).normalized()]
        for k in range(1, n):
            s = T[k - 1].rotation_difference(T[k]) @ S[-1]
            S.append((s - T[k] * s.dot(T[k])).normalized())
        return T, S

    def _skin(self, rings, mat_of, caps):
        m = len(rings[0])
        for k, (a, b) in enumerate(zip(rings[:-1], rings[1:])):
            mi = self._mi(mat_of(k))
            for j in range(m):
                f = self.bm.faces.new((a[j], a[(j + 1) % m], b[(j + 1) % m], b[j]))
                f.material_index, f.smooth = mi, True
        if caps:
            for f, k in ((self.bm.faces.new(rings[0][::-1]), 0), (self.bm.faces.new(rings[-1]), len(rings) - 2)):
                f.material_index = self._mi(mat_of(k))

    def tube(self, pts, r, mat, segs=8, caps=True):
        """A round tube along a bending path (no twist at bends, unlike sweep). r: a radius, or one per
        point (two points at one place step it); mat: a material, or mat(k) for the stretch from point
        k to k + 1."""
        pts = [Vector(p) for p in pts]
        T, S = self.frames(pts)
        ang = [2 * math.pi * j / segs for j in range(segs)]
        radii = np.broadcast_to(np.asarray(r, float), (len(pts),))
        rings = [[self.bm.verts.new(p + s * (rr * math.cos(q)) + s.cross(t) * (rr * math.sin(q))) for q in ang]
                 for p, t, s, rr in zip(pts, T, S, radii)]
        self._skin(rings, mat if callable(mat) else (lambda k: mat), caps)

    def ribbon(self, pts, width, roll, mat, repeat, front=1):
        """A thin film (one sheet: give it a thin-walled, double-sided material) along a path, its
        width upright where roll is 0, turned roll[k] about the path at point k; width: one, or one
        per point. UV "st": u along it (1 per `repeat` m), v across; the sheet faces (and its print
        reads forwards from) the right of the way it runs for front 1, the left for -1."""
        pts = [Vector(p) for p in pts]
        T, S = self.frames(pts)
        widths = np.broadcast_to(np.asarray(width, float), (len(pts),))
        arc = np.r_[0, np.cumsum([(b - a).length for a, b in zip(pts[:-1], pts[1:])])]
        uvl = self.bm.loops.layers.uv.get("st") or self.bm.loops.layers.uv.new("st")
        mi = self._mi(mat)
        rings = []
        for p, t, s, q, w in zip(pts, T, S, roll, widths):
            up = s.cross(t)
            up = up * math.cos(q) - s * math.sin(q)
            rings.append((self.bm.verts.new(p - up * (w / 2)), self.bm.verts.new(p + up * (w / 2))))
        for k, (a, b) in enumerate(zip(rings[:-1], rings[1:])):
            # (bottom, top) of ring k then k + 1: this winding faces -s; reversed, +s
            quad = [(a[1], 1, k), (a[0], 0, k), (b[0], 0, k + 1), (b[1], 1, k + 1)]
            if front < 0:
                quad = quad[::-1]
            f = self.bm.faces.new([v for v, _, _ in quad])
            f.material_index, f.smooth = mi, True
            for lp, (_, v, kk) in zip(f.loops, quad):
                lp[uvl].uv = (front * arc[kk] / repeat, v)

    def add_bm(self, other, mat):
        """Append another bmesh (freed), all of it in one material."""
        me = bpy.data.meshes.new("tmp")
        other.to_mesh(me)
        other.free()
        before = len(self.bm.verts)
        self.bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        self.bm.verts.ensure_lookup_table()
        self._tag([self.bm.verts[i] for i in range(before, len(self.bm.verts))], mat)

    def to_object(self, name, materials, parent, recalc=True):
        me = bpy.data.meshes.new(name)
        if recalc:
            bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in self.mats:
            me.materials.append(materials(m))
        boxed_mat = lambda m: m in PROP_TEX
        if any(boxed_mat(m) for m in self.mats) and len(me.polygons):
            uv = me.uv_layers.get("st") or me.uv_layers.new(name="st")
            old = np.zeros(len(me.loops) * 2); uv.data.foreach_get("uv", old); old = old.reshape(-1, 2)
            co = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
            nrm = np.zeros(len(me.polygons) * 3); me.polygons.foreach_get("normal", nrm); nrm = nrm.reshape(-1, 3)
            mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi)
            cnt = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", cnt)
            lv = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv)
            face = np.repeat(np.arange(len(me.polygons)), cnt)
            ax = np.abs(nrm).argmax(1)[face]
            tile = np.array([PROP_TEX.get(m, ("", 1.0))[1] for m in self.mats])[mi][face]
            p = co[lv]
            u = np.where(ax == 0, p[:, 1], p[:, 0]) / tile
            v = np.where(ax == 2, p[:, 1], p[:, 2]) / tile
            boxed = np.array([boxed_mat(m) for m in self.mats])[mi][face]   # pipes keep their own UVs
            uv.data.foreach_set("uv", np.where(boxed[:, None], np.c_[u, v], old).ravel())
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = parent
        return ob


def text_bm(body, size, M):
    """Lettering as a bmesh (Blender's built-in font, centred), placed by the 4x4 matrix M: its x
    along the line, y up the board, z out of it."""
    cu = bpy.data.curves.new("text", "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y, cu.extrude = body, size, "CENTER", "CENTER", 0.0015
    ob = bpy.data.objects.new("text", cu)
    bpy.context.scene.collection.objects.link(ob)
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    bmesh.ops.transform(bm, matrix=M, verts=bm.verts)
    return bm


def chainage(ch):
    """Survey chainage: 47.3 m -> 0+047."""
    m = round(ch)
    return f"{m // 1000}+{m % 1000:03d}"


def marker(parts, body, size, M, fit=None):
    """Marker-pen lettering (text_bm) into parts, shrunk to `fit` m long if it would be longer."""
    bm = text_bm(body, size, Matrix.Identity(4))
    xs = [v.co.x for v in bm.verts]
    k = min(1.0, fit / max(max(xs) - min(xs), 1e-6)) if fit and xs else 1.0
    bmesh.ops.transform(bm, matrix=M @ Matrix.Scale(k, 4), verts=bm.verts)
    parts.add_bm(bm, "SignPaint")


def write_up(parts, mid, R, size, front, side, length, half=0.025):
    """Lines of marker up a square peg or stake (centre `mid`, rotation R: x the face to write on,
    z up its length): `front` on its x face, `side` on its y face, each line reading upwards and
    at most `length` long."""
    R4 = R.to_4x4()
    faces = ((front, Matrix(((0, 0, 1), (0, -1, 0), (1, 0, 0))).transposed(), Vector((half + 0.0012, 0, 0)), Vector((0, -1, 0))),
             (side, Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0))).transposed(), Vector((0, half + 0.0012, 0)), Vector((1, 0, 0))))
    for lines, F, at, up in faces:
        for k, body in enumerate(lines):
            shift = up * ((((len(lines) - 1) / 2) - k) * 1.15 * size)          # first line on top
            M = Matrix.Translation(mid) @ R4 @ Matrix.Translation(at + shift) @ F.to_4x4()
            marker(parts, body, size, M, length)


def circle(r, n=12, sx=1.0, sy=1.0):
    return [(r * sx * math.cos(2 * math.pi * k / n), r * sy * math.sin(2 * math.pi * k / n)) for k in range(n)]


BOOT_LUG = 0.012             # m between a work boot's sole lugs


def boot_print(u, v, foot, px):
    """A cleated boot sole and heel, 0..1, at (u, v) m along and across the foot from its middle;
    foot -1 / 1 left or right; px the pixel size (m), so the cleats never alias."""
    v = v + foot * 0.012 * (u > 0.02)                                  # the ball turns out a little
    sole = ((u - 0.04) / 0.105) ** 2 + (v / 0.05) ** 2
    heel = ((u + 0.1) / 0.045) ** 2 + (v / 0.042) ** 2
    lug = max(BOOT_LUG, 4 * px)
    cleats = 1 - (0.3 if lug == BOOT_LUG else 0.1) * (0.5 + 0.5 * np.sin(u * 2 * math.pi / lug))   # faint if coarse
    return smoothstep(1.05, 0.85, np.minimum(sole, heel)) * cleats


class Site(SitePlan):
    """The planned site, built: objects on the final surface, cameras and the paint decal."""

    def __init__(self, digs, a, rng, tube):
        super().__init__(digs, a, rng)
        self.tube = tube
        SURFACES.clear()

    def views(self, bvh, made_pipes, focal=CAM_FOCAL, aperture=CAM_APERTURE):
        """Preview cameras framing what was placed: [(name, eye, target)] in stage metres. Each looks
        back at its subject from the open side, far enough off to fit it in frame, and swings round
        until nothing (spoil, walls) is in the way."""
        half_fov = math.atan(aperture / 2 / focal) * 9 / 16        # fit in the shorter (16:9) side
        cen = np.vstack([d.centre for d in self.digs])

        def ground(x, y):
            hit = bvh.ray_cast(Vector((x, y, 10.0)), Vector((0, 0, -1)))
            return hit[0].z if hit[0] is not None else 0.0

        def outward(p):
            q = cen[int(np.argmin(np.linalg.norm(cen - p, axis=1)))]
            v = np.asarray(p, float) - q
            return v / (np.linalg.norm(v) + 1e-9)

        # what stands on the ground and can block a view: (centre, radius, height above ground)
        solid = [(c[1].centre[int(np.argmin(np.abs(c[1].s - c[2])))], c[3], 1.1 if c[0] == "walkway" else 0.1)
                 for c in self.crossings]
        for c, t, _ in self.stocks:
            solid += [(c + t * u, 0.6, 0.6) for u in np.linspace(-2.8, 2.8, 5)]
        solid += [(p[0], 0.8, 0.6) for p in self.pallets] + [(c, r, 0.9) for c, r in self.piles]
        if self.pump:
            solid.append((self.pump["pos"], 0.5, 0.7))
        solid += [(xy, *REF_SIZE.get(asset, (0.3, 0.5))) for asset, xy, *_ in self.ref_plan]
        solid += [(b[0], 0.9, 1.0) for b in self.boards] + [(p[0], 0.15, 0.5) for p in self.pegs]
        solid += [(p[0], 0.2, 0.9) for p in self.stakes]
        solid = [(np.asarray(p, float)[:2], r, ground(*p[:2]) + h) for p, r, h in solid]

        def blocked(target, ray, dist):
            if bvh.ray_cast(target + ray * 0.1, ray, dist)[0] is not None:
                return True
            mine = [np.linalg.norm(p - np.array(target[:2])) < r for p, r, _ in solid]
            for k in np.linspace(0.3, dist, 40):
                q = target + ray * k
                for (p, r, top), skip in zip(solid, mine):
                    if not skip and q.z < top and np.linalg.norm(p - np.array(q[:2])) < r:
                        return True
            return False

        out = []

        def frame_it(name, c, r, away, elev, z=None, dist=None):
            target = Vector((float(c[0]), float(c[1]), ground(*c) if z is None else z))
            dist = dist or max(r / math.tan(half_fov), 1.5)
            base = math.atan2(away[1], away[0]) + 0.6                # oblique, not square on
            first = None
            for swing in (0.0, 0.5, -0.5, 1.0, -1.0, 1.6, -1.6, 2.4):
                ang = base + swing
                ray = Vector((math.cos(ang) * math.cos(elev), math.sin(ang) * math.cos(elev), math.sin(elev)))
                eye = target + ray * dist
                first = first or eye
                if not blocked(target, ray, dist):
                    out.append((name, eye, target))
                    return
            out.append((name, first, target))

        reach = max(max(d.tops[1].max(), d.tops[-1].max()) for d in self.digs) + 1.0
        lo, hi = cen.min(0) - reach, cen.max(0) + reach
        half_w = math.atan(aperture / 2 / focal)
        elev = math.radians(50)
        span = hi - lo                                               # fit both ways, the far side foreshortened
        fit = max(span[0] / 2 / math.tan(half_w), span[1] * math.sin(elev) / 2 / math.tan(half_fov))
        frame_it("overview", (lo + hi) / 2, 0, (-math.sin(0.6), -math.cos(0.6)), elev, dist=fit * 1.05)   # from due south
        for k, (c, t, _) in enumerate(self.stocks):                # each laydown whole, from behind it
            frame_it(f"laydown{k}", c, 7.0, outward(c), math.radians(35))
        if self.stocks:
            c, t, _ = self.stocks[0]
            end = c + t * 1.5                                      # the near end and the tarp, not all 6 m
            frame_it("stock", end, 1.8, outward(end), math.radians(30))
        if self.pallets:
            frame_it("fittings", self.pallets[0][0], 1.0, outward(self.pallets[0][0]), math.radians(35))
        if self.yard:                                 # the row of piles and their signs, from the trench side
            mid = np.mean([y["c"] for y in self.yard], axis=0)
            half = max(np.linalg.norm(y["c"] - mid) + y["e"] * y["r"] for y in self.yard)
            frame_it("yard", mid, half + 0.8, -self.yard[0]["n"], math.radians(22),
                     dist=(half + 0.8) / math.tan(math.atan(aperture / 2 / focal)))   # a row: fit it across
            if "sign" in self.yard[0]:
                p, gz = self.yard[0]["sign"]
                frame_it("yard_sign", p, 0.7, -self.yard[0]["n"], math.radians(12), gz + 0.8)
        if self.pump:
            frame_it("pump", self.pump["pos"], 1.2, self.pump["dir"], math.radians(30))
        if self.puddle and len(self.puddle["cells"]):  # down into the trench, along it, onto the water
            d = self.puddle["dig"]
            i = int(np.argmin(np.abs(d.s - self.puddle["s"])))
            frame_it("water", d.centre[i], self.a.width * 2.5, d.tangent[i], math.radians(50), self.puddle["z"])
        framed = set()
        for c in self.crossings:                      # the first of each kind
            kind, d, s = c[:3]
            if kind in framed:
                continue
            framed.add(kind)
            i = int(np.argmin(np.abs(d.s - s)))
            frame_it(kind, d.centre[i], c[3] + 0.5, d.tangent[i] + d.normal[i] * d.work, math.radians(30))
        if self.boards:
            p = self.boards[0][0]
            frame_it("profile_board", p, 0.95, -outward(p), math.radians(15), ground(*p) + 0.8)  # from the trench: its writing
        if self.pegs:                                 # from the trench side: the face written on
            p, _, toward, _ = self.pegs[len(self.pegs) // 2]
            frame_it("peg", p, 0.45, np.asarray(toward), math.radians(25), ground(*p) + 0.2)
        if self.stakes:                               # the line set out ahead, from the end of the dig
            p, t, _ = self.stakes[min(1, len(self.stakes) - 1)]
            frame_it("stakeout", p, 1.5, -np.asarray(t), math.radians(12), ground(*p) + 0.5)
        for d in sorted((d for d in self.digs if d.fill), key=lambda d: -d.fill[1])[:1]:   # from on the fill, down its face
            e, L = d.fill[:2]
            into = 1 if e == 0 else -1                       # along the run, from the fill into the open part
            s = (L if e == 0 else d.length - L) + into * 0.5 * self.a.depth / math.tan(math.radians(FILL_REPOSE))
            i = int(np.argmin(np.abs(d.s - s)))
            frame_it("backfill", d.centre[i], 2.4, -d.tangent[i] * into + 0.3 * d.normal[i] * d.work,
                     math.radians(40), -0.4 * self.a.depth)
        for base, top, rest, n in getattr(self, "made_ladders", [])[:1]:   # from across the trench, the whole ladder
            mid = (base + top) / 2
            frame_it("ladder", np.array(mid[:2]), 1.6, -np.asarray(n), math.radians(20), mid.z)
        if self.barrier:                              # a post in the middle of the longest line, from outside
            q = max(self.barrier, key=lambda b: len(b["posts"]))["posts"]
            p = q[len(q) // 2]
            frame_it("barrier", p, 1.6, outward(p), math.radians(12), ground(*p) + 0.75)
        for name, (p, q) in getattr(self, "tape_spots", {}).items():
            frame_it(name, p, 0.22, outward(p), math.radians(15), q.z)
        feats = (self.scene or {}).get("features", {})  # the scene the site sits in
        if "swale" in feats:                          # along the swale, through the dig
            sw = feats["swale"]
            frame_it("scene_swale", sw["o"], sw["width"] * 0.7, sw["u"] + 0.2 * sw["v"], math.radians(12))
        if "verge" in feats:                          # along the road, from the berm
            vg = feats["verge"]
            p = vg["o"] + vg["v"] * vg["road_side"] * (vg["kerb"] + KERB)
            frame_it("scene_verge", p, 5.0, vg["u"] - 0.5 * vg["v"] * vg["road_side"], math.radians(14), -ROAD_DOWN)
        if self.barrier:                              # a span against the sun, to see it glow through
            sun = np.array(PREVIEW_SUN[:2]) / np.linalg.norm(PREVIEW_SUN[:2])
            spans = [(q[k], q[k + 1]) for b in self.barrier for q in [b["posts"]] for k in range(len(q) - 1)
                     if k not in b["snapped"]]
            q0, q1 = max(spans, key=lambda e: abs(np.cross((e[1] - e[0]) / np.linalg.norm(e[1] - e[0]), sun)))
            mid = (q0 + q1) / 2
            frame_it("tape_backlit", mid, 0.9, sun, math.radians(4), ground(*mid) + 0.75)
        for q in made_pipes:                          # the survey paint that survived, on undug ground
            if q["role"] == "crossing" and "path" in q:
                path = np.asarray(q["path"])[:, :2]
                ef = [self.edge_fields(path, d) for d in self.digs]
                b = np.min([f["beyond"] for f in ef], axis=0)
                nearest = np.argmin([f["beyond"] for f in ef], axis=0)
                work = np.array([ef[j]["side"][i] == self.digs[j].work for i, j in enumerate(nearest)])
                ok = np.nonzero((b > 1.0) & (b < 3.5) & work)[0]      # off the spoil side, where it is buried
                if len(ok):
                    p = path[ok[len(ok) // 2]]
                    frame_it("survey", p, 1.6, outward(p), math.radians(55))
                    break
        seen = set()                                  # where laid pipes join (a tee, a cross) or one rides over another
        for q in made_pipes:
            if q["role"] != "laid":
                continue
            for how, xyz in q.get("joins", []):
                if how not in seen:
                    seen.add(how)
                    frame_it(f"pipe_{how}", np.array(xyz[:2]), self.a.width * 1.4, outward(np.array(xyz[:2])),
                             math.radians(60), xyz[2])
        first = {}                                    # one view per kind of service crossing the site
        for q in made_pipes:
            if q["role"] == "crossing" and "path" in q:
                first.setdefault(q["kind"], q)
        for k, p in enumerate(first.values()):
            path = np.asarray(p["path"])
            j = int(np.argmin(np.linalg.norm(path[:, None, :2] - cen[None], axis=2).min(1)))
            i = int(np.argmin(np.linalg.norm(cen - path[j, :2], axis=1)))
            along = next(d.tangent[int(np.argmin(np.linalg.norm(d.centre - cen[i], axis=1)))] for d in self.digs
                         if np.linalg.norm(d.centre - cen[i], axis=1).min() < 1e-6)
            frame_it(f"service{k}", path[j, :2], self.a.width * 1.5, along, math.radians(35), float(path[j, 2]))
        return out

    # --- after meshing ----------------------------------------------------------------
    def kit_at(self, xy, r):
        """Whether a SimReady item stands on the ground within r m of xy (its footprint added)."""
        return any(dz == 0.0 and np.linalg.norm(np.asarray(q) - xy) < r + REF_SIZE.get(asset, (0.3,))[0]
                   for asset, q, _, dz in self.ref_plan)

    def board_writing(self, pb, p, t, gz, laid, rng):
        """A surveyor's marker on a profile board's face towards the trench: the chainage and the pipe
        (service code, size in mm) on the left, the centre line over the nail, the drop from the
        board's top to the pipe's invert on the right. Hand set: a little off level, off centre."""
        d = min(self.digs, key=lambda d: np.linalg.norm(d.centre - p, axis=1).min())
        i = int(np.argmin(np.linalg.norm(d.centre - p, axis=1)))
        facing = t * (1 if np.dot(d.centre[i] - p, t) > 0 else -1)          # towards the trench
        right = np.array([-facing[1], facing[0]])                         # a reader's right
        at_end = d.s[i] > d.length / 2
        ch = round(self.chain(d, d.length if at_end else 0.0))
        code = SERVICE_CODE.get(laid["kind"], "") if laid else ""
        dia = f"{code}{round(laid.get('diameter', self.a.pipe_diameter) * 1000)}" if laid else ""
        drop = 0.93 + self.a.depth - (0.1 if laid else 0.0)              # board top to the pipe's invert
        face = Vector((p[0], p[1], gz + 0.85)) + Vector((*facing, 0)) * 0.0136
        tilt = Matrix.Rotation(rng.uniform(-0.03, 0.03), 4, Vector((*facing, 0)))
        R = Matrix(((right[0], 0, facing[0]), (right[1], 0, facing[1]), (0, 1, 0))).to_4x4()
        items = [(f"CH 0+{ch:03d}", -0.48, 0.03), (dia, -0.48, -0.035), ("CL", 0.0, -0.035),
                 ("TO INV", 0.5, 0.03), (f"{drop:.2f}", 0.5, -0.035)]
        for text, x, y in items:
            if not text:
                continue
            off = Vector((*(right * (x + rng.uniform(-0.03, 0.03))), y))
            M = Matrix.Translation(face + off) @ tilt @ R
            pb.add_bm(text_bm(text, 0.052, M), "SignPaint")
        tick = face + Vector((0, 0, 0.033))                               # the centre line: a tick up to the nail
        pb.box(tuple(tick + Vector((*facing, 0)) * 0.0005), (0.002, 0.004, 0.055),
               Matrix(((facing[0], right[0], 0), (facing[1], right[1], 0), (0, 0, 1))), "SignPaint")

    def build_ladders(self, ground, made_pipes, mats, root):
        """Aluminium single ladders: feet on the floor beside the laid pipe, resting on the work-side
        lip and standing LADDER_ABOVE past it, the shortest stock length that does. Clear of existing
        services through the walls. self.made_ladders: (foot, top, rest) points for the cameras."""
        self.made_ladders = []
        if not self.ladders:
            return
        rng = np.random.default_rng(self.a.seed * 31 + 5)
        crossing = [np.asarray(q["path"])[:, :2] for q in made_pipes if q["role"] == "crossing" and "path" in q]
        laid = [(np.asarray(q["path"])[:, :2], q.get("diameter", self.a.pipe_diameter) / 2)
                for q in made_pipes if q["role"] == "laid" and "path" in q]
        lp = Parts()
        for d, s0 in self.ladders:
            w = d.work
            for ds in (0.0, 0.6, -0.6, 1.2, -1.2, 1.8, -1.8):          # a service through the wall: shuffle along
                s = min(max(s0 + ds, 0.5), d.length - 0.5)
                i = int(np.argmin(np.abs(d.s - s)))
                c = d.centre[i]
                if not any(np.linalg.norm(p - c, axis=1).min() < 0.75 for p in crossing):
                    break
            else:
                continue
            t, n = d.tangent[i], d.normal[i] * w
            pipe_r = max([r for p, r in laid if np.linalg.norm(p - c, axis=1).min() < d.width] or [0.0])
            low = pipe_r + 0.1 if pipe_r else -d.half[-w][i] + 0.12
            lean_to = d.half[w][i] + d.batter[w][i] + 0.5 * d.slump[w][i]
            fo = float(np.clip(lean_to - 0.27 * self.a.depth, low, d.half[w][i] - 0.08))
            F = c + n * fo + t * rng.uniform(-0.05, 0.05)
            zF = ground(*F)
            # what it rests on: the highest line out of the foot over the wall and lip
            cs = np.arange(fo + 0.08, d.tops[w][i] + 0.6, 0.02)
            zs = np.array([ground(*(F + n * (q - fo))) for q in cs])
            k = int(np.argmax((zs - zF) / (cs - fo)))
            da, dz = cs[k] - fo, zs[k] - zF
            u = Vector((n[0] * da, n[1] * da, dz)).normalized()
            off = Vector((-n[0] * u.z, -n[1] * u.z, (u.x * n[0] + u.y * n[1])))   # off the wall, into the trench
            need = (dz + LADDER_ABOVE) / max(u.z, 0.2)
            L = next((x for x in LADDER_LENGTHS if x >= need), LADDER_LENGTHS[-1])
            yaw = Matrix.Rotation(rng.uniform(-0.04, 0.04), 3, off)        # not quite square to the wall
            u = yaw @ u
            tv = (yaw @ Vector((t[0], t[1], 0.0))).normalized()
            side = tv.cross(u).normalized()                                # right-handed: boxes keep their normals
            R = Matrix((tv, u, side)).transposed()
            base = Vector((F[0], F[1], zF + 0.02)) + off * 0.035
            for sgn in (-1, 1):                                            # stiles, muddy at the foot
                p0 = base + tv * sgn * LADDER_W / 2
                lp.box(p0 + u * (LADDER_MUD / 2), (0.026, LADDER_MUD, 0.07), R, "LadderMud")
                lp.box(p0 + u * ((LADDER_MUD + L) / 2), (0.026, L - LADDER_MUD, 0.07), R, "Aluminium")
                lp.box(p0 - u * 0.01, (0.05, 0.06, 0.09), R, "LadderFoot")
            for r in np.arange(0.27, L - 0.1, LADDER_RUNG):                # rungs
                q = base + u * float(r)
                lp.cyl(q - tv * LADDER_W / 2, q + tv * LADDER_W / 2, 0.016, "LadderMud" if r < LADDER_MUD else "Aluminium", 8)
            rest = Vector((F[0] + n[0] * da, F[1] + n[1] * da, zs[k]))
            self.made_ladders.append((base, base + u * L, rest, n))
        if self.made_ladders:
            lp.to_object("Ladders", mats, root)

    def build(self, bvh, materials, made_pipes, pipe_mat):
        """The objects, on the final surface. materials(name) gives a Blender material."""
        a, rng = self.a, self.rng
        root = bpy.data.objects.new("Site", None)
        bpy.context.scene.collection.objects.link(root)

        def ground(x, y):
            hit = bvh.ray_cast(Vector((x, y, 10.0)), Vector((0, 0, -1)))
            return hit[0].z if hit[0] is not None else 0.0

        def mats(name):
            pipeish = name.startswith(("Pipe", "Fitting")) and name not in PROP_MATS
            return pipe_mat(name) if pipeish else materials(name)

        # road plates and the walkway
        for c in self.crossings:
            if len(c) < 7:
                continue
            kind, d, s, half_across, half_along, pz, slope = c
            i = int(np.argmin(np.abs(d.s - s)))
            ctr, t, n = d.centre[i], d.tangent[i], d.normal[i]
            axis = Vector((*t, 0)) * (1 if t[0] * n[1] - t[1] * n[0] > 0 else -1)   # turning +n upwards

            def tilt(parts):
                bmesh.ops.rotate(parts.bm, verts=parts.bm.verts, cent=Vector((ctr[0], ctr[1], pz)),
                                 matrix=Matrix.Rotation(math.atan(slope), 3, axis))
            if kind == "plates":
                pt = Parts()
                count = max(1, round(2 * half_along / PLATE_L))
                for k in range(count):                                     # dropped side by side, not quite square
                    yaw = rng.uniform(-0.04, 0.04)
                    R = Matrix.Rotation(yaw, 3, "Z") @ frame(t)
                    cc = ctr + t * (k - (count - 1) / 2) * (PLATE_L + 0.01) + n * rng.uniform(-0.08, 0.08)
                    size = (PLATE_L - 0.02, 2 * half_across)
                    name = f"SteelPlate{len(SURFACES)}"
                    SURFACES[name] = {"kind": "plate", "base": "SteelPlate", "size": size, "seed": a.seed * 1000 + len(SURFACES)}
                    pt.box((cc[0], cc[1], pz + 0.0125), (*size, 0.025), R, name, uv=True)
                tilt(pt)
                pt.to_object("RoadPlates", mats, root)
            else:
                pt = Parts()
                R = frame(t)
                L = 2 * half_across
                z0 = pz
                for v in (-0.38, 0.38):                                        # bearers
                    cc = ctr + t * v
                    pt.box((cc[0], cc[1], z0 + 0.045), (0.045, L, 0.09), R)
                name = f"Deck{len(SURFACES)}"
                SURFACES[name] = {"kind": "deck", "base": "Plywood", "size": (0.9, L), "seed": a.seed * 1000 + len(SURFACES)}
                pt.box((ctr[0], ctr[1], z0 + 0.099), (0.9, L, 0.018), R, name, uv=True)
                for v in (-0.43, 0.43):                                        # handrails both sides
                    for w in (-1, 1):
                        p = ctr + t * v + n * w * (half_across - 0.12)
                        pt.box((p[0], p[1], z0 + 0.6), (0.045, 0.09, 1.0), R, "Timber")
                    for hz in (1.05, 0.6):
                        p = ctr + t * v
                        pt.box((p[0], p[1], z0 + hz), (0.045, L - 0.1, 0.09), R, "Timber")
                tilt(pt)
                pt.to_object("Walkway", mats, root)
        self.build_ladders(ground, made_pipes, mats, root)
        # pump, suction hose to the puddle, lay-flat discharge hose
        if self.pump:
            pp, dirv, d = self.pump["pos"], self.pump["dir"], self.pump["dig"]
            gz = ground(*pp)
            R = frame(dirv)                         # x points away from the trench
            if Path(PUMP_MODEL).exists():
                # the model, its pump end to the trench; suction in low on that end, discharge out on top
                wlo, whi = model_part(PUMP_MODEL, "WaterSide")
                alo, ahi = model_part(PUMP_MODEL, "")
                sx = 1.0 if (wlo[0] + whi[0]) > 0 else -1.0
                u = -sx * np.asarray(dirv)
                Ru = frame(u)
                self.refs.append((PUMP_MODEL, float(pp[0]), float(pp[1]), gz, math.degrees(math.atan2(u[1], u[0]))))
                base = Vector(pp.tolist() + [gz])
                wc = (wlo + whi) / 2
                inlet = base + Ru @ Vector((whi[0] if sx > 0 else wlo[0], wc[1], wlo[2] + 0.25 * (whi[2] - wlo[2])))
                outlet = base + Ru @ Vector((wc[0], wc[1], ahi[2] * 0.85))
            else:
                inlet = outlet = None
        if self.pump and inlet is None:
            pp, dirv, d = self.pump["pos"], self.pump["dir"], self.pump["dig"]
            gz = ground(*pp)
            R = frame(dirv)
            pm = Parts()
            fx, fy, fz = 0.6, 0.48, 0.5
            for sx in (-1, 1):                       # tubular roll frame
                for sy in (-1, 1):
                    a0 = Vector(pp.tolist() + [gz]) + R @ Vector((sx * fx / 2, sy * fy / 2, 0.02))
                    pm.cyl(a0, a0 + Vector((0, 0, fz)), 0.016, "PumpFrame", 8)
                for z in (0.02, fz):
                    a0 = Vector(pp.tolist() + [gz]) + R @ Vector((sx * fx / 2, -fy / 2, z))
                    pm.cyl(a0, a0 + R @ Vector((0, fy, 0)), 0.016, "PumpFrame", 8)
            for sy in (-1, 1):
                for z in (0.02, fz):
                    a0 = Vector(pp.tolist() + [gz]) + R @ Vector((-fx / 2, sy * fy / 2, z))
                    pm.cyl(a0, a0 + R @ Vector((fx, 0, 0)), 0.016, "PumpFrame", 8)
            base = Vector(pp.tolist() + [gz])
            pm.box(base + R @ Vector((0.08, 0, 0.2)), (0.3, 0.3, 0.28), R, "PumpBody")          # engine
            pm.box(base + R @ Vector((0.08, 0, 0.42)), (0.32, 0.26, 0.12), R, "PumpTank")       # fuel tank
            vol = base + R @ Vector((-0.17, 0, 0.18))
            pm.cyl(vol + R @ Vector((0, -0.1, 0)), vol + R @ Vector((0, 0.1, 0)), 0.13, "PumpBody", 20)   # volute
            inlet = vol + R @ Vector((-0.2, 0, -0.02))
            outlet = vol + R @ Vector((0.0, 0, 0.2))
            pm.cyl(vol + R @ Vector((-0.1, 0, -0.02)), inlet, 0.045, "PumpBody", 12)
            pm.cyl(vol + R @ Vector((0, 0, 0.1)), outlet, 0.045, "PumpBody", 12)
            pm.to_object("Pump", mats, root)
        if self.pump:
            pp, dirv, d = self.pump["pos"], self.pump["dir"], self.pump["dig"]
            # suction: from the inlet, over the lip, down the end ramp to the puddle
            i = int(np.argmin(np.abs(d.s - self.pump["s_p"])))
            goal = (self.pump["strainer"] if self.pump.get("strainer") is not None else d.centre[i]) \
                + d.normal[i] * rng.uniform(-0.1, 0.1)
            r = 0.045
            plan = resample(np.array([[inlet.x, inlet.y], goal.tolist()]), 0.08)
            pts = []
            for x, y in plan:
                pts.append([x, y, ground(x, y) + r])
            pts = np.array(pts)
            pts[0] = [inlet.x, inlet.y, inlet.z]
            k = 5
            pts[1:, 2] = np.maximum(pts[1:, 2], np.convolve(np.pad(pts[:, 2], k // 2, mode="edge"), np.ones(k) / k, "valid")[1:])
            hs = Parts()
            pts = resample(pts, 0.012)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            rib = lambda k: 1 + 0.07 * (0.5 + 0.5 * math.cos(2 * math.pi * arc[k] / 0.036)) ** 3   # spiral ribs
            hs.sweep(pts, circle(r, 14), "SuctionHose", scale=rib)
            end, prev = Vector(pts[-1]), Vector(pts[-2])
            hs.cyl(end, end + (end - prev).normalized() * 0.16, 0.06, "Strainer", 14)
            hs.to_object("SuctionHose", mats, root)
            # discharge: lay-flat hose snaking away from the trench along the ground
            lf = Parts()
            dir2 = np.array([dirv[0], dirv[1]])
            p0 = np.array([outlet.x, outlet.y])
            heading = math.atan2(dir2[1], dir2[0]) + rng.uniform(-0.6, 0.6)
            path = [p0]
            for _ in range(int(rng.uniform(6, 10) / 0.25)):
                heading += rng.gauss(0, 0.12)
                nxt = path[-1] + 0.25 * np.array([math.cos(heading), math.sin(heading)])
                if not (self.lo + 0.25 < nxt).all() or not (nxt < self.hi - 0.25).all():
                    break
                path.append(nxt)
            path = resample(np.array(path), 0.1)
            flat = [[x, y, ground(x, y) + 0.008] for x, y in path]
            flat[0][2] = outlet.z
            for kk in range(1, min(6, len(flat))):
                flat[kk][2] = max(flat[kk][2], outlet.z * (1 - kk / 6) + flat[kk][2] * kk / 6)
            lf.sweep(flat, circle(0.058, 10, 1.0, 0.14), "LayFlatHose")
            lf.to_object("LayFlatHose", mats, root)
        # the puddle: a flat sheet over the low floor cells
        if self.puddle and len(self.puddle["cells"]):
            g = self.grid
            wz = self.puddle["z"]
            cells = self.puddle["cells"]
            bm = bmesh.new()
            vid = {}
            res = g.res

            def v(ix, iy):
                if (ix, iy) not in vid:
                    vid[(ix, iy)] = bm.verts.new((g.lo[0] + ix * res, g.lo[1] + iy * res, wz))
                return vid[(ix, iy)]
            iy, ix = np.divmod(cells, g.nx)
            for x, y in zip(ix.tolist(), iy.tolist()):
                bm.faces.new((v(x, y), v(x + 1, y), v(x + 1, y + 1), v(x, y + 1)))
            # a closed body (murky water is coloured by what it holds): the sheet pushed down past the
            # floor, which hides the bottom
            top = list(bm.faces)
            ext = bmesh.ops.extrude_face_region(bm, geom=top, use_keep_orig=True)
            bmesh.ops.translate(bm, verts=[g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)], vec=(0, 0, -0.3))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            wp = Parts()
            wp.bm.free()
            wp.bm = bm
            wp._tag(list(bm.verts), "Water")
            ob = wp.to_object("Water", mats, root, recalc=False)
            uv = ob.data.uv_layers.new(name="st")
            co = np.zeros(len(ob.data.vertices) * 3); ob.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
            lv = np.zeros(len(ob.data.loops), np.int32); ob.data.loops.foreach_get("vertex_index", lv)
            uv.data.foreach_set("uv", co[lv, :2].ravel())
        # pipe stockpile on dunnage
        laid = next((p for p in made_pipes if p["role"] == "laid"), None)
        kind = laid["kind"] if laid else "pvc_blue"
        D = laid["diameter"] if laid else a.pipe_diameter
        pname = "Pipe" + "".join(w.capitalize() for w in kind.split("_"))
        for k_stock, (c, t, n1) in enumerate(self.stocks):
            R = frame(t)
            n = np.array([-t[1], t[0]])
            st = Parts()
            gz = max(ground(*(c + t * u + n * v)) for u in (-2.6, 0, 2.6) for v in (-0.4, 0.4))
            for u in (-2.4, 0.0, 2.4):                                  # dunnage across the stack
                p = c + t * u
                st.box((p[0], p[1], gz + 0.04), (0.09, n1 * (D + 0.012) + 0.25, 0.1), R)
            pitch = D + 0.012
            rows = [(n1, 0.0)] + ([(n1 - 1, 1)] if n1 > 1 else []) + ([(n1 - 2, 2)] if n1 > 2 else [])
            # some already taken off the top; an open stack has lengths pulled part way out
            keep = [list(range(count)) for count, _ in rows]
            for _ in range(rng.choice((0, 0, 1, 2, 3))):            # only off whichever row is on top
                top_row = max(r for r in range(len(rows)) if keep[r])
                if top_row == 0:
                    break
                keep[top_row].pop(rng.randrange(len(keep[top_row])))
            tarped = "tarp" in self.want and rng.random() < TARP_SHARE
            for (count, row), js in zip(rows, keep):
                z = gz + 0.09 + D / 2 + row * D * 0.866
                for j in js:
                    off = (j - (count - 1) / 2) * pitch
                    slide = rng.choice((-1, 1)) * rng.uniform(*PULLED_OUT) if not tarped and rng.random() < 0.25 else 0.0
                    q = c + n * off + t * (rng.uniform(-0.05, 0.05) + slide)
                    a0 = Vector((*(q - t * 3.0), z)); a1 = Vector((*(q + t * 3.0), z))
                    st.add_bm(self.tube(np.array([a0.lerp(a1, f) for f in np.linspace(0, 1, 7)]), D / 2, segs=24, wall=0.07), pname)
                    bell = a0 if (j + row) % 2 else a1                       # stacked socket-to-spigot
                    inward = (a1 - a0).normalized() * (1 if bell is a0 else -1)
                    st.add_bm(self.tube(np.array([bell - inward * 0.005, bell + inward * 0.06, bell + inward * 0.2]),
                                        D / 2 * 1.13, segs=24, wall=0.1), pname)
                    if row == 0:
                        for e in (a0, a1):                               # end caps on the bottom row
                            out = (e - (a0 + a1) / 2).normalized()
                            st.cyl(e - out * 0.01, e + out * 0.015, D / 2 * 1.04, "PipeCap", 18)
            stock_ob = st.to_object("PipeStock", mats, root)
            if tarped:                                              # sheeted end to end
                self.drape(stock_ob, ground, c, t, n1 * (D + 0.012) / 2 + 0.6, rng, mats, root, bvh, length=7.1)
        # fittings on a pallet: bends, tees, couplers, as they came off the truck and have been picked over
        for c, t in self.pallets:
            R = frame(t)
            n = np.array([-t[1], t[0]])
            gz = max(ground(*(c + t * u + n * v)) for u in (-0.55, 0.55) for v in (-0.45, 0.45))
            pl = Parts()
            deck = None
            if self.simready and "kit" in self.want:                    # a real pallet (1.0 x 1.2 m)
                pv = rng.choice(list(KIT["pallet"]))
                self.refs.append((pv, c[0], c[1], gz, math.degrees(math.atan2(t[1], t[0])) + 90))
                top = gz + REF_SIZE[pv][1]
                deck = (0.6, 0.5, top)                                   # not in this mesh: the tarp needs telling
            else:
                for v in (-0.45, 0.0, 0.45):                              # bearers
                    p = c + n * v
                    pl.box((p[0], p[1], gz + 0.05), (1.2, 0.1, 0.1), R)
                for u in np.linspace(-0.5, 0.5, 7):                       # deck boards
                    p = c + t * u
                    pl.box((p[0], p[1], gz + 0.11), (0.12, 1.0, 0.022), R)
                top = gz + 0.121
            # mostly the small stuff - reducers, tees and bends for the services and connections - tipped
            # out anyhow: lying on each other, sliding off the edge, one or two knocked onto the ground
            placed = []                                                   # on the deck: (u, v, reach, top)
            for _ in range(rng.randint(*FITTINGS)):
                r = D / 2 * rng.uniform(0.4, 0.7)
                k = rng.choices((0, 1, 2), weights=(3, 2, 3))[0]
                reach = (1.5, 2.3, 1.5)[k] * r                            # half its size, lying down
                if rng.random() < SPILLED:
                    w = rng.uniform(-0.4, 0.4)
                    u, v = (rng.choice((-1, 1)) * (0.6 + reach + rng.uniform(0.05, 0.25)), w) if rng.random() < 0.5 \
                        else (w, rng.choice((-1, 1)) * (0.5 + reach + rng.uniform(0.05, 0.25)))
                    if self.kit_at(c + t * u + n * v, reach):               # a pail there: off the other side
                        u, v = -u, -v
                    floor, on = ground(*(c + t * u + n * v)), False
                    if self.kit_at(c + t * u + n * v, reach):               # both sides taken: it stayed on
                        u, v, floor, on = u * 0.0, v * 0.0, top + 0.05, True
                else:
                    u, v = rng.uniform(-0.6 + reach, 0.6 - reach), rng.uniform(-0.5 + reach, 0.5 - reach)
                    floor = max((h for pu, pv, pr, h in placed if math.hypot(u - pu, v - pv) < 0.8 * (reach + pr)), default=top)
                    on = True
                tilt = rng.uniform(-0.12, 0.12) if floor == top or not on else rng.uniform(-0.45, 0.45)
                base = Vector((*(c + t * u + n * v), floor + r * 1.05 + 0.5 * reach * abs(math.sin(tilt))))
                if on:
                    placed.append((u, v, reach, base.z + r * 1.2))
                yaw = rng.uniform(0, 2 * math.pi)
                Rz = Matrix.Rotation(yaw, 3, "Z") @ R @ Matrix.Rotation(tilt, 3, "X")
                hollow = lambda pts, rr: pl.add_bm(self.tube(np.array([tuple(x) for x in pts]), rr, segs=24, wall=0.12),
                                                   "Fitting" + pname[4:])
                if k == 0:                                                 # 90 degree bends, a socket each end
                    rad = 2.5 * r
                    arc = [base + Rz @ Vector((rad * math.sin(q) - rad / 2, rad * (1 - math.cos(q)) - rad / 2, 0))
                           for q in np.linspace(0, math.pi / 2, 12)]
                    hollow(arc, r * 1.12)
                    for e0, e1 in ((arc[0], arc[1]), (arc[-1], arc[-2])):
                        out = (e0 - e1).normalized()
                        hollow([e0 - out * 0.02, e0 + out * 0.6 * r], r * 1.2)
                elif k == 1:                                               # a tee
                    hollow([base + Rz @ Vector((x, 0, 0)) for x in np.linspace(-2.2 * r, 2.2 * r, 5)], r * 1.12)
                    for x in (-2.2 * r, 2.2 * r):
                        hollow([base + Rz @ Vector((x * 0.85, 0, 0)), base + Rz @ Vector((x * 1.05, 0, 0))], r * 1.2)
                    hollow([base + Rz @ Vector((0, 0.9 * r, 0)), base + Rz @ Vector((0, 2.2 * r, 0))], r * 1.12)
                else:                                                      # couplers
                    hollow([base + Rz @ Vector((x, 0, 0)) for x in np.linspace(-1.4 * r, 1.4 * r, 4)], r * 1.16)
            fit_ob = pl.to_object("Fittings", mats, root)
            if "tarp" in self.want and not self.stocks:
                self.drape(fit_ob, ground, c, t, 0.85, rng, mats, root, bvh, length=1.6, deck=deck)
        for asset, xy, yaw, dz in self.ref_plan:                           # kit stands on the final ground
            self.refs.append((asset, float(xy[0]), float(xy[1]), ground(*xy) - 0.005 + dz, yaw))
        # survey pegs with flagging tape
        if self.pegs or self.stakes:
            pg, tp = Parts(), Parts()
            for p, t, toward, info in self.pegs:
                gz = ground(*p)
                hgt = rng.uniform(0.35, 0.5)
                tilt = rng.uniform(-0.06, 0.06)
                face = math.atan2(toward[1], toward[0]) + (rng.uniform(0, 1.5) - 0.75) * 0.25   # a face to the trench
                lean = Matrix.Rotation(tilt, 3, Vector((*t, 0))) @ Matrix.Rotation(face, 3, "Z")
                pg.box((p[0], p[1], gz + (hgt - 0.12) / 2), (0.05, 0.05, hgt + 0.12), lean, "TimberSurvey")
                pg.box((p[0], p[1], gz + hgt - 0.015), (0.052, 0.052, 0.03), lean, "TimberPaint")
                mid = Vector((p[0], p[1], gz + (hgt - 0.03) / 2))           # marker on its faces, reading upwards
                write_up(pg, mid, lean, 0.022, (chainage(info["ch"]), f"OS {info['off']:.1f}"),
                         (f"C {info['cut'] + hgt:.2f}",), min(hgt - 0.08, 0.28))
                for k in range(2):                                         # two tails of tape, hanging and curling
                    ang = rng.uniform(0, 2 * math.pi)
                    L = rng.uniform(0.25, 0.45)
                    pts = []
                    for f in np.linspace(0, 1, 8):
                        pts.append((p[0] + math.cos(ang) * (0.03 + 0.1 * f), p[1] + math.sin(ang) * (0.03 + 0.1 * f),
                                    gz + hgt - 0.06 - L * f * (0.8 + 0.2 * math.sin(3 * f + k))))
                    tp.sweep(pts, [(-0.0125, -0.0007), (0.0125, -0.0007), (0.0125, 0.0007), (-0.0125, 0.0007)], "FlaggingTape")
            sr = np.random.default_rng(a.seed * 17 + 3)                    # its own draws: the rest stays put
            for p, t, info in self.stakes:                                 # stakeout: a hub on the line, a lath beside it
                gz = ground(*p)
                nv = np.array([-t[1], t[0]])
                Rh = Matrix.Rotation(float(sr.uniform(0, 1.5)), 3, "Z")
                pg.box((p[0], p[1], gz), (0.05, 0.05, 0.08), Rh, "TimberSurvey")          # 4 cm proud
                pg.box((p[0], p[1], gz + 0.035), (0.052, 0.052, 0.012), Rh, "TimberPaint")
                pg.cyl((p[0], p[1], gz + 0.04), (p[0], p[1], gz + 0.052), 0.004, "PigtailSteel", 6)   # the nail on the line
                q = p + nv * 0.14 * (1 if sr.random() < 0.5 else -1)
                hgt = float(sr.uniform(0.85, 1.05))
                R = Matrix.Rotation(float(sr.uniform(-0.05, 0.05)), 3, Vector((*t, 0))) \
                    @ Matrix.Rotation(math.atan2(-t[1], -t[0]) + float(sr.uniform(-0.15, 0.15)), 3, "Z")   # face back to the dig
                pg.box((q[0], q[1], gz + (hgt - 0.2) / 2), (0.012, 0.045, hgt + 0.2), R, "TimberSurvey")
                pg.box((q[0], q[1], gz + hgt - 0.06), (0.0128, 0.046, 0.12), R, "TimberPaint")
                write_up(pg, Vector((q[0], q[1], gz + 0.42 * hgt)), R, 0.019, ("CL", chainage(info["ch"])), (),
                         0.5 * hgt, half=0.006)
                for k in range(2):                                         # flagging tape off its top
                    ang, L = float(sr.uniform(0, 2 * math.pi)), float(sr.uniform(0.3, 0.5))
                    pts = [(q[0] + math.cos(ang) * (0.02 + 0.1 * f), q[1] + math.sin(ang) * (0.02 + 0.1 * f),
                            gz + hgt - 0.03 - L * f * (0.8 + 0.2 * math.sin(3 * f + k))) for f in np.linspace(0, 1, 8)]
                    tp.sweep(pts, [(-0.0125, -0.0007), (0.0125, -0.0007), (0.0125, 0.0007), (-0.0125, 0.0007)], "FlaggingTape")
            pg.to_object("Pegs", mats, root)
            tp.to_object("FlaggingTape", mats, root)
        if self.barrier:
            self.build_barrier(ground, rng, mats, root)
        # profile boards past the free ends, string line between a straight run's pair
        if self.boards:
            pb = Parts()
            nails = []
            laid = next((q for q in made_pipes if q["role"] == "laid"), None)
            wr = np.random.default_rng(a.seed * 13 + 1)                    # its own draws: the rest stays put
            for p, t in self.boards:
                R = frame(t)
                n = np.array([-t[1], t[0]])
                gz = ground(*p)
                for w in (-0.7, 0.7):
                    q = p + n * w
                    pb.box((q[0], q[1], gz + 0.45), (0.05, 0.05, 1.1), R)
                pb.box((p[0], p[1], gz + 0.85), (0.025, 1.65, 0.15), R, "TimberSurvey")
                pb.box((p[0], p[1], gz + 0.92), (0.027, 1.66, 0.012), R, "BoardPaint")
                nails.append((p, gz + 0.93))
                self.board_writing(pb, p, t, gz, laid, wr)
            pb.to_object("ProfileBoards", mats, root)
        # a sign in front of each yard pile: what it is and how much is there
        if self.yard:
            sg = Parts()
            for y in self.yard:
                n, t = y["n"], y["t"]
                p = y["front"] - n * (y["r"] + rng.uniform(0.5, 0.8)) + t * rng.uniform(-0.3, 0.3) * y["r"]
                facing = -n                                                # towards the trench
                right = np.array([-facing[1], facing[0]])                  # a reader's right, looking at it
                gz = ground(*p)
                y["sign"] = (p, gz)
                R = Matrix(((right[0], 0, facing[0]), (right[1], 0, facing[1]), (0, 1, 0)))   # x right, y up, z out
                Rb = Matrix(((right[0], facing[0], 0), (right[1], facing[1], 0), (0, 0, 1)))
                for w in (-0.38, 0.38):
                    q = p + right * w
                    sg.box((q[0], q[1], gz + 0.45), (0.05, 0.05, 1.3), Rb, "Timber")
                face = Vector((*p, gz + 0.85)) + Vector((*facing, 0)) * 0.045
                sg.box(tuple(face - Vector((*facing, 0)) * 0.01), (0.9, 0.018, 0.5), Rb, "SignBoard")
                for line, dy, size in ((y["label"], 0.09, 0.13), (f"{y['vol']:.1f} m\u00b3", -0.1, 0.12)):
                    M = Matrix.Translation(face + Vector((0, 0, dy))) @ R.to_4x4()
                    sg.add_bm(text_bm(line, size, M), "SignPaint")
            sg.to_object("YardSigns", mats, root)
        if self.boards and self.strings:
                sl = Parts()
                for p0, p1 in self.strings:
                    z0 = next(z for q, z in nails if np.allclose(q, p0))
                    z1 = next(z for q, z in nails if np.allclose(q, p1))
                    L = float(np.linalg.norm(p1 - p0))
                    pts = [((1 - f) * p0[0] + f * p1[0], (1 - f) * p0[1] + f * p1[1],
                            (1 - f) * z0 + f * z1 - 0.002 * L * 4 * f * (1 - f)) for f in np.linspace(0, 1, 24)]
                    sl.sweep(pts, circle(0.0015, 4), "StringLine")
                sl.to_object("StringLine", mats, root)
        return root

    def build_barrier(self, ground, rng, mats, root):
        """Pigtail posts (SitePlan.plan_barrier), leaning a little, white shafts and bright heads in
        various colours and states of weathering, a few kinked or with a squashed loop; yellow caution
        tape through their loops: at each post threaded through, or bunched up and wrapped once or twice
        round the bottom of the loop; wound round the shaft under the loop at the end of a line, the
        end left hanging; sagging and twisting between posts; two tails where a span has snapped."""
        pp, tp = Parts(), Parts()
        Z = Vector((0, 0, 1))
        R, rw = PIGTAIL_R, PIGTAIL_HEAD_R                                  # the loop is all head
        self.tape_spots = {}                                               # a close-up of each way it is put up

        class Post:
            pass

        def pigtail(p, along):
            """One post at p, its loop facing along the tape (give or take PIGTAIL_YAW)."""
            o = Post()
            d = rng.choices(range(len(DECAY)), DECAY)[0]
            head = rng.choices(list(PIGTAIL_HEADS), [v[1] for v in PIGTAIL_HEADS.values()])[0]
            o.gz = ground(*p)
            o.h = rng.uniform(*PIGTAIL_H)
            yaw = rng.uniform(-PIGTAIL_YAW, PIGTAIL_YAW)
            c, s = math.cos(yaw), math.sin(yaw)
            o.B = Vector((along[0] * c - along[1] * s, along[0] * s + along[1] * c, 0))
            o.A = Vector((-o.B.y, o.B.x, 0)) * rng.choice((-1, 1))         # which side the loop hangs
            q = rng.uniform(0, 2 * math.pi)
            lean = Matrix.Rotation(rng.uniform(-PIGTAIL_LEAN, PIGTAIL_LEAN), 3, Vector((math.cos(q), math.sin(q), 0)))
            base = Vector((p[0], p[1], o.gz))
            hk, K = 99.0, Matrix.Identity(3)
            if rng.random() < PIGTAIL_KINKED:                              # knocked a few degrees off at hk
                hk, q = rng.uniform(0.2, o.h - 0.2), rng.uniform(0, 2 * math.pi)
                K = Matrix.Rotation(math.radians(rng.uniform(*PIGTAIL_KINK)), 3, Vector((math.cos(q), math.sin(q), 0)))
            bend = lambda v: v if v.z <= hk else Vector((0, 0, hk)) + K @ (v - Vector((0, 0, hk)))
            o.at = lambda v: base + lean @ bend(v)
            sa, sz = (rng.uniform(0.8, 1.15), rng.uniform(0.8, 1.1)) if rng.random() < PIGTAIL_MUNTED else (1.0, 1.0)
            pitch = 2.6 * rw                                               # one turn, the end clear of the shaft
            o.loop = lambda th: (o.A * (R * sa * (math.cos(th) - 1)) + o.B * (pitch * th / (2 * math.pi))
                                 + Z * (o.h + R * sz * math.sin(th)))
            pp.cyl(o.at(Z * -0.2), o.at(Z * 0.12), 0.004, "PigtailSteel", segs=8)
            mud = 0.10 + rng.uniform(0.0, 0.08) * d + (rng.uniform(0.0, 0.05) if rng.random() < 0.5 else 0.0)
            neck = o.h - PIGTAIL_HEAD                                      # where the white shaft meets the head
            zs = sorted({0.10, mud, *([hk] if hk < o.h else []), *np.linspace(0.10, o.h, 8)[:-1].tolist()})
            zs = [z for z in zs if 0.10 <= z < o.h - 0.005 and abs(z - neck) > 0.003]
            # the shaft, stepping out to the head's thicker sleeve at the neck, then the loop
            path = [(Z * z, PIGTAIL_WIRE, f"PigtailMud{d}" if z < mud else f"PigtailWhite{d}") for z in zs if z < neck]
            path += [(Z * neck, PIGTAIL_WIRE, f"PigtailHead{head}{d}"), (Z * neck, rw, f"PigtailHead{head}{d}")]
            path += [(Z * z, rw, f"PigtailHead{head}{d}") for z in zs if z > neck]
            ths = np.linspace(0, 2 * math.pi + 0.75, 34)
            path += [(o.loop(th), rw, f"PigtailHead{head}{d}") for th in ths]
            tip = (o.loop(ths[-1]) - o.loop(ths[-2])).normalized()
            path += [(o.loop(ths[-1]) + tip * e, rw, f"PigtailHead{head}{d}") for e in (0.02, 0.04)]
            pp.tube([o.at(v) for v, _, _ in path], [r for _, r, _ in path], lambda k: path[k][2])
            return o

        def through(o):
            """The tape threaded through the loop, its edge resting on the bottom of it."""
            return [o.at(o.loop(1.5 * math.pi) + Z * (rw + TAPE_W / 2 + 0.001))], [0.0], [TAPE_W]

        def wrapped(o, turns):
            """Bunched up and wound round the bottom of the loop: over the top, round, out over the top
            again, creeping along the wire a tape's bunched width a turn."""
            rr, wb = rw + 0.0025, rng.uniform(0.016, 0.024)
            phis = np.linspace(math.pi / 2, math.pi / 2 - 2 * math.pi * turns, int(20 * turns) + 1)
            spread = turns * (wb + 0.003) / R                              # how much of the loop it covers
            th0 = 1.5 * math.pi + rng.uniform(-0.25, 0.25)
            pts = []
            for phi in phis:
                th = th0 + spread * ((math.pi / 2 - phi) / (2 * math.pi * turns) - 0.5)
                wire = (o.loop(th + 0.01) - o.loop(th - 0.01)).normalized()
                e1 = (o.B - wire * o.B.dot(wire)).normalized()
                e2 = wire.cross(e1)
                e2 = e2 if e2.z > 0 else -e2
                pts.append(o.at(o.loop(th) + e1 * (rr * math.cos(phi)) + e2 * (rr * math.sin(phi))))
            return pts, [math.pi / 2] * len(pts), [wb] * len(pts)

        def shaft_wound(o, toward, first):
            """Tied off: two or three turns round the shaft under the loop, leaving tangent towards the
            neighbouring post; ordered along the tape (first: the tape starts here)."""
            turns, rr, wb = rng.uniform(2.0, 3.0), rw + 0.003, rng.uniform(0.022, 0.03)
            z0 = o.h - rng.uniform(0.07, 0.12)
            tx, ty = toward
            psi0 = math.atan2(tx, -ty)                                     # moving away from the neighbour
            n = int(24 * turns) + 1
            pts = [o.at(Vector((rr * math.cos(psi0 + s), rr * math.sin(psi0 + s), z0 - (wb + 0.004) * s / (2 * math.pi))))
                   for s in np.linspace(0, 2 * math.pi * turns, n)]
            if first:
                pts.reverse()
            return pts, [0.0] * n, [wb] * n

        def tape(pts, roll, width):
            tp.ribbon(pts, width, roll, tape_mat, TAPE_REPEAT, front)

        cen = np.vstack([d.centre for d in self.digs])

        def span(a, b):
            """Tape between the end of one post's part (a) and the start of the next's (b): sagging,
            bowing, mostly flat but sometimes through a half turn, rippling a little, opening out from
            bunched where it was wrapped."""
            (q0, r0, w0), (q1, r1, w1) = a, b
            d = q1 - q0
            L = d.length
            m = max(int(L / 0.03), 3)
            acr = Vector((-d.y, d.x, 0)).normalized()
            sag = L * (rng.uniform(0.008, 0.02) if rng.random() < 0.8 else rng.uniform(0.03, 0.06))
            bow = rng.uniform(-0.015, 0.015) * L
            turn = math.pi * (rng.random() < 0.3) * rng.choice((-1, 1))
            lean_ = rng.uniform(-0.3, 0.3)                                 # the wind tips it over a little
            ripple, ph = rng.uniform(0.03, 0.08), rng.uniform(0, 2 * math.pi)
            near = lambda dist, k: math.exp(-(dist / k) ** 2)
            pts, roll, width = [], [], []
            for f in np.linspace(0, 1, m + 1)[1:-1]:
                pts.append(q0 + d * f - Z * (sag * 4 * f * (1 - f)) + acr * (bow * math.sin(math.pi * f)))
                free = 1 - near(f * L, 0.15) - near((1 - f) * L, 0.15)      # held at the posts
                roll.append(turn * f * f * (3 - 2 * f) + r0 * near(f * L, 0.1) + r1 * near((1 - f) * L, 0.1)
                            + free * (lean_ * math.sin(math.pi * f) + ripple * math.sin(2 * math.pi * f * L / 0.4 + ph)))
                width.append(TAPE_W - (TAPE_W - w0) * near(f * L, 0.12) - (TAPE_W - w1) * near((1 - f) * L, 0.12))
            return pts, roll, width, turn

        def tail(q, gz, away, length):
            """Loose tape hanging off a post, curling, clear of the ground."""
            length = min(length, q.z - gz - 0.04)
            side = Vector((-away[1], away[0], 0)) * rng.uniform(-0.06, 0.06)
            a = Vector((*away, 0))
            k = rng.uniform(0, 3)
            pts = [q + a * (0.12 * f ** 0.6) + side * f - Z * (length * f * (0.85 + 0.15 * math.sin(4 * f + k)))
                   for f in np.linspace(0, 1, 12)]
            twist = rng.uniform(-1.2, 1.2)
            tape(pts, [twist * f * f for f in np.linspace(0, 1, 12)], [TAPE_W * 0.85] * 12)

        for run in self.barrier:
            P, closed, snapped = run["posts"], run["closed"], set(run["snapped"])
            tape_mat = f"BarrierTape{rng.choices(range(len(DECAY)), DECAY)[0]}"   # each line put up at its own time
            n = len(P) - 1 if closed else len(P)
            posts = []
            for k in range(n):
                prev = P[k - 1] if k > 0 else (P[-2] if closed else P[k])
                nxt = P[k + 1] if k + 1 < len(P) else P[k]
                b = nxt - prev
                posts.append(pigtail(P[k], b / (np.linalg.norm(b) + 1e-9)))
            if closed:
                posts.append(posts[0])
            # the tape as unbroken lengths of post indices, split where a span snapped
            lengths, cur = [], [0]
            for k in range(len(P) - 1):
                if k in snapped:
                    lengths.append(cur)
                    cur = [k + 1]
                else:
                    cur.append(k + 1)
            lengths.append(cur)
            if closed and snapped and len(lengths) > 1:           # a loop snapped once is one length
                lengths = [lengths[-1] + lengths[0][1:]] + lengths[1:-1]
            for idx in lengths:
                if len(idx) < 2:
                    continue
                parts = []
                loop_back = closed and not snapped                      # starts and ends at post 0
                for e, i in enumerate(idx):
                    if loop_back and e in (0, len(idx) - 1):
                        parts.append(through(posts[i]))
                        continue
                    o = posts[i]
                    end = e in (0, len(idx) - 1) and not (closed and not snapped)
                    torn = end and ((e == 0 and i - 1 in snapped) or (e > 0 and i in snapped))
                    if end and not torn:                                # tied off round the shaft
                        nb = P[idx[1] if e == 0 else idx[-2]] - P[i]
                        parts.append(shaft_wound(o, nb / (np.linalg.norm(nb) + 1e-9), e == 0))
                        self.tape_spots.setdefault("tape_tied", (P[i], parts[-1][0][0]))
                    else:
                        r = rng.random()
                        parts.append(through(o) if r < 0.35 else wrapped(o, 1 if r < 0.8 else 2))
                        if r >= 0.35:
                            self.tape_spots.setdefault("tape_wrap", (P[i], parts[-1][0][0]))
                # print outwards, away from the trench, where the tape starts
                q0, q1 = P[idx[0]], P[idx[1]]
                mid = (q0 + q1) / 2
                out = mid - cen[int(np.argmin(np.linalg.norm(cen - mid, axis=1)))]
                front = 1 if (q1[1] - q0[1]) * out[0] - (q1[0] - q0[0]) * out[1] > 0 else -1
                pts, roll, width = list(parts[0][0]), list(parts[0][1]), list(parts[0][2])
                twisted = 0.0                                           # half turns so far carry on along it
                for a, b in zip(parts[:-1], parts[1:]):
                    sp = span((a[0][-1], a[1][-1], a[2][-1]), (b[0][0], b[1][0], b[2][0]))
                    pts += list(sp[0]) + list(b[0])
                    roll += [r + twisted for r in sp[1]]
                    twisted += sp[3]
                    roll += [r + twisted for r in b[1]]
                    width += list(sp[2]) + list(b[2])
                tape(pts, roll, width)
                for e, i, j in ((0, idx[0], idx[1]), (1, idx[-1], idx[-2])):   # the loose ends
                    if closed and not snapped:
                        break
                    q = pts[0] if e == 0 else pts[-1]
                    away = np.asarray(P[i] - P[j], float)
                    away /= np.linalg.norm(away) + 1e-9
                    if (e == 0 and i - 1 in snapped) or (e == 1 and i in snapped):
                        tail(q, posts[i].gz, -away, rng.uniform(0.35, 0.75))   # torn: hangs towards the gap
                    else:
                        tail(q, posts[i].gz, away, rng.uniform(0.12, 0.3))    # the end of a tied-off line
        pp.to_object("BarrierPosts", mats, root)
        tp.to_object("BarrierTape", mats, root, recalc=False)

    def drape(self, ob, ground, c, t, half_across, rng, mats, root, bvh, length=None, deck=None):
        """A blue poly tarp thrown over part of an object: laid on its top, sagging between, sliding
        down its sides to the ground, wrinkled. deck = (half along, half across, z): a flat top under
        it that is not in ob (a referenced pallet)."""
        from mathutils.bvhtree import BVHTree
        from numpy.lib.stride_tricks import sliding_window_view
        obvh = BVHTree.FromObject(ob, bpy.context.evaluated_depsgraph_get())
        n = np.array([-t[1], t[0]])
        L = length or rng.uniform(0.5, 0.75) * 6.0 + 0.3
        sgn = rng.choice((-1, 1))
        u0 = sgn * 3.3 - sgn * L if length is None else -L / 2     # from one end of the stack
        us = np.arange(min(u0, u0 + sgn * L if length is None else L / 2), max(u0, u0 + sgn * L if length is None else L / 2), TARP_STEP)
        vs = np.arange(-half_across, half_across + 1e-6, TARP_STEP)
        # each mesh point clears everything within a step of it, sampled finer: then no flat facet
        # between points can cut through a round pipe's shoulder
        fine = TARP_STEP / TARP_SAMPLE
        uf = us[0] + np.arange(-TARP_SAMPLE, (len(us) - 1) * TARP_SAMPLE + TARP_SAMPLE + 1) * fine
        vf = vs[0] + np.arange(-TARP_SAMPLE, (len(vs) - 1) * TARP_SAMPLE + TARP_SAMPLE + 1) * fine
        F = np.zeros((len(uf), len(vf)))
        for i, u in enumerate(uf):
            for j, v in enumerate(vf):
                x, y = c + t * u + n * v
                hit = obvh.ray_cast(Vector((x, y, 10.0)), Vector((0, 0, -1)))[0]
                F[i, j] = max(hit.z if hit is not None else -9.0, ground(x, y))
                if deck and abs(u) < deck[0] and abs(v) < deck[1]:
                    F[i, j] = max(F[i, j], deck[2])
        win = 2 * TARP_SAMPLE + 1
        top = sliding_window_view(F, (win, win)).max(axis=(2, 3))[::TARP_SAMPLE, ::TARP_SAMPLE] + 0.008
        z = top.copy()
        for _ in range(45):                                          # it spans the gaps and slides off the edges
            zp = np.pad(z, 1, mode="edge")
            blur = (zp[:-2, 1:-1] + zp[2:, 1:-1] + zp[1:-1, :-2] + zp[1:-1, 2:] + zp[1:-1, 1:-1]) / 5
            z = np.maximum(top, blur - 0.0012)
        UU, VV = np.meshgrid(us, vs, indexing="ij")
        z += 0.012 * self.fbm(np.c_[UU.ravel() * 3.0, VV.ravel() * 5.0, np.zeros(UU.size)], 2, rng.uniform(0, 50)).reshape(z.shape)
        z = np.maximum(z, top - 0.002)
        bm = bmesh.new()
        grid_v = [[None] * len(vs) for _ in us]
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                x, y = c + t * u + n * v
                grid_v[i][j] = bm.verts.new((x, y, z[i, j]))
        for i in range(len(us) - 1):
            for j in range(len(vs) - 1):
                f = bm.faces.new((grid_v[i][j], grid_v[i + 1][j], grid_v[i + 1][j + 1], grid_v[i][j + 1]))
                f.smooth = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if sum(f.normal.z for f in bm.faces) < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
        # a second skin underneath, so it reads from both sides
        under = bmesh.ops.duplicate(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces))
        uv = [g for g in under["geom"] if isinstance(g, bmesh.types.BMVert)]
        for vv in uv:
            vv.co.z -= 0.003
        bmesh.ops.reverse_faces(bm, faces=[g for g in under["geom"] if isinstance(g, bmesh.types.BMFace)])
        tp = Parts()
        tp.bm.free()
        tp.bm = bm
        tp._tag(list(bm.verts), "Tarp")
        tp.to_object("Tarp", mats, root, recalc=False)
        # bricks holding it down: one in each corner, one in the middle, lying on the sheet as it falls
        inset = 4                                                    # mesh steps (TARP_STEP) in from the edges
        spots = [(i, j) for i in (inset, len(us) - 1 - inset) for j in (inset, len(vs) - 1 - inset)]
        spots.append((len(us) // 2, int(np.argmax(z[len(us) // 2]))))
        zu, zv = np.gradient(z, TARP_STEP)
        yaw = math.degrees(math.atan2(t[1], t[0]))
        for k, (i, j) in enumerate(spots):
            x, y = c + t * us[i] + n * vs[j]
            up = -zu[i, j] * t - zv[i, j] * n
            self.refs.append((BRICKS[k % len(BRICKS)], float(x), float(y), float(z[i, j]) + 0.002,
                              yaw + rng.uniform(-30, 30), (float(up[0]), float(up[1]), 1.0)))

    # --- paint ----------------------------------------------------------------------------
    def paint_map(self, grid, heap, made_pipes, beyond, drawn=(), res=PAINT_RES):
        """RGBA spray-paint image over the site (row 0 = lo y), as the surveyor marked it out before
        the dig: every drawn pipe in its service colour (dashes, its code and size, END and JN at
        loose ends and junctions), cut-end marks past free ends, rings round pegs. Gone where the
        ground was dug or buried; boot prints of mud tracked over it."""
        if "paint" not in self.want:
            return None
        lo, hi = grid.lo, grid.hi
        nx = min(int((hi[0] - lo[0]) / res), PAINT_MAX_PX)
        ny = min(int((hi[1] - lo[1]) / res), PAINT_MAX_PX)
        sx, sy = (hi[0] - lo[0]) / nx, (hi[1] - lo[1]) / ny
        img = np.zeros((ny, nx, 4), np.float32)
        gen = np.random.default_rng(self.a.seed + 5)

        def stroke(p0, p1, w, col):
            a0, a1 = np.minimum(p0, p1) - w * 2, np.maximum(p0, p1) + w * 2
            i0, i1 = max(int((a0[0] - lo[0]) / sx), 0), min(int((a1[0] - lo[0]) / sx) + 1, nx)
            j0, j1 = max(int((a0[1] - lo[1]) / sy), 0), min(int((a1[1] - lo[1]) / sy) + 1, ny)
            if i1 <= i0 or j1 <= j0:
                return
            X, Y = np.meshgrid(lo[0] + (np.arange(i0, i1) + 0.5) * sx, lo[1] + (np.arange(j0, j1) + 0.5) * sy)
            d = np.asarray(p1) - np.asarray(p0)
            L2 = max(float(d @ d), 1e-9)
            t = np.clip(((X - p0[0]) * d[0] + (Y - p0[1]) * d[1]) / L2, 0, 1)
            dist = np.hypot(X - p0[0] - t * d[0], Y - p0[1] - t * d[1])
            core = smoothstep(w / 2 + 0.012, w / 2 - 0.004, dist)
            spray = (gen.random(dist.shape) < 0.25 * np.exp(-((dist - w / 2) / 0.025) ** 2)) * 0.8   # overspray dots
            al = np.clip(np.maximum(core * gen.uniform(0.75, 1.0, dist.shape), spray), 0, 1)
            sub = img[j0:j1, i0:i1]
            for k in range(3):
                sub[..., k] = sub[..., k] * (1 - al) + col[k] * al
            sub[..., 3] = np.maximum(sub[..., 3], al)

        def dashed(path, col, w=0.06, dash=0.4, gap=0.25):
            path = resample(path, 0.02)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            on = (L % (dash + gap)) < dash
            for k in range(len(path) - 1):
                if on[k]:
                    stroke(path[k], path[k + 1], w, col)

        def text(s, at, along, h=0.24, w=0.035, col=SURVEY_PINK):
            if along[0] < -0.2:                                            # keep it reading left to right
                along = -along
            along = along / (np.linalg.norm(along) + 1e-9)
            up = np.array([-along[1], along[0]])
            x0 = at - along * (len(s) * 0.85 - 0.25) * h / 2 - up * h / 2
            for k, ch in enumerate(s):
                for line in GLYPHS.get(ch, []):
                    pts = [x0 + along * (k * 0.85 + gx) * h + up * gy * h for gx, gy in line]
                    for q0, q1 in zip(pts[:-1], pts[1:]):
                        stroke(q0 + gen.normal(0, 0.004, 2), q1 + gen.normal(0, 0.004, 2), w, col)

        # the survey: every drawn pipe, the whole of it, before anything was dug
        strokes = [(kind, resample(np.asarray(path, float)[:, :2], 0.05)) for _, kind, path in drawn if kind in SERVICE_PAINT]
        for si, (kind, path) in enumerate(strokes):
            col = SERVICE_PAINT[kind]
            close = [p for p in made_pipes if p["kind"] == kind and "path" in p
                     and np.linalg.norm(np.asarray(p["path"])[:, None, :2] - path[None, ::5], axis=2).min() < 0.5]
            dia = max((p["diameter"] for p in close), default=self.a.pipe_diameter)
            label = f"{SERVICE_CODE.get(kind, '')}{int(round(dia * 1000))}"
            dashed(path, col)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            for s in np.arange(1.5, L[-1] - 0.8, 4.5):                     # its code and size every few metres
                j = int(np.searchsorted(L, s))
                tv = path[min(j + 3, len(path) - 1)] - path[max(j - 3, 0)]
                nv = np.array([-tv[1], tv[0]]) / (np.linalg.norm(tv) + 1e-9)
                text(label, path[j] + nv * 0.3, tv, col=col)
            for e in (0, -1):                                              # where it stops or meets another
                q, q2 = path[e], path[3 if e == 0 else -4]
                tv = (q - q2) / (np.linalg.norm(q - q2) + 1e-9)
                nv = np.array([-tv[1], tv[0]])
                if any(np.linalg.norm(o - q, axis=1).min() < 0.6 for k2, (_, o) in enumerate(strokes) if k2 != si):
                    ang = np.linspace(0, 2 * math.pi, 21)
                    ring = q + 0.22 * np.c_[np.cos(ang), np.sin(ang)]
                    for k in range(20):
                        stroke(ring[k], ring[k + 1], 0.04, col)
                    text("JN", q + nv * 0.5, tv, h=0.2, col=col)
                else:
                    stroke(q - nv * 0.25, q + nv * 0.25, 0.06, col)
                    text("END", q + tv * 0.45, nv, h=0.2, col=col)
        for d in self.digs:                                                # cut ends: centre line on, then a bar
            for e in (0, 1):
                if not d.free[e]:
                    continue
                i = 0 if e == 0 else len(d.s) - 1
                sgn = -1 if e == 0 else 1
                c, t, n = d.centre[i], d.tangent[i] * sgn, d.normal[i]
                r = d.end_top(e)
                bar = c + t * (r + 0.3)
                stroke(bar - n * 0.45, bar + n * 0.45, 0.07, SURVEY_PINK)
                dashed(np.array([c + t * (r + 0.5), c + t * (r + 0.95)]), SURVEY_PINK, 0.06, 0.25, 0.15)
        # chalk: the cut's edges marked out in white before the dig, a little inside where the lips
        # ended up. Past the lips what is left of them, broken and scuffed; ahead, along the stakeout,
        # whole, with a bar across where the next cut ends
        for k, d in enumerate(self.digs):
            sel = np.nonzero((d.s >= 0.0) & (d.s <= d.length))[0]
            if d.fill:                                                     # buried under the fill
                sel = sel[fill_open(d, d.s[sel]) > 0.3]
            for side in (1, -1):
                off = float(np.median(d.tops[side])) + MARK_OUT
                line = d.centre + d.normal * (side * off)
                keep = fbm_np(np.c_[d.s * 0.6, np.full(len(d.s), 11.0 + 3 * k + side), np.zeros(len(d.s))], 2, 5.0) > -0.25
                for j in sel[:-1]:
                    if keep[j] and keep[j + 1]:
                        stroke(line[j], line[j + 1], MARK_W, MARK_WHITE)
        if self.ahead and self.stakes:
            d, e = self.ahead
            i = 0 if e == 0 else len(d.s) - 1
            t, n = self.stakes[0][1], d.normal[i]
            c0 = d.centre[i] + t * d.end_top(e)
            c1 = self.stakes[-1][0] + t * 1.2
            for side in (1, -1):
                off = float(np.median(d.tops[side])) + MARK_OUT
                a0, a1 = c0 + n * side * off, c1 + n * side * off
                L = float(np.linalg.norm(a1 - a0))
                for f0 in np.arange(0.0, L, 0.4):                          # sprayed in arm-length passes
                    stroke(a0 + (a1 - a0) * f0 / L + gen.normal(0, 0.006, 2),
                           a0 + (a1 - a0) * min(f0 + 0.42, L) / L + gen.normal(0, 0.006, 2), MARK_W, MARK_WHITE)
            hw = float(np.median(d.tops[1]) + np.median(d.tops[-1])) / 2 + MARK_OUT
            stroke(c1 - n * hw, c1 + n * hw, MARK_W, MARK_WHITE)
        ang = np.linspace(0, 2 * math.pi, 25)
        for p, t, toward, info in self.pegs:                               # rings round pegs, an arrow to the line
            ring = np.c_[p[0] + 0.13 * np.cos(ang), p[1] + 0.13 * np.sin(ang)]
            for k in range(24):
                stroke(ring[k], ring[k + 1], 0.035, SURVEY_PINK)
            tip = p + toward * 0.55
            stroke(p + toward * 0.18, tip, 0.04, SURVEY_PINK)
            nv = np.array([-toward[1], toward[0]])
            for sgn in (-1, 1):
                stroke(tip, tip - toward * 0.12 + nv * sgn * 0.08, 0.035, SURVEY_PINK)
            text(f"{info['off']:.1f} O/S", p - toward * 0.1 + t * 0.42, t, h=0.13, w=0.03)   # beside it, along the line
        for p, t, info in self.stakes:                                     # the stakeout: a ring and a cross on each hub
            ring = np.c_[p[0] + 0.16 * np.cos(ang), p[1] + 0.16 * np.sin(ang)]
            for k in range(24):
                stroke(ring[k], ring[k + 1], 0.035, SURVEY_PINK)
            nv = np.array([-t[1], t[0]])
            stroke(p - t * 0.3, p + t * 0.3, 0.035, SURVEY_PINK)
            stroke(p - nv * 0.12, p + nv * 0.12, 0.035, SURVEY_PINK)
        # boot prints, in mud, over everything: a sole and a heel, cleated
        # (worked out in batches, the same numbers as one print at a time; laid down in order)
        todo = []
        for xy, yaw, foot in getattr(self, "prints", []):
            iu, ju = int((xy[0] - 0.2 - lo[0]) / sx), int((xy[1] - 0.2 - lo[1]) / sy)
            i0, i1 = max(iu, 0), min(int((xy[0] + 0.2 - lo[0]) / sx) + 1, nx)
            j0, j1 = max(ju, 0), min(int((xy[1] + 0.2 - lo[1]) / sy) + 1, ny)
            if i1 > i0 and j1 > j0:
                todo.append((xy[0], xy[1], math.cos(yaw), math.sin(yaw), foot, iu, ju, i0, i1, j0, j1))
        r = gen.random(2 * len(todo)).reshape(-1, 2)                       # per print: its load, then dry or wet
        load = 0.45 + (0.8 - 0.45) * r[:, 0]
        for b0 in range(0, len(todo), 512):
            T = np.array(todo[b0:b0 + 512])
            w = int((T[:, 8] - T[:, 5]).max()); h = int((T[:, 10] - T[:, 6]).max())
            X = lo[0] + (T[:, 5, None, None] + np.arange(w)[None, None, :] + 0.5) * sx
            Y = lo[1] + (T[:, 6, None, None] + np.arange(h)[None, :, None] + 0.5) * sy
            dx, dy, ca, sa = X - T[:, 0, None, None], Y - T[:, 1, None, None], T[:, 2, None, None], T[:, 3, None, None]
            u = dx * ca + dy * sa                                          # along the foot
            v = -dx * sa + dy * ca
            AL = np.clip(boot_print(u, v, T[:, 4, None, None], max(sx, sy)) * load[b0:b0 + len(T), None, None], 0, 1)
            for k, (_, _, _, _, _, iu, ju, i0, i1, j0, j1) in enumerate(todo[b0:b0 + 512]):
                al = AL[k, j0 - ju:j1 - ju, i0 - iu:i1 - iu]
                col = MUD if r[b0 + k, 1] < 0.7 else (0.1, 0.075, 0.05)   # dry, or still wet
                sub = img[j0:j1, i0:i1]
                for c in range(3):
                    sub[..., c] = sub[..., c] * (1 - al) + col[c] * al
                sub[..., 3] = np.maximum(sub[..., 3], al)
        # no paint on the spoil heap or under the yard piles
        jj, ii = np.nonzero(img[..., 3] > 0)                               # only where there is paint
        P = np.c_[lo[0] + (ii + 0.5) * sx, lo[1] + (jj + 0.5) * sy]
        hide = (grid.sample(heap, P) > 0.03) | (grid.sample(self.bed_f, P) > 0.3) | (grid.sample(beyond, P) < 0.05)
        if self.fill_f is not None:                                        # nor on fresh fill: it was buried
            hide |= grid.sample(self.fill_f, P) > 0.3
        img[jj, ii, 3] *= ~hide * (1 - 0.85 * grid.sample(self.churn_f, P))   # run over and smeared
        return img, (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])


def build_verge(sc, lo, hi, reach, materials, far=400.0):
    """The road reserve of a verge (layout.plan_scene's feature), straight along its frame out to the
    horizon: kerb and channel on both sides, a two-lane asphalt road with a crown, white edge lines and
    a dashed centre line, and a concrete footpath past the spoil side. Heights from the berm (0)."""
    o, u, v = sc["o"], sc["u"], sc["v"]
    S0, S1 = sc["s_lo"] - reach - far, sc["s_hi"] + reach + far
    rs, (a0, a1) = sc["road_side"], road_span(sc)
    centre = (a0 + a1) / 2
    W = lambda s_, t_, z: (*(o + u * s_ + v * t_), z)          # frame (s, signed t) to world

    def prism(pr, side, t_of, mat, parts, s0=S0, s1=S1):
        """A closed profile [(t from the berm side, z)] run straight along the road."""
        ring = lambda s_: [parts.bm.verts.new(W(s_, side * t_of(t), z)) for t, z in pr]
        a, b = ring(s0), ring(s1)
        n = len(pr)
        made = [parts.bm.faces.new((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j])) for j in range(n)]
        made += [parts.bm.faces.new(a[::-1]), parts.bm.faces.new(b)]
        mi = parts._mi(mat)
        for f in made:
            f.material_index = mi

    rd, kc, pt = Parts(), Parts(), Parts()
    # kerb and channel, berm side then mirrored for the far side: back, top, a rounded nose, face, channel
    k = sc["kerb"]
    kerb = [(k - KERB, -0.3), (k - KERB, 0.01), (k - 0.03, 0.01), (k, -0.02), (k, -ROAD_DOWN + 0.015),
            (k + 0.02, -ROAD_DOWN), (k + CHANNEL, -ROAD_DOWN - 0.02), (k + CHANNEL, -0.3)]
    prism(kerb, rs, lambda t: t, "Concrete", kc)
    prism(kerb[::-1], rs, lambda t: 2 * centre - t, "Concrete", kc)
    # the road: channel edge to channel edge, crowned 4 cm
    e0, e1 = k + CHANNEL, 2 * centre - (k + CHANNEL)
    z_road = lambda t: -ROAD_DOWN - 0.02 + 0.04 * (1 - ((t - centre) / ((e1 - e0) / 2)) ** 2)
    across = np.linspace(e0, e1, 9)
    prism([(t, z_road(t)) for t in across] + [(e1, -0.3), (e0, -0.3)], rs, lambda t: t, "Asphalt", rd)
    # markings, 3 mm proud: edge lines 0.1 m wide 0.3 m in; the centre line dashed 3 m on, 7 m off
    for t_line, dashes in ((e0 + 0.3, False), (e1 - 0.4, False), (centre - 0.05, True)):
        prof = [(t_line, z_road(t_line) + 0.003), (t_line + 0.1, z_road(t_line + 0.1) + 0.003),
                (t_line + 0.1, z_road(t_line + 0.1) - 0.003), (t_line, z_road(t_line) - 0.003)]
        if dashes:
            for s_ in np.arange(S0, S1 - 3, 10.0):
                prism(prof, rs, lambda t: t, "RoadPaint", rd, s_, s_ + 3.0)
        else:
            prism(prof, rs, lambda t: t, "RoadPaint", rd)
    # the footpath: a slab past the spoil side, a hair proud of the lawn
    p0, w = sc["path"], sc["path_w"]
    prism([(p0, -0.1), (p0, PATH_UP), (p0 + w, PATH_UP), (p0 + w, -0.1)], sc["path_side"], lambda t: t, "Concrete", pt)
    root = bpy.data.objects.new("Verge", None)
    bpy.context.scene.collection.objects.link(root)
    for parts, name in ((rd, "Road"), (kc, "KerbAndChannel"), (pt, "Footpath")):
        parts.to_object(name, materials, root)
    return root
