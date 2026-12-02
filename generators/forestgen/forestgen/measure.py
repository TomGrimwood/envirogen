"""What one of NVIDIA's plant files is like, read from its geometry once and kept.

    from forestgen import measure
    m = measure.plant(Path(".../Trees/Douglas_Fir.usd"), prune=2.4 / 3.5)

`plant` gives, in the file's own metres (scale 1): how tall it is, how far its
leaves reach from the trunk, where its crown starts, its trunk's diameter at
breast height (1.3 m, scaled with the plant, so asked for at the scale it will
stand at) and, for a person walking past, how far from the trunk anything
reaches between ankle and head height. The walking reach is the obstacle a
surveyor has to go round.

`prune` is a height in the file's metres: branches of the plant's point
instancers that start below it are hidden (`invisibleIds`), as the lower
branches of a tree in a dense stand die off and drop. A tree built of one mesh
cannot be pruned; its walking reach says so.

Kept in `~/.cache/forestgen/measure.json`, by the file, its time and the prune.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

CACHE = Path.home() / ".cache/forestgen/measure.json"
VERSION = 6
#: A material is taken for a leaf's (or a needle's, or a flower's) by its name or texture.
LEAF = re.compile(r"leaf|leaves|needle|frond|foliage|blossom|flower|grass", re.I)
#: The band a walking person sweeps, in metres above the ground: ankle to just over head.
WALK_LOW, WALK_HIGH = 0.25, 2.05
#: The widest a trunk is taken to be, in metres at scale 1.
TRUNK_MOST = 0.6
#: Breast height, where a tree's diameter is measured (DBH).
BREAST = 1.3


@dataclass
class Plant:
    #: Metres at scale 1.
    height: float
    #: How far its leaves reach from the trunk (95th percentile), and the lowest of them
    #: (5th percentile): where the crown starts.
    crown: float
    crown_base: float
    #: Where the trunk stands, relative to the file's origin.
    trunk_x: float
    trunk_y: float
    #: Points per height band, for the trunk's radius and the walking reach at any scale:
    #: `bands[i]` is the 98th percentile horizontal distance from the trunk of everything
    #: between BAND*i and BAND*(i+1) metres at scale 1 (NaN where there is nothing), and
    #: `trunk[i]` the median distance of the wood alone near the trunk.
    bands: list[float]
    trunk: list[float]
    #: How many leaf points it has (sampled): a pruned tree's against the whole one's.
    leaf_points: int
    #: Whether pruning could take anything off (it is built of point instancers).
    prunable: bool
    #: How many instances the prune hid.
    pruned: int

    def reach(self, scale: float, low: float = WALK_LOW, high: float = WALK_HIGH) -> float:
        """How far from the trunk anything reaches between `low` and `high` metres, at a scale."""
        a, b = int(low / scale / BAND), int(np.ceil(high / scale / BAND))
        found = [r for r in self.bands[a:b] if r == r]
        return max(found) * scale if found else 0.0

    def dbh(self, scale: float) -> float:
        """The trunk's diameter at breast height (m), at a scale."""
        at = int(BREAST / scale / BAND)
        near = [r for r in self.trunk[max(0, at - 1) : at + 2] if r == r]
        return 2 * float(np.median(near)) * scale if near else 0.0


#: The height of a band, in metres at scale 1.
BAND = 0.1


def _leafy(prim: Usd.Prim) -> bool:
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material:
        # A mesh in parts, each bound by a subset.
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim)):
            found = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            if found and LEAF.search(found.GetPath().name):
                return True
        return bool(LEAF.search(prim.GetName()))
    return bool(LEAF.search(material.GetPath().name))


def _points(stage: Usd.Stage, prune: float | None) -> tuple[np.ndarray, np.ndarray, bool, int, list]:
    """Every point of the plant in metres, whether each is of a leaf, and the instances to hide."""
    unit = UsdGeom.GetStageMetersPerUnit(stage)
    cache = UsdGeom.XformCache()
    chunks, leafy = [], []
    prunable, pruned, hidden = False, 0, []
    under_instancer = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            prunable = True
            inst = UsdGeom.PointInstancer(prim)
            xf = np.array(inst.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default()))
            if not len(xf):
                continue
            positions = np.array(inst.GetPositionsAttr().Get(), float)
            gone = np.zeros(len(xf), bool)
            if prune is not None:
                gone = positions[:, 2] * unit < prune
                if gone.any():
                    hidden.append((str(prim.GetPath()), np.flatnonzero(gone).tolist()))
                    pruned += int(gone.sum())
            world = np.array(cache.GetLocalToWorldTransform(prim))
            protos = inst.GetPrototypesRel().GetTargets()
            index = np.array(inst.GetProtoIndicesAttr().Get(), int)
            for k, target in enumerate(protos):
                proto = stage.GetPrimAtPath(target)
                under_instancer.add(target)
                mine = np.flatnonzero((index == k) & ~gone)
                if not len(mine):
                    continue
                for mesh in Usd.PrimRange(proto):
                    if not mesh.IsA(UsdGeom.Mesh):
                        continue
                    pts = mesh.GetAttribute("points").Get()
                    if not pts:
                        continue
                    pts = np.array(pts, float)
                    pts = pts[:: max(1, len(pts) // 1500)]
                    rel = np.array(cache.ComputeRelativeTransform(mesh, prim)[0])
                    local = np.c_[pts, np.ones(len(pts))] @ rel
                    for m in xf[mine]:
                        chunks.append(local @ m @ world)
                        leafy.append(np.full(len(pts), _leafy(mesh)))
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or any(prim.GetPath().HasPrefix(p) for p in under_instancer):
            continue
        pts = prim.GetAttribute("points").Get()
        if not pts:
            continue
        pts = np.array(pts, float)
        pts = pts[:: max(1, len(pts) // 60000)]
        world = np.array(cache.GetLocalToWorldTransform(prim))
        chunks.append(np.c_[pts, np.ones(len(pts))] @ world)
        leafy.append(np.full(len(pts), _leafy(prim)))
    if not chunks:
        return np.zeros((0, 3)), np.zeros(0, bool), prunable, pruned, hidden
    pts = np.concatenate(chunks)[:, :3] * unit
    return pts, np.concatenate(leafy), prunable, pruned, hidden


def _key(file: Path, prune: float | None) -> str:
    return f"{file}|{file.stat().st_mtime:.0f}|{prune}|{VERSION}"


def _load() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def plant(file: Path, prune: float | None = None) -> Plant:
    """Measure a plant's file (kept once measured). `prune` in the file's metres, at scale 1."""
    kept = _load()
    key = _key(file, prune)
    if key in kept:
        return Plant(**kept[key]["plant"])
    found = _measure(file, prune)
    kept[key] = {"plant": asdict(found[0]), "hidden": found[1]}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(kept))
    return found[0]


def hidden(file: Path, prune: float) -> list[tuple[str, list[int]]]:
    """The instances a prune hides: (instancer path in the file, indices)."""
    plant(file, prune)
    return [tuple(h) for h in _load()[_key(file, prune)]["hidden"]]


def _measure(file: Path, prune: float | None) -> tuple[Plant, list]:
    stage = Usd.Stage.Open(str(file), load=Usd.Stage.LoadAll)
    pts, leafy, prunable, pruned, hide = _points(stage, prune)
    # NVIDIA's plants stand on their origin; a few roots go below it.
    wood = pts[~leafy]
    # The trunk: where the wood meets the ground, which nothing else does.
    foot = wood[(wood[:, 2] < 0.15) & (wood[:, 2] > -0.05)] if len(wood) else wood
    if len(foot) < 5 and len(wood):
        foot = wood[wood[:, 2] < np.percentile(wood[:, 2], 2) + 0.15]
    middle = np.median(foot[:, :2], axis=0) if len(foot) else np.zeros(2)
    # How thick the trunk is at its foot: a trunk higher up is no wider than this, nearly.
    base = float(np.median(np.hypot(*(foot[:, :2] - middle).T))) if len(foot) else 0.1
    widest = min(TRUNK_MOST, 1.5 * base + 0.01)
    flat = np.hypot(pts[:, 0] - middle[0], pts[:, 1] - middle[1])
    height = float(pts[:, 2].max()) if len(pts) else 0.0
    leaves = pts[leafy]
    crown = float(np.percentile(flat[leafy], 95)) if leafy.any() else float(np.percentile(flat, 95))
    crown_base = float(np.percentile(leaves[:, 2], 5)) if len(leaves) else 0.0
    count = int(np.ceil(height / BAND)) + 1
    band = np.clip((np.maximum(pts[:, 2], 0) / BAND).astype(int), 0, count - 1)
    bands, trunk = [float("nan")] * count, [float("nan")] * count
    order = np.argsort(band)
    splits = np.searchsorted(band[order], np.arange(count + 1))
    wood_band = band[~leafy]
    for i in range(count):
        mine = order[splits[i] : splits[i + 1]]
        if len(mine) >= 3:
            bands[i] = float(np.percentile(flat[mine], 98))
        w = wood[wood_band == i]
        if len(w) >= 3:
            # The trunk is the wood near the middle; its centre may lean away from the foot.
            centre = middle
            for _ in range(3):
                d = np.hypot(w[:, 0] - centre[0], w[:, 1] - centre[1])
                near = w[d < widest]
                if len(near) < 3:
                    break
                centre = near[:, :2].mean(axis=0)
            if len(near) >= 3:
                trunk[i] = float(np.median(np.hypot(near[:, 0] - centre[0], near[:, 1] - centre[1])))
    return (
        Plant(
            height=height,
            crown=crown,
            crown_base=crown_base,
            trunk_x=float(middle[0]),
            trunk_y=float(middle[1]),
            bands=bands,
            trunk=trunk,
            prunable=prunable,
            leaf_points=int(leafy.sum()),
            pruned=pruned,
        ),
        hide,
    )
