"""NVIDIA's Vegetation pack as a catalog, and what each plant is like, read from its geometry once.

    from envirogen.assets import vegetation as veg
    veg.find("Douglas_Fir")                      # its file
    veg.names("conifer")                         # every conifer in the pack
    veg.scale_for("Black_Oak", height=15.0)      # the scale that makes it 15 m tall
    m = veg.plant(veg.find("Douglas_Fir"))       # height, crown, crown base, trunk, walking reach

`plant` (from forestgen's measure.py) gives, in the file's own metres (scale 1): how tall it is, how
far its leaves reach from the trunk, where its crown starts, its trunk's diameter at breast height,
and how far anything reaches between ankle and head height (what a walker goes round). `prune` hides
the lower branches of point-instanced trees (`hidden` gives which), as in a dense stand; see
`pruned_layer`. Measurements are kept in the cache by file, date and prune.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from .. import config

#: Habits of the pack's plants by folder and name: what a season does to them, how they are placed.
CONIFERS = {"Douglas_Fir", "Eastern_Hemlock", "Norway_Spruce", "Colorado_Spruce", "White_Pine", "Yellow_Pine",
            "Red_Cedar", "Italian_Cypress", "Chinese_Juniper", "Juniper", "Cedar_Shrub", "Yew"}  # fmt: skip
GRASSES = {"Fountain_Grass_Short", "Fountain_Grass_Tall", "Grass_Short_A", "Grass_Short_B", "Grass_Short_C",
           "Grass_Trimmed_A", "Grass_Trimmed_B", "Grass_Trimmed_C", "Pampas_Grass", "Prairie_Dropseed", "Switchgrass"}  # fmt: skip
FLOWERS = {"Lupin"}
FERNS = {"Japanese_Painted_Fern", "Australian_Tree_Fern"}


def root() -> Path:
    return config.path("vegetation")


def habit(path: Path) -> str:
    """conifer, broadleaf (trees that drop their leaves), shrub, grass, flower, fern, palm, rock, debris."""
    name, folder = path.stem, path.parent.name
    if folder == "Rocks":
        return "rock"
    if folder in ("Debris", "Leaves"):
        return "debris"
    if name in CONIFERS:
        return "conifer"
    if name in GRASSES:
        return "grass"
    if name in FLOWERS:
        return "flower"
    if name in FERNS:
        return "fern"
    if "Palm" in name:
        return "palm"
    return "broadleaf" if folder == "Trees" else "shrub"


def catalog() -> dict[str, Path]:
    """Every plant (and rock) in the pack by name; autumn variants are named with their _Fall suffix."""
    out = {}
    for f in sorted(root().glob("*/*.usd*")):
        if f.suffix in (".usd", ".usda") and f.stem not in out:
            out[f.stem] = f
    return out


def find(name: str) -> Path:
    cat = catalog()
    if name in cat:
        return cat[name]
    low = {k.lower(): v for k, v in cat.items()}
    if name.lower() in low:
        return low[name.lower()]
    raise KeyError(f"no plant {name!r} in {root()}; e.g. {', '.join(list(cat)[:8])} ...")


def names(habit_: str | None = None) -> list[str]:
    return [n for n, f in catalog().items() if habit_ is None or habit(f) == habit_]


def scale_for(name: str, height: float) -> float:
    """The scale at which a plant stands `height` metres tall."""
    return height / max(plant(find(name)).height, 1e-3)


def pruned_layer(out_dir: str | Path, file: str | Path, prune_m: float) -> str:
    """``assets/<name>_pruned_<cm>.usda`` in the build: the plant with the branches that start below
    `prune_m` (its own metres) hidden, an over on its point instancers (forestgen's interior trees).
    Edits in a referenced file reach every instance. Returns the path relative to out_dir."""
    from pxr import Sdf, Vt

    from ..usd.stage import layer_stack

    file = Path(file)
    rel = f"./assets/{file.stem}_pruned_{round(prune_m * 100)}cm.usda"
    out = Path(out_dir) / rel
    if not out.exists():
        layer = layer_stack(
            out, [str(file)], like=file, doc=f"{file.stem} with branches below {prune_m:.1f} m hidden (envirogen)."
        )
        for inst_path, ids in hidden(file, prune_m):
            spec = Sdf.CreatePrimInLayer(layer, inst_path)
            spec.specifier = Sdf.SpecifierOver
            attr = Sdf.AttributeSpec(spec, "invisibleIds", Sdf.ValueTypeNames.Int64Array)
            attr.default = Vt.Int64Array(ids)
        layer.Save()
    return rel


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


def _cache() -> Path:
    return config.path("cache") / "vegetation_measure.json"


def _load() -> dict:
    try:
        return json.loads(_cache().read_text())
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
    _cache().parent.mkdir(parents=True, exist_ok=True)
    _cache().write_text(json.dumps(kept))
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
