"""SimReady props by kind (NVIDIA's SimReady pack): footprint and height of each variant, how much
site grime suits it, and prototypes made once per build for instanced copies.

    from envirogen.assets import simready
    asset = simready.pick("drum", rng)                      # one variant of a kind
    rel = simready.prototype(out_dir, asset, grime=0.4)     # ./props/<asset>_40.usda, made once
    usd.reference(stage, "/World/Site/Drum1", out_dir / rel, xyz=..., in_metres=False)

Prototypes are what make many copies cheap in Omniverse: copies reference one file as instances, so
the renderer shares one copy of the geometry; and `share_textures` points every variant at one file
per identical texture (the pack ships the same 4K maps once per variant, and the renderer would
load each). From trenchgen (layout.KIT, props.GRIME, make_trench.kit_prototype, share_textures).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .. import config

#: Each kind's variants: footprint radius and height (m), measured off the pack.
KIT = {
    "drum": {
        "plasticdrum_a02": (0.29, 0.71),
        "plasticdrum_a03": (0.25, 0.66),
        "plasticdrum_a04": (0.33, 0.75),
        "plasticdrum_a05": (0.34, 0.74),
        "plasticdrum_b01": (0.37, 0.85),
        "plasticdrum_b02": (0.39, 0.92),
        "plasticdrum_b03": (0.39, 0.90),
        "nestableplasticdrum_a01": (0.29, 0.71),
    },
    "jerrican": {
        "plasticjerrican_a01": (0.14, 0.23),
        "plasticjerrican_a02": (0.16, 0.29),
        "plasticjerrican_a03": (0.19, 0.36),
        "plasticjerrican_a04": (0.19, 0.51),
    },
    "pail": {
        "plasticpail_a03": (0.23, 0.30),
        "plasticpail_a04": (0.23, 0.45),
        "squarepail_a01": (0.19, 0.23),
        "squarepail_a02": (0.17, 0.36),
        "screwtoppail_a01": (0.19, 0.25),
        "screwtoppail_a02": (0.23, 0.27),
        "screwtoppail_a03": (0.23, 0.32),
        "screwtoppail_a04": (0.23, 0.48),
        "closedheadpail_a01": (0.19, 0.35),
        "liquidscrewtoppail_a01": (0.27, 0.43),
        "liquidscrewtoppail_a02": (0.27, 0.43),
    },
    "tin": {
        "plasticpail_a01": (0.09, 0.12),
        "plasticpail_a02": (0.13, 0.20),
        "metalfstylecan_a01": (0.10, 0.26),
        "fstylejug_a02": (0.08, 0.25),
        "fstylejug_a03": (0.11, 0.31),
        "fstylejug_a04": (0.15, 0.37),
    },
    "ibc": {"ibctank_a01": (0.82, 1.41), "ibctank_a02": (0.82, 1.20), "ibctank_b01": (0.82, 1.32)},
    "pallet": {
        "blockpallet_a01": (0.78, 0.12),
        "blockpallet_a02": (0.78, 0.14),
        "blockpallet_a03": (0.78, 0.12),
        "blockpallet_a04": (0.78, 0.14),
        "blockpallet_a05": (0.78, 0.14),
        "blockpallet_a06": (0.78, 0.14),
        "blockpallet_a08": (0.78, 0.16),
        "blockpallet_a09": (0.78, 0.16),
        "wingpallet_a01": (0.78, 0.12),
    },
    "drumpallet": {
        "wooddrumpallet_a01": (0.85, 0.12),
        "wooddrumpallet_a02": (0.85, 0.14),
        "wooddrumpallet_a05": (0.85, 0.12),
        "plasticdrumpallet_a01": (0.85, 0.15),
    },
    "crate": {
        "heavydutywoodcrate_a01": (0.64, 0.81),
        "heavydutywoodcrate_a02": (0.85, 0.50),
        "plywoodcrate_a03": (0.66, 0.78),
        "plywoodcrate_a04": (0.86, 0.47),
    },
    "carton": {
        "box_a01": (0.36, 0.33),
        "box_a02": (0.36, 0.29),
        "box_a03": (0.36, 0.23),
        "box_a04": (0.25, 0.41),
        "box_a05": (0.25, 0.33),
        "box_a06": (0.36, 0.18),
        "box_a09": (0.25, 0.24),
        "box_a10": (0.25, 0.18),
    },
}

#: How much each kind is dulled towards dried mud on a working site (low, high).
GRIME = {"ibc": (0.35, 0.6), "drum": (0.25, 0.5), "jerrican": (0.3, 0.55), "pail": (0.45, 0.75), "tin": (0.4, 0.7),
         "pallet": (0.45, 0.75), "drumpallet": (0.35, 0.6), "crate": (0.4, 0.7), "carton": (0.3, 0.6)}  # fmt: skip
SIZE = {asset: size for variants in KIT.values() for asset, size in variants.items()}
KIND = {asset: kind for kind, variants in KIT.items() for asset in variants}
MDL_TEXTURE = re.compile(r'(\w+)\s*:\s*texture_2d\(\s*"([^"]+)"\s*,\s*::tex::(gamma_\w+)\s*\)')


def file(asset: str) -> Path:
    return config.path("simready_props") / asset / f"{asset}.usd"


def kinds() -> list[str]:
    return list(KIT)


def pick(kind: str, rng: np.random.Generator) -> str:
    """One variant of a kind (or the asset itself if `kind` names one)."""
    if kind in SIZE:
        return kind
    if kind not in KIT:
        raise KeyError(f"no SimReady kind {kind!r}: one of {', '.join(KIT)}")
    names = list(KIT[kind])
    return names[int(rng.integers(len(names)))]


def grime_for(asset: str, rng: np.random.Generator) -> float:
    lo, hi = GRIME.get(KIND.get(asset, ""), (0.0, 0.0))
    return float(lo + (hi - lo) * rng.random())


_same: dict = {"hashes": None, "first": {}}


def same_texture(path: str | Path) -> str:
    """The first file seen in this process with exactly the same bytes as `path` (md5, cached on disk by
    size and date)."""
    cache = config.path("cache") / "texture_hashes.json"
    if _same["hashes"] is None:
        _same["hashes"] = json.loads(cache.read_text()) if cache.exists() else {}
    p = Path(path)
    st = p.stat()
    key = f"{p}:{st.st_size}:{int(st.st_mtime)}"
    h = _same["hashes"].get(key)
    if h is None:
        h = _same["hashes"][key] = hashlib.md5(p.read_bytes()).hexdigest()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(_same["hashes"]))
    return _same["first"].setdefault(h, str(p))


def share_textures(shader) -> None:
    """Point an MDL shader's built-in textures (its module's parameter defaults) at shared files, as
    USD inputs: the same images loaded once, not once per variant."""
    from pxr import Sdf

    mdl = shader.GetSourceAsset("mdl")
    if not mdl or not mdl.resolvedPath or not mdl.resolvedPath.endswith(".mdl"):
        return
    src = Path(mdl.resolvedPath)
    for name, rel, gamma in MDL_TEXTURE.findall(src.read_text(errors="ignore")):
        f = (src.parent / rel).resolve()
        inp = shader.GetInput(name)
        if inp and isinstance(inp.Get(), Sdf.AssetPath) and inp.Get().resolvedPath:
            f = Path(inp.Get().resolvedPath)
        if not f.exists():
            continue
        inp = shader.CreateInput(name, Sdf.ValueTypeNames.Asset)
        inp.Set(Sdf.AssetPath(same_texture(f)))
        inp.GetAttr().SetColorSpace("sRGB" if gamma == "gamma_srgb" else "raw")


_made: set[str] = set()


def prototype(out_dir: str | Path, asset: str, grime: float = 0.0, *, levels: int = 4) -> str:
    """``./props/<asset>_<grime>.usda`` in the build: the SimReady model referenced, its materials
    duller and rougher by `grime` (0 showroom .. 1 caked), textures shared. Made once per build;
    grime is rounded to `levels` steps so copies share few prototypes (each is another copy of the
    geometry on the GPU). Returns the path relative to out_dir, to reference as an instance."""
    from pxr import Gf, Sdf, Usd, UsdShade

    from ..usd.stage import new_stage

    g = round(grime * levels) / levels if levels else grime
    rel = f"./props/{asset.lower()}_{round(g * 100)}.usda"  # layers lowercase
    path = Path(out_dir) / rel
    if str(path) in _made and path.exists():
        return rel
    st, proto = new_stage(
        path, "/Prop", kind=None, doc=f"{asset} from the SimReady pack, site-worn by {g:.2f} (envirogen)."
    )
    proto.GetReferences().AddReference(str(file(asset)), "/RootNode")
    every = Usd.PrimAllPrimsPredicate
    todo = [proto]
    while todo:  # its own materials: nothing inside left instanced
        p = todo.pop()
        if p.IsInstanceable():
            p.SetInstanceable(False)
        todo += p.GetFilteredChildren(every)
    for p in Usd.PrimRange(proto, every):
        if not p.IsA(UsdShade.Shader):
            continue
        sh = UsdShade.Shader(p)
        share_textures(sh)
        if g > 0:
            tint = sh.GetInput("diffuse_tint")
            cur = Gf.Vec3f(tint.Get()) if tint and tint.Get() is not None else Gf.Vec3f(1, 1, 1)
            sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(cur * (1 - 0.25 * g))
            sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.6 + 0.35 * g)
    st.GetRootLayer().Save()
    _made.add(str(path))
    return rel
