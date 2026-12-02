"""Ready-made assets from Omniverse content packs (the Warehouse pack's cones, pallets, crates, bins,
signs ...): find them by name, see their size. `envirogen.site.Site.place` stands them on a site.

    from envirogen.assets import packs
    packs.find("heavy duty cone 71cm")       # -> Path to the .usd
    packs.catalog("warehouse", "Safety")     # [(name, category, path), ...]

Packs are config locations (`envirogen config`): "warehouse" is the Warehouse_NVD pack's
Assets/DigitalTwin/Assets/Warehouse folder.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import numpy as np

from .. import config


@cache
def _files(pack: str) -> tuple[Path, ...]:
    root = config.path(pack)
    return tuple(sorted(p for p in root.rglob("*.usd") if "materials" not in p.parts and "Materials" not in p.parts))


def catalog(pack: str = "warehouse", category: str = "") -> list[tuple[str, str, Path]]:
    """Every asset in `pack` (under `category`, a folder such as "Safety" or "Shipping/Pallets"):
    (name, category, path) by category then name."""
    root = config.path(pack)
    out = []
    for p in _files(pack):
        cat = str(p.parent.relative_to(root))
        if cat.lower().startswith(category.lower()):
            out.append((p.stem, cat, p))
    return out


def _words(s: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower()) if w]


def find(query: str, pack: str = "warehouse") -> Path:
    """The asset whose name and folders hold every word of `query` ("heavy duty cone 71cm"), the
    shortest such name first; raises KeyError listing near misses if none does."""
    want = _words(query)
    hits = []
    for name, cat, p in catalog(pack):
        have = " ".join(_words(name) + _words(cat))
        if all(w in have for w in want):
            hits.append((len(name), name, p))
    if not hits:
        near = sorted(catalog(pack), key=lambda t: -sum(w in " ".join(_words(t[0] + " " + t[1])) for w in want))[:5]
        raise KeyError(f"no {pack} asset matches {query!r}; nearest: {[n for n, _, _ in near]}")
    return min(hits)[2]


def size(file: str | Path) -> np.ndarray:
    """Its size in metres (x, y, z)."""
    from ..usd.refs import bounds, units_of

    lo, hi = bounds(file)
    return (hi - lo) * units_of(str(file))
