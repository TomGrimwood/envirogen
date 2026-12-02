"""Blended ground materials from painted surface layers.

The ground mesh is grouped by the strongest surface under each face (GeomSubsets, which lidar and
segmentation read). Each group gets a material that has:

- for RTX: GroundBlend.mdl, blending up to four scans by a top-down weight map and the scans' own
  height maps, so edges between surfaces are soft and natural, not stepped face by face;
- for any other renderer: a UsdPreviewSurface of the group's own scan;
- the group's SimReady lidar tag.

Each group blends the four surfaces that matter most where it is, so the shader stays cheap (four
layers) however many surfaces the site has.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..imageio import save_png
from ..surfaces import surface
from .materials import Looks, Tex
from .textures import link_file

MDL = Path(__file__).resolve().parent / "GroundBlend.mdl"


#: Metres a side of the tiles the ground's blend layers are chosen over.
TILE = 2.0


def ground_groups(weights: dict[str, np.ndarray], dominant: np.ndarray, names: list[str], *, cell: float,
                  tile: float = TILE) -> tuple[np.ndarray, list[tuple[str, tuple[str, ...]]]]:  # fmt: skip
    """How the ground's faces are grouped for its materials: each `tile` m square blends the four
    surfaces weighing most in it (the blend's limit), and each cell is in the group of (its dominant
    surface, its tile's four, that surface first): any number of surfaces can meet across a site, four
    at a time in any one place, and each face keeps its own surface's lidar tag. Returns the group of
    each cell (an index) and the groups."""
    ny, nx = dominant.shape
    t = max(1, round(tile / cell))
    stack = np.stack([np.asarray(weights[n], float) for n in names])
    groups: list[tuple[str, tuple[str, ...]]] = []
    index: dict[tuple[str, tuple[str, ...]], int] = {}
    of_cell = np.zeros((ny, nx), np.int32)
    for j0 in range(0, ny, t):
        for i0 in range(0, nx, t):
            tile_w = stack[:, j0 : j0 + t, i0 : i0 + t].sum(axis=(1, 2))
            top = [names[k] for k in np.argsort(-tile_w, kind="stable") if tile_w[k] > 0][:4]
            here = dominant[j0 : j0 + t, i0 : i0 + t]
            out = of_cell[j0 : j0 + t, i0 : i0 + t]
            for d in np.unique(here):
                own = names[int(d)]
                others = [n for n in top if n != own][:3]
                key = (own, (own, *others))
                if key not in index:
                    index[key] = len(groups)
                    groups.append(key)
                out[here == d] = index[key]
    return of_cell, groups


def blend_losses(of_cell: np.ndarray, groups: list[tuple[str, tuple[str, ...]]], weights: dict[str, np.ndarray],
                 *, cut: float = 0.3, cell: float = 1.0) -> list[str]:  # fmt: skip
    """Where the ground's blend still drops a surface (`ground_groups` chooses four per tile: a fifth
    with weight in the same tile is cut off and shows as flat blocks). Said plainly, one line per
    surface lost by more than `cut` of a cell's weight over more than a square metre (`cell` m a
    cell); none when nothing is lost."""
    lost = {}
    for k, (_, slots) in enumerate(groups):
        here = of_cell == k
        if not here.any():
            continue
        for n, w in weights.items():
            if n not in slots:
                area = float((np.asarray(w)[here] > cut).sum()) * cell * cell
                lost[n] = lost.get(n, 0.0) + area
    return [
        f"{n} cut off from the ground's blend over {a:.0f} m² (more than four surfaces in a {TILE:g} m tile: "
        "flat blocks; paint fewer surfaces there)"
        for n, a in sorted(lost.items()) if a > 1.0
    ]  # fmt: skip


def ground_materials(
    looks: Looks, out_dir: str | Path, grid, weights: dict[str, np.ndarray],
    groups: list[tuple[str, tuple[str, ...]]], *, prefix: str = "Ground", sharpness: float = 0.4,
) -> list[object]:  # fmt: skip
    """A material for each of the ground's groups (`ground_groups`: its surface, the four it blends),
    in their order, ready to bind. Weight maps (one per set of four) are written to
    ``<out_dir>/assets/ground_weights_<n>.png``; the MDL is linked into ``assets/``."""
    out_dir = Path(out_dir)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    mdl = link_file(MDL, out_dir, "assets")
    total = sum(np.asarray(w, float) for w in weights.values()) + 1e-9
    maps: dict[tuple, str] = {}
    writes = []  # (file, image): written together at the end, on threads (zlib lets go of the GIL)
    made = []
    origin = (float(grid.lo[0] - grid.cell / 2), float(grid.lo[1] - grid.cell / 2))
    size = (float(grid.nx * grid.cell), float(grid.ny * grid.cell))
    for k, (name, slots) in enumerate(groups):
        key = tuple(sorted(slots))
        if key not in maps:
            rgba = np.zeros(grid.shape + (4,))
            for c, s in enumerate(key):
                rgba[..., c] = np.asarray(weights[s], float) / total
            rel = f"./assets/ground_weights_{len(maps)}.png"
            # top row = far (+y) edge, as the MDL looks it up; 8-bit now as save_png makes it (a quarter the memory)
            writes.append((out_dir / rel, np.clip(rgba[::-1] * 255 + 0.5, 0, 255).astype(np.uint8)))
            maps[key] = rel
        inputs = {"weights": Tex(maps[key], raw=True), "map_origin": origin, "map_size": size, "sharpness": sharpness}
        for c, s in enumerate(key):
            sf = surface(s)
            ts = looks.texset(sf.scan)
            inputs |= {
                f"l{c}_diffuse": Tex(ts.asset("diff")),
                f"l{c}_normal": Tex(ts.asset("nor_gl"), raw=True),
                f"l{c}_tile": float(sf.tile),
                f"l{c}_tint": tuple(sf.tint),
                f"l{c}_rough": float(sf.rough),
            }
            if ts.has("disp"):
                inputs[f"l{c}_height"] = Tex(ts.asset("disp"), raw=True)
        sf = surface(name)
        # st on the ground is metres (uv_scale 1): `tile` repeats per metre
        fallback = dict(texset=looks.texset(sf.scan), colour=sf.tint, rough=sf.rough, tile=1.0 / sf.tile)
        made.append(looks.mdl(f"{prefix}{name.title().replace('_', '')}{k}", mdl, sub_id="GroundBlend",
                              inputs=inputs, fallback=fallback, tag=sf.tag))  # fmt: skip
    with ThreadPoolExecutor(min(8, len(writes) or 1)) as pool:  # level 1: made fresh every build, fast beats small
        list(pool.map(lambda fw: save_png(fw[0], fw[1], level=1), writes))
    return made


def cover_material(looks: Looks, out_dir: str | Path, name: str, *, prefix: str = "Surround"):
    """GroundBlend with one surface everywhere (a flat weight map): for ground beyond the site, which
    the site's own weight map, clamped at its edge, would streak."""
    out_dir = Path(out_dir)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    mdl = link_file(MDL, out_dir, "assets")
    rel = "./assets/ground_weights_one.png"
    save_png(out_dir / rel, np.tile(np.array([1.0, 0, 0, 0]), (4, 4, 1)))
    sf = surface(name)
    ts = looks.texset(sf.scan)
    inputs = {"weights": Tex(rel, raw=True), "l0_diffuse": Tex(ts.asset("diff")), "l0_normal": Tex(ts.asset("nor_gl"), raw=True),
              "l0_tile": float(sf.tile), "l0_tint": tuple(sf.tint), "l0_rough": float(sf.rough)}  # fmt: skip
    if ts.has("disp"):
        inputs["l0_height"] = Tex(ts.asset("disp"), raw=True)
    fallback = dict(texset=ts, colour=sf.tint, rough=sf.rough, tile=1.0 / sf.tile)
    return looks.mdl(f"{prefix}{name.title().replace('_', '')}", mdl, sub_id="GroundBlend", inputs=inputs,
                     fallback=fallback, tag=sf.tag)  # fmt: skip
