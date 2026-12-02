"""Ground surfaces by name: which scan, at what tile size and tint, what lidar sees, and how rough Blender
makes the ground under it. A site paints these by name (`site.paint("gravel", weight)`), and the
ground's blended material, its per-face lidar groups and Blender's displacement all come from here.

Add a surface by adding a line. Scans are Poly Haven ids (fetched into the shared store on first
use) or sets made here (`moss` is generated: Poly Haven has no plain moss).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Surface:
    name: str
    scan: str  # texture set id (envirogen.looks.textures)
    tile: float = 2.0  # metres per repeat of the scan
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rough: float = 0.9  # roughness where the scan has no roughness map
    tag: str = "dirt"  # SimReady non-visual base: what lidar sees
    #: The ground's own relief under it, in its heights (so what lies on it sits on it): one layer
    #: (strength m from lowest to highest, feature size m, kind) or a tuple of them, kind "CLOUDS"
    #: soft lumps, "VORONOI" clods, "MUSGRAVE" crusty ridges. Sizes under three grid cells are left
    #: to the scans' normal maps. 0 strength: smooth.
    relief: tuple = (0.0, 1.0, "CLOUDS")

    def reliefs(self) -> list[tuple[float, float, str]]:
        """`relief` as a list of layers."""
        r = self.relief
        return [tuple(r)] if r and isinstance(r[0], int | float) else [tuple(x) for x in r]

    colour: tuple[float, float, float] = (0.4, 0.35, 0.3)  # flat colour for plans and plain renderers


SURFACES: dict[str, Surface] = {
    s.name: s
    for s in [
        Surface("grass", "leafy_grass", 1.6, (0.85, 0.95, 0.8), 0.95, "leaf_grass", (0.02, 0.6, "CLOUDS"), (0.33, 0.45, 0.2)),
        Surface("sparse_grass", "sparse_grass", 1.8, rough=0.95, tag="leaf_grass", relief=(0.025, 0.5, "CLOUDS"), colour=(0.45, 0.45, 0.25)),
        Surface("dry_grass", "grass_ground", 1.8, rough=0.95, tag="dead_leaf_grass", relief=(0.02, 0.6, "CLOUDS"), colour=(0.55, 0.5, 0.3)),
        Surface("dirt", "brown_mud_02", 2.0, rough=0.9, tag="dirt", relief=(0.03, 0.4, "CLOUDS"), colour=(0.42, 0.33, 0.24)),
        Surface("mud", "brown_mud", 2.0, (0.8, 0.78, 0.75), 0.55, "dirt", (0.04, 0.3, "CLOUDS"), (0.3, 0.24, 0.18)),
        Surface("topsoil", "brown_mud_03", 2.0, rough=0.9, tag="dirt", relief=(0.04, 0.35, "CLOUDS"), colour=(0.36, 0.28, 0.2)),
        Surface("gravel", "gravel_ground_01", 1.2, rough=0.85, tag="gravel", relief=(0.015, 0.06, "VORONOI"), colour=(0.55, 0.53, 0.5)),
        Surface("road_gravel", "gravel_road", 2.5, rough=0.85, tag="gravel", relief=(0.01, 0.08, "VORONOI"), colour=(0.6, 0.57, 0.52)),
        Surface("sand", "gravelly_sand", 1.5, rough=0.9, tag="dirt", relief=(0.01, 0.3, "CLOUDS"), colour=(0.62, 0.55, 0.42)),
        Surface("asphalt", "asphalt_02", 3.0, rough=0.7, tag="asphalt", relief=(0.0, 1.0, "CLOUDS"), colour=(0.22, 0.22, 0.23)),
        Surface("concrete", "concrete_floor_02", 2.5, rough=0.8, tag="concrete", relief=(0.0, 1.0, "CLOUDS"), colour=(0.62, 0.61, 0.58)),
        Surface("cobbles", "cobblestone_floor_08", 1.5, rough=0.8, tag="stone", relief=(0.01, 0.12, "VORONOI"), colour=(0.5, 0.48, 0.45)),
        Surface("forest_floor", "forest_floor", 2.2, rough=0.95, tag="dirt", relief=(0.03, 0.5, "CLOUDS"), colour=(0.35, 0.28, 0.2)),
        Surface("leaves", "forest_leaves_02", 2.0, rough=0.95, tag="dead_leaf_grass", relief=(0.02, 0.5, "CLOUDS"), colour=(0.5, 0.35, 0.2)),
        Surface("rock", "rock_boulder_dry", 2.5, rough=0.85, tag="stone", relief=(0.06, 0.8, "MUSGRAVE"), colour=(0.5, 0.48, 0.45)),
        Surface("riverbed", "dry_riverbed_rock", 2.0, rough=0.8, tag="stone", relief=(0.03, 0.15, "VORONOI"), colour=(0.48, 0.45, 0.4)),
        Surface("snow", "snow_02", 2.6, rough=0.92, tag="snow", relief=(0.02, 1.0, "CLOUDS"), colour=(0.9, 0.92, 0.95)),
        Surface("fill", "brown_mud_dry", 3.0, (0.86, 0.84, 0.82), 0.92, "dirt",
                ((0.02, 0.9, "CLOUDS"), (0.015, 0.22, "VORONOI")), (0.55, 0.48, 0.38)),
        Surface("loose_fill", "brown_mud_dry", 1.6, (0.8, 0.77, 0.74), 0.94, "dirt",
                ((0.04, 0.7, "CLOUDS"), (0.04, 0.25, "VORONOI"), (0.012, 0.15, "MUSGRAVE")), (0.48, 0.42, 0.34)),
        Surface("dark_soil", "brown_mud_rocks_01", 1.8, (0.62, 0.52, 0.44), 0.93, "dirt",
                ((0.04, 0.6, "CLOUDS"), (0.06, 0.3, "VORONOI")), (0.25, 0.2, 0.15)),
        Surface("sandy_fill", "dry_ground_rocks", 2.0, (0.82, 0.76, 0.68), rough=0.9, tag="dirt", relief=(0.03, 0.2, "VORONOI"), colour=(0.6, 0.5, 0.38)),
        Surface("farm_soil", "farm_soil", 2.0, rough=0.93, tag="dirt", relief=(0.03, 0.3, "CLOUDS"), colour=(0.35, 0.25, 0.17)),
        Surface("moss", "envirogen_moss", 0.8, rough=0.95, tag="leaf_grass", relief=(0.015, 0.15, "CLOUDS"), colour=(0.25, 0.38, 0.12)),
    ]
}  # fmt: skip


def surface(name: str) -> Surface:
    if name not in SURFACES:
        raise KeyError(f"no surface {name!r}: one of {', '.join(SURFACES)} (or add one to envirogen.surfaces)")
    return SURFACES[name]
