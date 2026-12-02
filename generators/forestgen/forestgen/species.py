"""Which of NVIDIA's plants go where in a forest, at what size.

Every plant is a file under `VEGETATION` (NVIDIA's Vegetation pack). `scale` is
how many times its file's size it stands at (NVIDIA's trees are of many ages:
a 6 m Douglas fir is made a 20 m one), `prune` the height in metres below which
its lower branches are taken off for the forest's interior (as they die off in a
dense stand), so a person can walk under it. What each is like at that size,
and how far it reaches at walking height, is measured from its geometry
(`measure`).

Where they go:

- `interior`: the forest's canopy trees, pruned.
- `edge`: the tree line facing the opening, the same kinds with their branches
  kept to the ground, and the ones that keep them anyway (hemlock, spruces).
- `under`: shrubs and young trees in the forest, and ferns on its floor.
- `meadow`: grass and flowers in the opening, and a few young trees out in it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

VEGETATION = Path(os.environ.get("FORESTGEN_VEGETATION", "/opt/omniverse/data/packs/Vegetation"))


@dataclass(frozen=True)
class Kind:
    file: str  # under VEGETATION, without .usd
    scale: float
    prune: float | None = None  # metres, at `scale`
    #: How a season sees it: broadleaf (drops its leaves), conifer, shrub, grass, fern, flower.
    habit: str = "broadleaf"

    @property
    def name(self) -> str:
        return self.file.split("/")[-1]

    @property
    def path(self) -> Path:
        return VEGETATION / f"{self.file}.usd"


def _k(file: str, scale: float, prune: float | None = None, habit: str = "broadleaf") -> Kind:
    return Kind(file, scale, prune, habit)


# --------------------------------------------------------------------------- canopy trees
# Interior trees: measured to reach no more than ~0.9 m from the trunk at walking height.
SUGAR_MAPLE = _k("Trees/Sugar_Maple", 1.4)
WHITE_ASH = _k("Trees/White_Ash", 1.9)
BEECH = _k("Trees/American_Beech", 3.0)
ASPEN = _k("Trees/Largetooth_Aspen", 2.2)
BIRCH = _k("Trees/Gray_Birch", 4.0)
SYCAMORE = _k("Trees/Sycamore", 1.0)
HONEY_LOCUST = _k("Trees/Honey_Locust", 2.0)
BLACK_OAK = _k("Trees/Black_Oak", 1.0, prune=4.0)
RED_MAPLE = _k("Trees/Red_Maple", 1.5, prune=3.5)
RED_ASH = _k("Trees/Red_Ash", 2.0, prune=2.5)
SHUMARD_OAK = _k("Trees/Shumard_Oak", 1.6, prune=4.0)
DOUGLAS_FIR = _k("Trees/Douglas_Fir", 3.5, prune=3.0, habit="conifer")
YELLOW_PINE = _k("Trees/Yellow_Pine", 0.85, habit="conifer")
#: An old Douglas fir: 29 m, clear of branches to about 6 m (self-pruned in a closed stand).
DOUGLAS_FIR_TALL = _k("Trees/Douglas_Fir", 4.8, prune=6.0, habit="conifer")

# Edge trees: branches to the ground, facing the light.
BLACK_OAK_EDGE = _k("Trees/Black_Oak", 0.9)
RED_MAPLE_EDGE = _k("Trees/Red_Maple", 1.3)
SCARLET_OAK = _k("Trees/Scarlet_Oak", 1.3)
DOUGLAS_FIR_EDGE = _k("Trees/Douglas_Fir", 2.6, habit="conifer")
HEMLOCK = _k("Trees/Eastern_Hemlock", 2.0, habit="conifer")
NORWAY_SPRUCE = _k("Trees/Norway_Spruce", 0.9, habit="conifer")
COLORADO_SPRUCE = _k("Trees/Colorado_Spruce", 2.5, habit="conifer")
SERVICE_BERRY = _k("Trees/Service_Berry", 0.8)
DOGWOOD = _k("Trees/Dogwood", 1.0)
ELDER = _k("Trees/Blue_Berry_Elder", 0.9)

# --------------------------------------------------------------------------- understorey
ELM_SAPLING = _k("Trees/Elm_Sapling", 1.0)
HOLLY = _k("Shrub/Holly", 1.0, habit="shrub")
YEW = _k("Shrub/Yew", 1.3, habit="shrub")
VIBURNUM = _k("Shrub/Vibernum", 1.3)
BARBERRY = _k("Shrub/Barberry", 1.0)
PRIVET = _k("Shrub/Privet", 1.0)
FERN = _k("Plant_Tropical/Japanese_Painted_Fern", 2.6, habit="fern")
#: The same fern at sword-fern size (about a metre), for the Douglas fir forest's floor.
SWORD_FERN = _k("Plant_Tropical/Japanese_Painted_Fern", 4.5, habit="fern")

# --------------------------------------------------------------------------- the opening
SWITCHGRASS = _k("Shrub/Switchgrass", 0.9, habit="grass")
DROPSEED = _k("Shrub/Prairie_Dropseed", 0.85, habit="grass")
FOUNTAIN = _k("Shrub/Fountain_Grass_Short", 0.8, habit="grass")
LUPIN = _k("Shrub/Lupin", 0.9, habit="flower")

#: Weights of each kind, by the kind of forest.
INTERIOR = {
    "mixed": {
        SUGAR_MAPLE: 3, BEECH: 2, RED_MAPLE: 2, WHITE_ASH: 1.5, BLACK_OAK: 1.2, ASPEN: 1, BIRCH: 1,
        RED_ASH: 1, SHUMARD_OAK: 1, SYCAMORE: 0.6, HONEY_LOCUST: 0.4, DOUGLAS_FIR: 3, YELLOW_PINE: 1.5,
    },
    "broadleaf": {
        SUGAR_MAPLE: 3, BEECH: 2.5, RED_MAPLE: 2, WHITE_ASH: 1.5, BLACK_OAK: 1.5, ASPEN: 1.2, BIRCH: 1.2,
        RED_ASH: 1, SHUMARD_OAK: 1.2, SYCAMORE: 0.8, HONEY_LOCUST: 0.5, DOUGLAS_FIR: 0.5,
    },
    "conifer": {DOUGLAS_FIR: 6, YELLOW_PINE: 3, BIRCH: 0.8, ASPEN: 0.6, RED_MAPLE: 0.4},
    # Pacific north-west: tall Douglas firs, a few younger ones, maples for bigleaf maple.
    "douglas": {DOUGLAS_FIR_TALL: 8, DOUGLAS_FIR: 2, RED_MAPLE: 0.5, SUGAR_MAPLE: 0.3, YELLOW_PINE: 0.4},
}
EDGE = {
    "mixed": {
        BLACK_OAK_EDGE: 1, RED_MAPLE_EDGE: 1.5, SCARLET_OAK: 1, BIRCH: 1.2, ASPEN: 0.8, DOUGLAS_FIR_EDGE: 1.5,
        HEMLOCK: 1, NORWAY_SPRUCE: 1, COLORADO_SPRUCE: 0.6, SERVICE_BERRY: 0.8,
        DOGWOOD: 1, ELDER: 0.8,
    },
    "broadleaf": {
        BLACK_OAK_EDGE: 1.2, RED_MAPLE_EDGE: 1.8, SCARLET_OAK: 1.2, BIRCH: 1.4, ASPEN: 1, SERVICE_BERRY: 1,
        DOGWOOD: 1.2, ELDER: 1, HEMLOCK: 0.4,
    },
    "conifer": {
        DOUGLAS_FIR_EDGE: 3, HEMLOCK: 2, NORWAY_SPRUCE: 2, COLORADO_SPRUCE: 1, BIRCH: 0.8, SERVICE_BERRY: 0.6,
    },
    "douglas": {
        DOUGLAS_FIR_EDGE: 4, HEMLOCK: 1.5, RED_MAPLE_EDGE: 0.6, ELDER: 0.8, SERVICE_BERRY: 0.8, DOGWOOD: 0.4,
    },
}
UNDER = {
    "mixed": {
        ELM_SAPLING: 1.4, HOLLY: 1, YEW: 0.6, VIBURNUM: 1, BARBERRY: 0.6, PRIVET: 0.5, DOGWOOD: 0.5,
        ELDER: 0.4,
    },
    "broadleaf": {
        ELM_SAPLING: 1.5, HOLLY: 1, YEW: 0.5, VIBURNUM: 1.2, BARBERRY: 0.8,
        PRIVET: 0.8, DOGWOOD: 0.6, ELDER: 0.4,
    },
    "conifer": {YEW: 1.2, HOLLY: 1, ELM_SAPLING: 0.8, VIBURNUM: 0.6, BARBERRY: 0.4},
    "douglas": {YEW: 1.5, VIBURNUM: 1, ELDER: 0.6, HOLLY: 0.4, DOGWOOD: 0.3},
}
#: The fern on each forest's floor, and how much of it (times the usual).
FERNS = {"mixed": (FERN, 1.0), "broadleaf": (FERN, 1.0), "conifer": (FERN, 0.8), "douglas": (SWORD_FERN, 2.2)}
#: Young trees standing out in the opening, alone or in twos and threes.
MEADOW_TREES = {BIRCH: 1.5, ELM_SAPLING: 1, DOGWOOD: 0.6, ELDER: 0.6, SERVICE_BERRY: 0.5}
#: Taller grass and flowers in the opening, in clumps.
CLUMPS = {SWITCHGRASS: 1, DROPSEED: 0.8, LUPIN: 0.7}

FORESTS = tuple(INTERIOR)


def all_kinds() -> list[Kind]:
    found: dict[Kind, None] = {}
    for table in (INTERIOR, EDGE, UNDER):
        for mix in table.values():
            found.update(dict.fromkeys(mix))
    for mix in (MEADOW_TREES, CLUMPS):
        found.update(dict.fromkeys(mix))
    found[FERN] = None
    found[SWORD_FERN] = None
    return list(found)
