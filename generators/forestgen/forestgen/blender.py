"""Hand a build's terrain, ruin and solid parts to Blender (`blend/make_features.py`), and bind forestgen's
materials on what it makes.

Blender writes `features.usdc` beside the build: the terrain, the ruin stone by stone, the parts handed
to it (logs, stumps, the footbridge, fence posts), and in winter the snow built up on all of them.
The main file (`<Name>.usda`) takes it as its weakest layer, under `forest.usdc`. Without Blender (FORESTGEN_BLENDER
not there), the build makes all of these itself, more plainly.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from envirogen.meshdata import MeshData
from envirogen.tools.blender import BlenderJob
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

HERE = Path(__file__).resolve().parent
BLENDER = Path(os.environ.get("FORESTGEN_BLENDER", Path.home() / "apps/blender-4.5.15-linux-x64/blender"))
SCRIPT = HERE / "blend" / "make_features.py"
#: Materials of what Blender makes itself, by object name.
OWN = {"RuinStones": "/Forest/Looks/RuinStone", "RuinRubble": "/Forest/Looks/RuinStone",
       "RuinCore": "/Forest/Looks/RuinCore", "SnowRuin": "/Forest/Looks/SnowDrift",
       "SnowDeadwood": "/Forest/Looks/SnowDrift", "SnowTimber": "/Forest/Looks/SnowDrift",
       "SnowStockpile": "/Forest/Looks/SnowDrift",
       "TrigTimber": "/Forest/Looks/TrigTimber", "TrigConcrete": "/Forest/Looks/Concrete",
       "TrigVaneWhite": "/Forest/Looks/WhitePaint", "TrigVaneBlack": "/Forest/Looks/BlackPaint",
       "TrigDisc": "/Forest/Looks/Bronze", "TrigMetal": "/Forest/Looks/Galvanised", "TrigCaps": "/Forest/Looks/Aluminium",
       "TrigMarkerPosts": "/Forest/Looks/WhitePaint", "TargetWhite": "/Forest/Looks/WhitePaint",
       "TargetBlack": "/Forest/Looks/BlackPaint", "BenchmarkBolt": "/Forest/Looks/Bronze",
       "CulvertPipe": "/Forest/Looks/Concrete", "CulvertBore": "/Forest/Looks/CulvertBore",
       "CulvertHeadwalls": "/Forest/Looks/Concrete", "CulvertRipRap": "/Forest/Looks/RuinStone",
       "GatePosts": "/Forest/Looks/Timber", "GateSteel": "/Forest/Looks/Galvanised",
       "StockpileHeap": "/Forest/Looks/Gravel", "StockpileCobbles": "/Forest/Looks/RuinStone", "PowerPoles": "/Forest/Looks/PoleTimber",
       "PowerCrossarms": "/Forest/Looks/PoleTimber", "PowerInsulators": "/Forest/Looks/Porcelain",
       "PowerWires": "/Forest/Looks/Conductor", "PowerPoleTags": "/Forest/Looks/Aluminium",
       "PlotPegs": "/Forest/Looks/PegTimber", "PlotTape": "/Forest/Looks/FlaggingTape",
       "PlotTags": "/Forest/Looks/Aluminium", "PlotPaint": "/Forest/Looks/PlotPaint",
       "TrackSurface": "/Forest/Looks/TrackSurface", "TrackStones": "/Forest/Looks/RuinStone",
       "TrackPuddles": "/Forest/Looks/StreamWater",
       "ChurchStones": "/Forest/Looks/ChurchStone", "ChurchBricks": "/Forest/Looks/ChurchBrick",
       "ChurchDressings": "/Forest/Looks/ChurchDressings", "ChurchCore": "/Forest/Looks/ChurchMortar",
       "ChurchPlaster": "/Forest/Looks/ChurchPlaster", "ChurchRoof": "/Forest/Looks/ChurchRoof",
       "ChurchRidge": "/Forest/Looks/ChurchRoof", "ChurchTimber": "/Forest/Looks/TrigTimber",
       "ChurchFloor": "/Forest/Looks/ChurchFloor", "ChurchIron": "/Forest/Looks/ChurchIron",
       "ChurchBell": "/Forest/Looks/Bronze", "Headstones": "/Forest/Looks/Headstone",
       "Candles": "/Forest/Looks/Wax", "LanternMetal": "/Forest/Looks/ChurchIron", "LanternGlass": "/Forest/Looks/LanternGlass",
       "Flames": "/Forest/Looks/Flame",
       "WallRender": "/Forest/Looks/WallRender", "WallBrick": "/Forest/Looks/WallBrick", "WallLime": "/Forest/Looks/WallLime",
       "RoofSlates": "/Forest/Looks/RoofSlates", "RoofBoards": "/Forest/Looks/RoofBoards", "RoofTimber": "/Forest/Looks/RoofTimber",
       "FloorBrick": "/Forest/Looks/FloorBrick", "FloorStone": "/Forest/Looks/FloorStone", "FloorTimber": "/Forest/Looks/StairTimber",
       "Chairs": "/Forest/Looks/Chairs", "Furniture": "/Forest/Looks/Furniture", "Altar": "/Forest/Looks/Altar",
       "StairTimber": "/Forest/Looks/StairTimber", "Boards": "/Forest/Looks/Boards", "BelfryStone": "/Forest/Looks/BelfryStone",
       "BelfryIron": "/Forest/Looks/ChurchIron", "Cross": "/Forest/Looks/Gilt", "PaintingFrame": "/Forest/Looks/Gilt",
       "Painting_ecce_homo": "/Forest/Looks/Painting_ecce_homo", "WellStones": "/Forest/Looks/WellStones",
       "ChurchDressings2": "/Forest/Looks/ChurchDressings", "Rubble": "/Forest/Looks/WellStones",
       "ExtIron": "/Forest/Looks/ChurchIron", "Gutters": "/Forest/Looks/Galvanised", "Doors": "/Forest/Looks/Boards",
       "Gravestones": "/Forest/Looks/Altar",
       "WallStones": "/Forest/Looks/WallStones", "StairMasonry": "/Forest/Looks/WallLime", "TowerStone": "/Forest/Looks/TowerStone",
       "Bricks": "/Forest/Looks/Brick", "WallMortar": "/Forest/Looks/Mortar", "CreeperLeaves": "/Forest/Looks/CreeperLeaf",
       "IvyLeaves": "/Forest/Looks/IvyLeaf", "IvyStems": "/Forest/Looks/Bark", "SnowChurch": "/Forest/Looks/SnowDrift",
       # the adit (its station plates, AditNo_<name>, are named by the build)
       "AditRock": "/Forest/Looks/AditRock", "AditFace": "/Forest/Looks/AditRock", "AditCutRock[LR]": "/Forest/Looks/AditRock",
       "AditQuartz": "/Forest/Looks/AditQuartz", "AditFloor": "/Forest/Looks/AditFloor",
       "AditTimber": "/Forest/Looks/AditTimber", "AditLogs": "/Forest/Looks/AditTimber", "AditSleepers": "/Forest/Looks/AditTimber",
       "AditWoodwork": "/Forest/Looks/AditTimber", "AditHandles": "/Forest/Looks/AditTimber",
       "AditRails": "/Forest/Looks/AditIron", "AditCart": "/Forest/Looks/AditIron", "AditWheels": "/Forest/Looks/AditIron",
       "AditPipe": "/Forest/Looks/AditIron", "AditBrackets": "/Forest/Looks/AditIron", "AditIronwork": "/Forest/Looks/AditIron",
       "AditTools": "/Forest/Looks/AditIron", "AditHooks": "/Forest/Looks/AditIron",
       "AditSpoil": "/Forest/Looks/RuinStone", "AditPins": "/Forest/Looks/Galvanised", "AditTags": "/Forest/Looks/Aluminium",
       "AditPaint": "/Forest/Looks/WhitePaint", "AditCable": "/Forest/Looks/AditCable", "AditHolders": "/Forest/Looks/AditCable",
       "AditBulbs": "/Forest/Looks/AditBulb", "AditBulbsBroken": "/Forest/Looks/AditBulb", "AditWater": "/Forest/Looks/StreamWater",
       "AditRope": "/Forest/Looks/AditRope", "AditSign": "/Forest/Looks/AditSign",
       "AditControlConcrete": "/Forest/Looks/Concrete", "AditControlDisc": "/Forest/Looks/Bronze",
       "AditWitness": "/Forest/Looks/PlotPaint", "AditPrisms": "/Forest/Looks/AditPrism",
       "AditPrismGlass": "/Forest/Looks/AditPrismGlass", "AditPrismBrackets": "/Forest/Looks/AditIron",
       "AditPegs": "/Forest/Looks/PegTimber", "AditNails": "/Forest/Looks/Galvanised", "AditFlagging": "/Forest/Looks/FlaggingTape",
       "AditCave": "/Forest/Looks/AditRock", "AditQuartzCave": "/Forest/Looks/AditQuartz", "AditCaveFloor": "/Forest/Looks/AditFloor",
       "AditCaveRubble": "/Forest/Looks/RuinStone", "AditStulls": "/Forest/Looks/AditTimber",
       # the ore shed
       "ShedCobbles": "/Forest/Looks/RuinStone", "ShedSteel": "/Forest/Looks/ShedSteel",
       "ShedTrusses": "/Forest/Looks/ShedSteel", "ShedConcrete": "/Forest/Looks/Concrete",
       "ShedSheets": "/Forest/Looks/ShedSheets", "ShedSheetsNew": "/Forest/Looks/Galvanised",
       "ShedCladding": "/Forest/Looks/ShedSheets", "ShedTarp": "/Forest/Looks/ShedTarp", "ShedGutters": "/Forest/Looks/ShedSheets",
       "ShedDownpipes": "/Forest/Looks/ShedSheets",
       # the woodcutter's hut (its glass, Glass_hut_<key>, as the chapel's)
       "HutBoards": "/Forest/Looks/HutBoards", "HutFrame": "/Forest/Looks/HutFrame", "HutDoor": "/Forest/Looks/HutBoards",
       "HutPiles": "/Forest/Looks/HutFrame", "HutBearers": "/Forest/Looks/HutFrame", "HutLining": "/Forest/Looks/HutLining",
       "HutRoof": "/Forest/Looks/ShedSheets", "HutTrim": "/Forest/Looks/HutFrame", "HutFlue": "/Forest/Looks/Galvanised",
       "HutLogs": "/Forest/Looks/HutLogs", "HutChips": "/Forest/Looks/HutLogs", "HutSawn": "/Forest/Looks/HutFrame",
       "HutAxe": "/Forest/Looks/AditIron", "SnowHut": "/Forest/Looks/SnowDrift"}


def available() -> bool:
    return BLENDER.exists() and os.environ.get("FORESTGEN_NO_BLENDER") is None


#: Meshes Blender writes that are seen from both sides (glass, roofs from below, leaves).
DOUBLE_SIDED = {"Glass_.*", "Painting_.*", "ChurchRoof.*", "ChurchRidge.*", "IvyLeaves.*", "ChurchPlaster.*",
                "Flames.*", "LanternGlass.*", "RoofSlates.*", "RoofBoards.*", "CreeperLeaves.*",
                "AditBulbs.*", "AditIronwork.*",  # open glass and the open bucket and kibble
                "ShedSheets.*", "ShedTarp.*", "ShedCladding.*", "ShedGutters.*",  # sheets seen from under them too
                "HutRoof.*"}


class Handoff(BlenderJob):
    """What the build gives Blender: the terrain grid, the ruin, and named parts with their materials
    (envirogen's BlenderJob, with forestgen's terrain bound face by face from the site map)."""

    def __init__(self):
        super().__init__()
        self.materials.update(OWN)
        self.double_sided |= DOUBLE_SIDED
        self.ruin: dict | None = None
        self.terrain_faces = None  # function: face centres [n, 2] -> (name, material path) per face
        self.works: dict = {}  # what else Blender makes: trig, targets, culvert, gate, stockpile, power, plot
        #: The ore shed's ground: (its grid, each cell's group, the groups' materials), bound face by face.
        self.shed_ground = None

    def part(self, name: str, group: str, pts, counts, idx, st, material: str, smooth: bool = True) -> None:
        self.mesh(name, MeshData(pts, counts, idx, st), material=material, group=group, smooth=smooth)

    def run(self, folder: Path, season: str, seed: int) -> Path:
        self.meta.update({"season": season, "seed": seed, "ruin": self.ruin, **self.works})
        # The same job as a recent build (only the trees or the season changed): Blender's result then.
        out = super().run(SCRIPT, folder / "features.usdc", folder=folder / "assets" / "blender", blender=BLENDER,
                          echo="make_features:", cache=True,
                          code=(SCRIPT.with_name("chapel.py"), SCRIPT.with_name("adit.py"), SCRIPT.with_name("shed.py"),
                                SCRIPT.with_name("hut.py")))
        self.measured = self.measured or {}
        return out

    def bind(self, file: Path) -> None:
        """Bind each mesh Blender wrote to its material; the terrain's faces by what the site map says."""
        super().bind(file)
        if self.terrain_faces is None:
            return
        layer = Sdf.Layer.FindOrOpen(str(file))
        stage = Usd.Stage.Open(layer)
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh) and prim.GetName() == "Terrain":
                self._terrain(prim)
            if prim.IsA(UsdGeom.Mesh) and prim.GetName() == "ShedDirt" and self.shed_ground is not None:
                self._shed_dirt(prim)
        layer.Save()

    def _shed_dirt(self, prim) -> None:
        """The shed's ground, its faces grouped as the cells under them are (their surface, the four
        their tile blends: envirogen's ground_groups) and each group bound to its GroundBlend."""
        from envirogen import usd as eu
        from envirogen.field import ops

        grid, of_cell, mats = self.shed_ground
        mesh = eu.read_mesh(prim)
        xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        centres = np.c_[mesh.face_centres(), np.ones(mesh.n_faces)] @ xf
        j, i = grid.index(centres[:, :2])
        of_face = np.asarray(of_cell)[j, i]
        UsdShade.MaterialBindingAPI.Apply(prim)
        for k, path in enumerate(mats):
            faces = np.flatnonzero(of_face == k)
            if len(faces):
                sub = UsdGeom.Subset.CreateGeomSubset(UsdGeom.Mesh(prim), f"group{k}", UsdGeom.Tokens.face,
                                                      Vt.IntArray.FromNumpy(faces.astype(np.int32)), UsdShade.Tokens.materialBind)
                eu.bind(sub, path)

    def _terrain(self, prim) -> None:
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get())
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        quads = idx.reshape(-1, 4) if np.all(counts == 4) else None
        centres = pts[quads, :2].mean(1) if quads is not None else np.array(
            [pts[idx[s:s + c], :2].mean(0) for s, c in zip(np.r_[0, np.cumsum(counts)[:-1]], counts)])
        names, mats = self.terrain_faces(centres)
        UsdShade.MaterialBindingAPI.Apply(prim)
        for name, path in mats.items():
            faces = np.flatnonzero(names == name)
            if not len(faces):
                continue
            sub = UsdGeom.Subset.CreateGeomSubset(mesh, name, UsdGeom.Tokens.face,
                                                  Vt.IntArray.FromNumpy(faces.astype(np.int32)),
                                                  UsdShade.Tokens.materialBind)
            UsdShade.MaterialBindingAPI.Apply(sub.GetPrim())
            sub.GetPrim().CreateRelationship("material:binding").SetTargets([Sdf.Path(path)])
