"""What is where in a range, written into its USD for a checker to read (nothing beside it):
standard USD, hidden from every sensor.

- A target's face: an invisible quad at `/World/Truth/Targets/<name>`, its points the face's
  corners (bottom left, bottom right, top right, top left, seen from the front), bound to a
  material with the target's `omni:simready:nonvisual` words, labelled (UsdSemantics, taxonomy
  `TARGET`) with its name.
- An AprilTag: an invisible quad at `/World/Truth/Tags/<family>_<id>`, its points the tag's
  corners as OpenCV gives them (top left, top right, bottom right, bottom left), labelled
  (taxonomy `TAG`) "<family>:<id>".
- The angle sphere: its mesh labelled (taxonomy `RANGE`) `SPHERE`.
- A reflectance bench: its cards' Xform labelled (taxonomy `RANGE`) `BENCH`; each card a target
  named `grey<percent>_<angle>deg_<metres>m`.
- A bay of worksite: its features' Xform labelled (taxonomy `RANGE`) `SITE`.
"""

from __future__ import annotations

from envirogen.usd import tags as labels
from pxr import Gf, Usd, UsdGeom

TARGET, TAG, RANGE, SPHERE, BENCH, SITE = (
    "target",
    "apriltag",
    "range",
    "angle_sphere",
    "reflectance_bench",
    "worksite_bay",
)


def _quad(stage: Usd.Stage, path: str, corners) -> UsdGeom.Mesh:
    if stage.GetPrimAtPath(path):
        raise ValueError(f"{path} is on record already: each target and tag once.")
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*c) for c in corners])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)  # no camera or lidar sees it
    return mesh


def target(stage: Usd.Stage, t, corners) -> None:
    """Target `t` (a `lane.Target`) on record: its face's `corners` and its lidar material."""
    from . import lane

    name = t.name.replace("+", "p").replace("-", "m")
    mesh = _quad(stage, f"/World/Truth/Targets/{name}", corners)
    from pxr import UsdShade

    material = lane._material(stage, f"/World/Truth/Looks/{name}", t, None)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    labels.semantics(mesh.GetPrim(), t.name, TARGET)


def tag(
    stage: Usd.Stage, number: int, corners, family: str = "tag36h11", root: str = "/World/Truth"
) -> None:
    """AprilTag `number` of `family` on record under `root`: its corners, OpenCV's order."""
    mesh = _quad(stage, f"{root}/Tags/{family}_{number}", corners)
    labels.semantics(mesh.GetPrim(), f"{family}:{number}", TAG)


def sphere(prim: Usd.Prim) -> None:
    """The angle sphere's mesh marked as such."""
    labels.semantics(prim, SPHERE, RANGE)


def bench(prim: Usd.Prim) -> None:
    """A reflectance bench's cards (their Xform) marked as such."""
    labels.semantics(prim, BENCH, RANGE)


def site(prim: Usd.Prim) -> None:
    """A bay of worksite in a range (its features' Xform) marked as such."""
    labels.semantics(prim, SITE, RANGE)
