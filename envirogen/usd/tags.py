"""Tags sensors read: SimReady non-visual materials (lidar, radar) and semantic labels (segmentation)."""

from __future__ import annotations

from pxr import Sdf, Usd

NV = "omni:simready:nonvisual"
#: What a material can be made of, as RTX reads it (Isaac Sim's
#: isaacsim.core.experimental.materials data/specifications/base.csv); "none" is unlabelled: one
#: grey diffuser to a lidar.
BASES = (
    "none", "aluminum", "steel", "oxidized_steel", "iron", "oxidized_iron", "silver", "brass", "bronze",
    "oxidized_Bronze_Patina", "tin", "plastic", "fiberglass", "carbon_fiber", "vinyl", "plexiglass", "pvc", "nylon",
    "polyester", "clear_glass", "frosted_glass", "one_way_mirror", "mirror", "ceramic_glass", "asphalt", "concrete",
    "leaf_grass", "dead_leaf_grass", "rubber", "wood", "bark", "cardboard", "paper", "fabric", "skin", "fur_hair",
    "leather", "marble", "brick", "stone", "gravel", "dirt", "mud", "water", "salt_water", "snow", "ice",
    "calibration_lambertian",
)  # fmt: skip
#: What covers it (coating.csv), and what else it is (attribute.csv).
COATINGS = ("none", "paint", "clearcoat", "paint_clearcoat")
ATTRIBUTES = ("none", "emissive", "retroreflective", "single_sided", "visually_transparent")
#: Names written before that RTX does not know, as what they meant: (base, coating). "sand" has no
#: base of its own: dirt is the nearest.
RENAMED = {
    "glass": ("clear_glass", "none"), "leaf": ("leaf_grass", "none"), "leaves": ("leaf_grass", "none"),
    "metal": ("steel", "none"), "painted_metal": ("steel", "paint"), "painted_wood": ("wood", "paint"),
    "aluminium": ("aluminum", "none"), "cloth": ("fabric", "none"), "sand": ("dirt", "none"),
    "soil": ("dirt", "none"), "rock": ("stone", "none"), "grass": ("leaf_grass", "none"),
    "paint": ("steel", "paint"),
}  # fmt: skip


def valid(base: str, coating: str = "none", attributes: tuple[str, ...] = ("none",)) -> tuple[str, str, tuple]:
    """A tag as RTX reads it: an old or loose name (`RENAMED`) as what it meant, a coating that is
    really an attribute (retroreflective) moved to the attributes. Raises on a name it cannot place."""
    coating = coating or "none"
    attrs = tuple(a for a in attributes if a and a != "none")
    if coating in ATTRIBUTES and coating not in COATINGS:
        attrs, coating = (*attrs, coating), "none"
    if base in RENAMED:
        base, renamed_coating = RENAMED[base]
        coating = renamed_coating if coating == "none" else coating
    if base not in BASES:
        raise ValueError(f"{base!r} is not a non-visual material RTX knows (envirogen.usd.tags.BASES)")
    if coating not in COATINGS:
        raise ValueError(f"{coating!r} is not a non-visual coating ({', '.join(COATINGS)})")
    bad = [a for a in attrs if a not in ATTRIBUTES]
    if bad:
        raise ValueError(f"{bad} are not non-visual attributes ({', '.join(ATTRIBUTES)})")
    return base, coating, attrs or ("none",)


def nonvisual(prim: Usd.Prim, base: str, coating: str = "none", attributes: tuple[str, ...] = ("none",)) -> None:
    """SimReady non-visual material on a Material prim: what lidar and radar see it as (e.g. base
    "leaf_grass", "dirt", "gravel", "concrete", "aluminum"; coating "paint", "none"), made `valid`
    first."""
    prim = prim.GetPrim() if hasattr(prim, "GetPrim") else prim
    base, coating, attributes = valid(base, coating, attributes)
    prim.CreateAttribute(f"{NV}:base", Sdf.ValueTypeNames.Token, custom=True).Set(base)
    prim.CreateAttribute(f"{NV}:coating", Sdf.ValueTypeNames.Token, custom=True).Set(coating)
    prim.CreateAttribute(f"{NV}:attributes", Sdf.ValueTypeNames.TokenArray, custom=True).Set(list(attributes))


def nonvisual_of(prim: Usd.Prim) -> str | None:
    attr = prim.GetAttribute(f"{NV}:base")
    return attr.Get() if attr else None


def nonvisual_spec(layer: Sdf.Layer, path: str | Sdf.Path, base: str, coating: str = "none",
                   attributes: tuple[str, ...] = ("none",)) -> None:  # fmt: skip
    """`nonvisual` written straight into `layer` at `path` (an over where nothing is defined), for
    a layer that is not a stage's edit target: an asset's own layer, a wrapper over a pack."""
    base, coating, attributes = valid(base, coating, attributes)
    spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(str(path)))
    for name, kind, value in ((f"{NV}:base", Sdf.ValueTypeNames.Token, base),
                              (f"{NV}:coating", Sdf.ValueTypeNames.Token, coating),
                              (f"{NV}:attributes", Sdf.ValueTypeNames.TokenArray, list(attributes))):  # fmt: skip
        attr = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, kind, Sdf.VariabilityVarying, True)
        attr.default = value


def semantics(prim: Usd.Prim, labels: str | list[str], taxonomy: str = "class") -> None:
    """Semantic labels (UsdSemantics' SemanticsLabelsAPI, as Isaac Sim's Replicator reads them):
    ``semantics(prim, "vegetation")`` or several labels."""
    prim = prim.GetPrim() if hasattr(prim, "GetPrim") else prim
    labels = [labels] if isinstance(labels, str) else list(labels)
    prim.AddAppliedSchema(f"SemanticsLabelsAPI:{taxonomy}")
    attr = prim.CreateAttribute(f"semantics:labels:{taxonomy}", Sdf.ValueTypeNames.TokenArray, custom=False)
    attr.SetVariability(Sdf.VariabilityUniform)
    attr.Set(labels)


def semantics_spec(layer: Sdf.Layer, path: str | Sdf.Path, labels: str | list[str], taxonomy: str = "class") -> None:
    """`semantics` written straight into `layer` at `path` (an over where nothing is defined)."""
    labels = [labels] if isinstance(labels, str) else list(labels)
    spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(str(path)))
    schemas = spec.GetInfo("apiSchemas") if spec.HasInfo("apiSchemas") else Sdf.TokenListOp()
    api = f"SemanticsLabelsAPI:{taxonomy}"
    if api not in schemas.prependedItems:
        schemas = Sdf.TokenListOp.Create(prependedItems=[*schemas.prependedItems, api])
        spec.SetInfo("apiSchemas", schemas)
    name = f"semantics:labels:{taxonomy}"
    attr = spec.attributes.get(name) or Sdf.AttributeSpec(
        spec, name, Sdf.ValueTypeNames.TokenArray, Sdf.VariabilityUniform, False
    )
    attr.default = labels
