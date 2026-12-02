"""What sensors read off a built scene besides its looks, put on every part of it: each material's
SimReady non-visual material (what lidar and radar take it to be made of: `usd.tags.BASES`) and
each object's semantic class (what segmentation labels it: Replicator's `SemanticsLabelsAPI:class`).

    report = tagging.tag("/opt/omniverse/data/scenes/Curb/Curb.usda")

Works on any scene (envirogen's builds call it last; forestgen's or anyone's can be given), from
names alone: a material by its own name, then its shaders' and textures' names, then what it
belongs to (a tree, a machine); an object by its name, or its group's. A material that already has
a valid tag keeps it; one RTX does not know (`usd.tags.RENAMED`) is put right.

What each material is made of was decided by looking at it (`DECIDED_FILE`,
envirogen/data/materials.json: the asset it comes from and its name, or its name alone, to base and
coating), and that comes first; the name rules below only cover what has not been looked at yet,
and `survey` lists everything to look at.

Where each goes, so it holds and nothing downloaded is written to:

- tags on the scene's own prims (materials, objects) go in `tags.usda`, the strongest sublayer of
  the scene's root file;
- a material inside an instanced asset cannot be changed from the scene: its tag goes in the
  asset's own layer when that is the scene's (in its folder), else in a wrapper over the asset
  (`tagged/<name>.usda`: the asset as a sublayer, the tags over it) that the scene's layers then
  reference instead.

What could not be placed is reported (`unknown`), to add a rule for, not guessed at.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from pxr import Pcp, Sdf, Usd, UsdGeom, UsdShade

from .usd.tags import NV, nonvisual_spec, semantics_spec, valid

#: Materials looked at and decided: "asset/material" or "material" (as `key` makes them) to
#: [base, coating, attributes?]; base "skip" for what is not to be tagged (a sky, a flame).
DECIDED_FILE = Path(__file__).parent / "data" / "materials.json"


def decided() -> dict[str, tuple]:
    """`DECIDED_FILE` as key -> (base, coating, attributes)."""
    if not DECIDED_FILE.exists():
        return {}
    table = json.loads(DECIDED_FILE.read_text())
    return {k: (v[0], v[1] if len(v) > 1 else "none", tuple(v[2]) if len(v) > 2 else ("none",))
            for k, v in table.items() if not k.startswith("_")}  # fmt: skip


def key(mat: Usd.Prim) -> tuple[str, str]:
    """A material's keys in `DECIDED_FILE`: the asset file it is defined in (its weakest spec's
    file, the one that made it) with its name, and its name alone."""
    stack = mat.GetPrimStack()
    origin = Path(stack[-1].layer.identifier).stem if stack else ""
    return f"{origin}/{mat.GetName()}", mat.GetName()


#: Objects looked at and decided: "Group/Name" or "Name" (shell patterns allowed, the first that
#: matches) to a class; "skip" for what is not to be labelled (a flame).
OBJECTS_FILE = Path(__file__).parent / "data" / "objects.json"


def decided_objects() -> dict[str, str]:
    if not OBJECTS_FILE.exists():
        return {}
    return {k: v for k, v in json.loads(OBJECTS_FILE.read_text()).items() if not k.startswith("_")}


def object_kind(prim: Usd.Prim, table: dict[str, str] | None = None) -> str | None:
    """An object's class: as `OBJECTS_FILE` decides it ("skip" for none), else by its name."""
    table = decided_objects() if table is None else table
    name, group = prim.GetName(), prim.GetParent().GetName()
    full = f"{group}/{name}"
    for k, v in table.items():
        if k in (full, name) or fnmatch.fnmatchcase(full, k) or fnmatch.fnmatchcase(name, k):
            return v
    return kind_of(name)


#: The file the scene's own tags go in, and the folder of wrappers over assets it cannot write.
LAYER, WRAPPERS, REPORT = "tags.usda", "tagged", "tags.json"

#: What a material is made of, by the words in its names: (pattern, base), the first that matches.
#: Tried on the material's own name first, then its shaders' and textures' names.
MATERIALS = [
    (r"\bsky", None),  # the sky's own: nothing a beam hits
    (r"frosted", "frosted_glass"),
    (r"one ?way ?mirror", "one_way_mirror"),
    (r"mirror", "mirror"),
    (r"glass|window|windscreen|windshield|\blens", "clear_glass"),
    (r"\btyres?\b|\btires?\b|rubber", "rubber"),
    (r"\bpvc\b", "pvc"),
    (r"vinyl", "vinyl"),
    (r"plastic|\bcones?\b", "plastic"),
    (r"fall ?leaves|leaf ?litter|\bdead\b|dead ?leaf|dry ?grass|straw|\bhay\b|litter|withered", "dead_leaf_grass"),
    (r"bark|trunk|branch|twig|\blogs?\b|log ?ends?|stump|deadwood|rotten", "bark"),
    (
        r"leaf|leaves|needle|foliage|frond|fern|\bivy\b|moss|grass|hedge|shrub|bush|privet|holly|barberry|"
        r"conifer|\bclumps?\b|tufts?|\bweeds?\b|reed|lichen|clover|bramble|petal|flower",
        "leaf_grass",
    ),  # fmt: skip
    (r"\bsnow", "snow"),
    (r"\bice\b|\bicy\b", "ice"),
    (r"water|stream|river|\bponds?\b|puddle|\blake", "water"),
    (r"\bmud", "mud"),
    (r"asphalt|tarmac|bitumen|road ?paint|\broad\b", "asphalt"),
    (r"concrete|cement|\bkerbs?\b|\bcurbs?\b|mortar|plaster|\bjoint\b", "concrete"),
    (r"brick", "brick"),
    (r"marble", "marble"),
    (r"gravel|pebble|ballast|aggregate|\bchips?\b|scree", "gravel"),
    (r"stone|\brocks?\b|boulder|cobble|slate|granite|flint|basalt|masonry|ashlar", "stone"),
    (r"dirt|soil|earth|ground|\bfill\b|clay|\bsand|dust|terrain|meadow|\bfloor\b|\bmound|\bpile", "dirt"),
    (r"brass", "brass"),
    (r"bronze|copper", "bronze"),
    (r"alumin", "aluminum"),
    (r"\brust|corrod|oxidi", "oxidized_steel"),
    (
        r"steel|metal|\biron\b|chrome|\bbolts?\b|\bnuts?\b|chain|bucket|\bblades?\b|hydraulic|cylinder|\brims?\b|"
        r"\bhubs?\b|axle|exhaust|\bwires?\b|cable|pylon|\bmast\b|\bvane\b|\bplate\b",
        "steel",
    ),  # fmt: skip
    (
        r"wood|timber|plank|\bboards?\b|\bbeams?\b|\bpews?\b|\bdoors?\b|fence|\bposts?\b|\bgates?\b|bench|"
        r"pallet|crate|\bstakes?\b|\bpegs?\b|handle|\btable\b|\bchair",
        "wood",
    ),  # fmt: skip
    (r"leather", "leather"),
    (r"fabric|cloth|canvas|textile|\bseats?\b|cushion|\bflags?\b|carpet|curtain", "fabric"),
    (r"\bskin\b", "skin"),
    (r"\bhair\b|\bfur\b", "fur_hair"),
    (r"cardboard|carton", "cardboard"),
    (r"paper", "paper"),
]
#: What a material is made of when its names say nothing, by what it belongs to (the prims above it
#: and the asset files it comes from): (pattern, base, coating).
OWNERS = [
    (
        r"vehicle|truck|excavator|loader|dozer|tractor|\bcars?\b|\bute\b|wagon|\bvans?\b|toyota|machine|volvo|\bman tgx|\btgx|\bewr|grader|"
        r"roller|trailer|tipper",
        "steel",
        "paint",
    ),  # fmt: skip
    (r"\bcones?\b|traffic", "plastic", "none"),
    (
        r"tree|spruce|pine|\boak\b|maple|birch|aspen|beech|\bash\b|\belm\b|\bfir\b|hemlock|locust|poplar|willow|"
        r"cedar|larch|holly|privet|dogwood|elder|barberry|sapling|shrub",
        "leaf_grass",
        "none",
    ),  # fmt: skip
    (
        r"church|chapel|ruin|building|tower|cloister|porch|wall|\bgraves?\b|gravestone|headstone|\btombs?\b",
        "stone",
        "none",
    ),
    (r"bridge|fence|\bgate\b|bench|\bpews?\b", "wood", "none"),
]
#: Painted, by its names: what is coated.
PAINTED = r"paint|painted|lacquer|enamel|\bbody\b|\bcab\b|chassis"

#: What an object is, by its name: (pattern, class), the first that matches. Classes are plain
#: nouns a segmentation model learns.
CLASSES = [
    (r"\bgraves?\b|gravestones?|headstones?|\btombs?\b", "gravestone"),
    (r"power ?line|pylon|\bwires?\b", "power_line"),
    (r"culvert", "culvert"),
    (r"bridge", "bridge"),
    (r"stockpile|\bspoil\b|\bpiles?\b", "stockpile"),
    (r"\bcones?\b|traffic ?cone", "traffic_cone"),
    (r"barrier|jersey", "barrier"),
    (r"\bcurbs?\b|\bkerbs?\b", "curb"),
    (r"\bpegs?\b|\bstakes?\b|\btrig\b|benchmark|\bcontrol\b|\btargets?\b|\bgcps?\b|survey", "survey_marker"),
    (r"shovel|spade|range ?poles?|\btools?\b", "tool"),
    (
        r"vehicle|truck|excavator|loader|dozer|tractor|\bcars?\b|\bute\b|wagon|\bvans?\b|toyota|machine|volvo|\btgx|\bewr|grader|trailer",
        "vehicle",
    ),  # fmt: skip
    (r"church|chapel|\bruins?\b|building|house|\bshed\b|cloister|porch|tower|sacristy", "building"),
    (r"\bgates?\b", "gate"),
    (r"fence", "fence"),
    (r"\bpipes?\b", "pipe"),
    (r"\bplates?\b", "road_plate"),
    (r"solar", "solar_panel"),
    (r"\bflags?\b|flagstick", "flagstick"),
    (r"\bsigns?\b", "sign"),
    (r"fallen ?leaves|leaf ?litter", "leaf_litter"),
    (r"deadwood|\blogs?\b|log ?ends|stumps?|rotten", "deadwood"),
    (
        r"\btrees?\b|canopy|tree ?line|understor|spruce|pine|\boak\b|maple|birch|aspen|beech|\bash\b|\belm\b|\bfir\b|"
        r"hemlock|locust|poplar|willow|cedar|larch|skyline",
        "tree",
    ),  # fmt: skip
    (
        r"grass|tufts?|\bclumps?\b|ferns?|shrubs?|bush|hedge|weeds?|flowers?|vegetation|foliage|meadow|opening",
        "vegetation",
    ),
    (r"\brocks?\b|boulders?|stones?|cobbles?|gravel|pebbles?", "rock"),
    (r"stream|river|water|\bponds?\b|\blake\b", "water"),
    (r"\broads?\b|\btracks?\b|\bpaths?\b", "road"),
    (r"ditch|drain|trench", "ditch"),
    (r"ground|terrain|surround|\bplain\b|\bfloor\b|\bsoil\b|\bbank\b", "ground"),
    (r"horizon|mountains?", "mountain"),
]
#: Prims that are no object: what they hold is not labelled.
NOT_OBJECTS = r"^(looks|materials|cameras|environment|render|lights?|kinds|prototypes|sky|skies|site)$"
#: How deep under a scene's top prims a mixed group is looked into for objects of their own.
DEPTH = 4


def words(*names: str) -> str:
    """Names as lowercase words: camelCase, digits, underscores and dots split apart."""
    out = []
    for name in names:
        name = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
        name = re.sub(r"[^A-Za-z]+", " ", name)
        out.append(name.lower().strip())
    return " ".join(w for w in out if w)


def made_of(*names: str) -> tuple[str, str] | None | bool:
    """(base, coating) for a material by `names` (`MATERIALS`, then painted or not); False when it
    is a sky's (not to be tagged); None when nothing matches."""
    said = words(*names)
    for pattern, base in MATERIALS:
        if re.search(pattern, said):
            if base is None:
                return False
            painted = re.search(PAINTED, said) and base in ("steel", "aluminum", "wood", "iron", "concrete", "plastic")
            return base, "paint" if painted or "road paint" in said else "none"
    return None


def owned_by(*names: str) -> tuple[str, str] | None:
    """(base, coating) for a material by what it belongs to (`OWNERS`), else None."""
    said = words(*names)
    for pattern, base, coating in OWNERS:
        if re.search(pattern, said):
            return base, coating
    return None


def kind_of(name: str) -> str | None:
    """An object's class by its name (`CLASSES`), else None."""
    said = words(name)
    for pattern, cls in CLASSES:
        if re.search(pattern, said):
            return cls
    return None


def _material_names(mat: Usd.Prim) -> list[str]:
    """Its shaders' names, their MDL modules and sub-identifiers, and their textures' file names."""
    out = []
    for p in Usd.PrimRange(mat, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdShade.Shader):
            continue
        out.append(p.GetName())
        for attr in p.GetAttributes():
            if (
                attr.GetTypeName() != Sdf.ValueTypeNames.Asset
                and attr.GetName() != "info:mdl:sourceAsset:subIdentifier"
            ):
                continue
            v = attr.Get()
            v = getattr(v, "path", v)
            if v:
                out.append(Path(str(v)).stem)
    return out


def _owners(mat: Usd.Prim) -> list[str]:
    """The names of the prims above `mat` and of the files its prim comes from."""
    out = [p.GetName() for p in _ancestors(mat)]
    out += [Path(s.layer.identifier).stem for s in mat.GetPrimStack()]
    return out


def _ancestors(prim: Usd.Prim):
    p = prim.GetParent()
    while p and not p.IsPseudoRoot():
        yield p
        p = p.GetParent()


def _chain(prim: Usd.Prim) -> list[Pcp.NodeRef]:
    """The arcs from the scene (first) to the strongest node with an opinion on `prim`."""
    index = prim.GetPrimIndex()
    nodes = []

    def walk(n):
        nodes.append(n)
        for c in n.children:
            walk(c)

    walk(index.rootNode)
    n = next((n for n in nodes if n.hasSpecs), index.rootNode)
    chain = [n]
    while n.arcType != Pcp.ArcTypeRoot:
        n = n.parent
        chain.append(n)
    return chain[::-1]


def tag(scene: str | Path, *, folder: str | Path | None = None) -> dict:
    """Tag everything in `scene` (its root file) for lidar and segmentation, writing only in its
    `folder` (default: the root file's), and say what was done (also written to `tags.json`
    there): materials tagged by base, put right, already right; objects labelled by class; assets
    wrapped; what could not be told (`unknown`)."""
    scene = Path(scene).resolve()
    folder = Path(folder).resolve() if folder else scene.parent
    root = Sdf.Layer.FindOrOpen(str(scene))
    here = f"./{LAYER}"
    if here not in root.subLayerPaths:
        root.subLayerPaths.insert(0, here)
        root.Save()
    tags_path = folder / LAYER
    tags = Sdf.Layer.FindOrOpen(str(tags_path)) if tags_path.exists() else Sdf.Layer.CreateNew(str(tags_path))
    tags.Clear()
    tags.documentation = "What sensors read off the scene: SimReady non-visual materials (lidar, radar) and semantic classes (segmentation). Written by envirogen.tagging: do not edit by hand."  # noqa: E501
    tags.Save()  # empty first, so the stage below reads the materials' own tags
    stage = Usd.Stage.Open(str(scene))

    def ours(layer: Sdf.Layer) -> bool:
        real = layer.realPath
        return bool(real) and Path(real).resolve().is_relative_to(folder)

    report = {"tagged": Counter(), "decided": 0, "renamed": 0, "kept": 0, "skipped": 0, "guessed": Counter(),
              "unknown": Counter(), "wrapped": [], "classes": Counter(), "unlabelled": []}  # fmt: skip
    table = decided()
    wrappers: dict[str, Sdf.Layer] = {}
    touched: dict[str, Sdf.Layer] = {}
    done: set = set()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        source = prim.GetPrimInPrototype() if prim.IsInstanceProxy() else prim
        seen = str(source.GetPath())
        if seen in done:
            continue
        done.add(seen)
        have = prim.GetAttribute(f"{NV}:base")
        have = have.Get() if have and have.HasAuthoredValue() else None
        full, name = key(prim)
        want = table.get(full) or table.get(name)
        if want is not None:
            want = False if want[0] == "skip" else want
            report["decided"] += 1
        elif have and have != "none":
            try:
                coating = prim.GetAttribute(f"{NV}:coating").Get() or "none"
                attrs = tuple(prim.GetAttribute(f"{NV}:attributes").Get() or ("none",))
                fixed = valid(have, coating, attrs)
            except ValueError:
                fixed = None
            if fixed and fixed == (have, coating, attrs):
                report["kept"] += 1
                continue
            want = fixed or made_of(prim.GetName(), *_material_names(prim))
            if want:
                report["renamed"] += 1
        if want is None:
            report["guessed"][full] += 1
            want = made_of(prim.GetName())
            if want is None:
                want = made_of(*_material_names(prim))
            if want is None:
                want = owned_by(*_owners(prim))
        if want is False:
            report["skipped"] += 1
            continue
        if not want:
            report["unknown"][prim.GetName()] += 1
            continue
        base, coating, attrs = want if len(want) == 3 else (*want, ("none",))
        if not prim.IsInstanceProxy():
            nonvisual_spec(tags, prim.GetPath(), base, coating, attrs)
        else:
            chain = _chain(source)
            node = next((n for n in chain[1:] if ours(n.layerStack.identifier.rootLayer)), None)
            if node is not None:
                layer = node.layerStack.identifier.rootLayer
                touched[layer.identifier] = layer
            else:
                node = chain[1] if len(chain) > 1 else chain[0]
                layer = _wrapper(node.layerStack.identifier.rootLayer, folder, wrappers)
            nonvisual_spec(layer, node.path, base, coating, attrs)
        report["tagged"][base] += 1
    _label(stage, tags, report)
    tags.Save()
    for layer in [*touched.values(), *wrappers.values()]:
        layer.Save()
    # The scene's layers reference the wrappers instead of what they wrap.
    wrapped = {os.path.realpath(k): w for k, w in wrappers.items()}
    for layer in stage.GetUsedLayers():
        if not ours(layer) or layer.identifier in (tags.identifier, root.identifier) and not wrapped:
            continue
        if Path(layer.realPath).resolve().is_relative_to(folder / WRAPPERS):
            continue
        changed = False
        for dep in layer.GetCompositionAssetDependencies():
            target = os.path.realpath(layer.ComputeAbsolutePath(dep))
            if target in wrapped:
                rel = os.path.relpath(wrapped[target].realPath, Path(layer.realPath).parent)
                layer.UpdateExternalReference(dep, rel if rel.startswith(".") else f"./{rel}")
                changed = True
        if changed:
            layer.Save()
    report["wrapped"] = sorted(Path(w.realPath).name for w in wrappers.values())
    out = {k: (dict(v.most_common()) if isinstance(v, Counter) else v) for k, v in report.items()}
    (folder / REPORT).write_text(json.dumps(out, indent=1))
    return out


def survey(scene: str | Path) -> list[dict]:
    """Every distinct material in `scene`, without writing anything: its keys (`key`), its own tag,
    its shaders' and textures' names, what it belongs to, what `DECIDED_FILE` says and what the name
    rules would guess: what to look at to decide it."""
    stage = Usd.Stage.Open(str(Path(scene).resolve()))
    table, seen, out = decided(), set(), []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        full, name = key(prim)
        if full in seen:
            continue
        seen.add(full)
        have = prim.GetAttribute(f"{NV}:base")
        guess = made_of(prim.GetName()) or made_of(*_material_names(prim)) or owned_by(*_owners(prim))
        out.append({"key": full, "name": name, "has": have.Get() if have and have.HasAuthoredValue() else None,
                    "decided": table.get(full) or table.get(name), "guess": guess,
                    "shaders": sorted(set(_material_names(prim)))[:12], "owners": _owners(prim)[:6],
                    "example": str(prim.GetPath())})  # fmt: skip
    return out


def _wrapper(asset: Sdf.Layer, folder: Path, wrappers: dict) -> Sdf.Layer:
    """The wrapper over `asset` in the scene's `tagged/` folder: the asset as its sublayer, its
    units and default prim, for tags to go over (made once, reused)."""
    key = asset.realPath or asset.identifier
    if key in wrappers:
        return wrappers[key]
    stem = Path(key).stem
    path = folder / WRAPPERS / f"{stem}_{hashlib.sha1(key.encode()).hexdigest()[:6]}.usda"
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.FindOrOpen(str(path)) if path.exists() else Sdf.Layer.CreateNew(str(path))
    layer.Clear()
    layer.subLayerPaths = [key]
    for field in ("defaultPrim", "upAxis", "metersPerUnit"):
        if asset.pseudoRoot.HasInfo(field):
            layer.pseudoRoot.SetInfo(field, asset.pseudoRoot.GetInfo(field))
    layer.documentation = (
        f"{Path(key).name} with what sensors read of its materials over it. Written by envirogen.tagging."
    )
    wrappers[key] = layer
    return layer


def _label(stage: Usd.Stage, tags: Sdf.Layer, report: dict) -> None:
    """Each object's semantic class, on the object or on its group when all in it are one kind."""

    def objects(prim):
        return [c for c in prim.GetChildren() if not re.match(NOT_OBJECTS, c.GetName().lower())]

    def whole(prim) -> bool:  # one thing: labelled as it is, not looked into
        return prim.IsInstance() or prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.PointInstancer)

    table = decided_objects()

    def visit(prim, above: str | None, depth: int) -> None:
        own = object_kind(prim, table)
        if own == "skip":
            return
        cls = own or above
        kids = [] if whole(prim) else objects(prim)
        kinds = {object_kind(k, table) for k in kids} - {"skip"}
        mixed = kids and depth < DEPTH and (len(kinds - {None}) > 1 or (None in kinds and kinds != {None} and not cls))
        if mixed:
            for k in kids:
                visit(k, cls, depth + 1)
            return
        if cls is None and len(kinds - {None}) == 1:
            cls = next(iter(kinds - {None}))
        if cls is None and kids and depth < DEPTH:
            for k in kids:
                visit(k, None, depth + 1)
            return
        if cls is None:
            report["unlabelled"].append(str(prim.GetPath()))
            return
        semantics_spec(tags, prim.GetPath(), cls)
        report["classes"][cls] += 1

    for top in stage.GetPseudoRoot().GetChildren():
        if re.match(NOT_OBJECTS, top.GetName().lower()):
            continue
        for prim in objects(top):
            visit(prim, object_kind(top, table), 1)
