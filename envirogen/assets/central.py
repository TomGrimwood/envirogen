"""SimReady Central: find SimReady assets in plain words, and keep the ones scenes use in a local
library, each package pinned to the commit it came from, with its licence and every file's hash on
record.

    from envirogen.assets import central
    hits = central.search("optical breadboard table", largest=2.0)   # best first
    asset = central.fetch(hits[0].ref)                                # into the library, once
    central.reference(stage, "/World/Lab/Table", asset, xyz=(1, 2, 0))  # assetInfo says what it is
    central.used(stage)                                               # the library assets a stage uses

The search is NVIDIA's public index (`SEARCH`: USD Search over the words and a SigLIP2 embedding of
them). The files come straight from the Hugging Face dataset each asset is published in.

A `Ref` names one USD file exactly: the dataset repo, a commit and the file's path in the repo,
written as huggingface_hub writes it:
``hf://datasets/nvidia/simready-assets@653d91e1…/bin_waste_a04/simready_usd/sm_bin_waste_a04_01.usd``.
Scenes keep their refs in a TOML file of roles (`picks`), not in code.

The library (config location ``central``, by default ``/opt/omniverse/data/assets/SimReadyCentral``):

    <org>/<repo>/<package>/<commit[:12]>/   one package at one commit, every file at its path in the
                                            package; read-only, never changed once written
        asset.json                          where it came from (repo, commit, package id, licence),
                                            its root USDs (up axis, units, size in metres), each
                                            file's size and sha256, when it was fetched
    .store/sha256/<ab>/<sha256>             each file's bytes once: the packages' files are hard
                                            links to these, so a texture many packages ship is
                                            kept once
    catalog.json                            every package version in the library, from the asset.json

Standard library only (and pxr where a stage is involved), so it runs in Blender's Python too.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import tomllib
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .. import config

#: NVIDIA's search index of SimReady assets (public, no key).
SEARCH = "https://nvidia-simready-central.hf.space"
#: Where the packages are published.
HUB = "https://huggingface.co"
USER_AGENT = "envirogen"
#: This library's name in a prim's assetInfo, so `used` can tell its assets from others.
LIBRARY = "SimReadyCentral"
#: The SigLIP2 embedding field the index searches by meaning.
EMBEDDING = "siglip2-embedding.embedding"
#: How many files to download at once.
THREADS = 8

_REF = re.compile(r"^hf://datasets/(?P<repo>[^/@]+/[^/@]+)@(?P<revision>[^/]+)/(?P<path>.+)$")
_INDEX = re.compile(r"^hf://huggingface\.co/datasets/(?P<repo>[^/]+/[^/]+)/resolve/(?P<revision>[^/]+)/(?P<path>.+)$")
_PAGE = re.compile(
    r"^https://huggingface\.co/datasets/(?P<repo>[^/]+/[^/]+)/(?:blob|resolve)/(?P<revision>[^/]+)/(?P<path>.+)$"
)
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class Ref:
    """One USD file in a Hugging Face dataset at one revision (a commit, once `pinned`)."""

    repo: str  # "nvidia/simready-assets"
    revision: str  # a commit sha, or a branch until pinned
    path: str  # in the repo: "<package>/simready_usd/....usd"

    @classmethod
    def parse(cls, text: str) -> Ref:
        """From its own form (``hf://datasets/<repo>@<revision>/<path>``), the search index's
        (``hf://huggingface.co/datasets/<repo>/resolve/<revision>/<path>``) or a Hugging Face page."""
        for pattern in (_REF, _INDEX, _PAGE):
            if m := pattern.match(text.strip()):
                return cls(m["repo"], m["revision"], urllib.parse.unquote(m["path"]))
        raise ValueError(f"not a SimReady Central asset: {text!r}")

    def __str__(self) -> str:
        return f"hf://datasets/{self.repo}@{self.revision}/{self.path}"

    @property
    def package(self) -> str:
        """The package: the repo's top folder the file is in."""
        return self.path.split("/", 1)[0]

    @property
    def inside(self) -> str:
        """The file's path inside its package."""
        return self.path.split("/", 1)[1]

    @property
    def page(self) -> str:
        """The file's page on Hugging Face."""
        return f"{HUB}/datasets/{self.repo}/blob/{self.revision}/{self.path}"

    @property
    def pinned(self) -> bool:
        return bool(_COMMIT.match(self.revision))


@dataclass(frozen=True)
class Hit:
    """A search result: the asset, the index's caption of it, its size in metres (x, y, z) and score."""

    ref: Ref
    caption: str
    size: tuple[float, float, float]
    score: float


@dataclass(frozen=True)
class Asset:
    """A package version in the library and the USD file a `Ref` names in it."""

    ref: Ref
    folder: Path  # the package version's folder
    info: dict = field(repr=False, compare=False)  # its asset.json

    @property
    def usd(self) -> Path:
        return self.folder / self.ref.inside

    @property
    def license(self) -> str:
        return self.info.get("license") or "unknown"

    @property
    def version(self) -> str:
        """Its folder's name: the commit, and what it was made into (``653d91e18201.tex1024``)."""
        return self.folder.name


# --- the index -------------------------------------------------------------------------------------


def _get(url: str, data: bytes | None = None, timeout: float = 120) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if data is not None:
        headers["Content-Type"] = "application/json"
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout) as r:
        return r.read()


def search(
    text: str, *, limit: int = 10, largest: float | None = None, smallest: float | None = None, repos: tuple[str, ...] = ()
) -> list[Hit]:  # fmt: skip
    """USD assets in the index that match `text` (words and meaning), best first. `largest`: none
    longer than this on any side (metres); `smallest`: its longest side at least this; `repos`:
    only from these datasets ("nvidia/simready-assets")."""
    body = {
        "hybrid_text_query": text,
        "vector_queries": [{"field_name": EMBEDDING, "query_type": "text", "query": text}],
        "file_extension_include": "usd*",
        "return_usd_dimensions": True,
        "return_vision_generated_metadata": True,
        "deduplicate_by_hash": True,
        "limit": limit * 3 if (smallest or repos) else limit,
    }
    if largest:
        body |= {f"max_bbox_{a}": largest for a in "xyz"} | {"bbox_use_scaled_dimensions": True}
    hits = []
    for h in json.loads(_get(f"{SEARCH}/search_hybrid", json.dumps(body).encode()))["hits"]:
        s = h["source"]
        try:
            ref = Ref.parse(s["path"])
        except ValueError:
            continue  # not on Hugging Face
        d = s.get("usd_dimensions") or {}
        size = tuple(float(d.get(f"scaled_bbox_dimension_{a}") or 0.0) for a in "xyz")
        if repos and ref.repo not in repos or smallest and max(size) < smallest:
            continue
        caption = next(
            (m["value_text"][0] for m in s.get("plugin_thumbnail_to_vision_metadata_metadata_vlm_generated") or []
             if m.get("name") == "caption" and m.get("value_text")),
            "",
        )  # fmt: skip
        hits.append(Hit(ref, caption, size, float(h.get("rrf_score") or h.get("score") or 0.0)))
    return hits[:limit]


def thumbnail(ref: Ref) -> bytes:
    """The index's picture of an asset (a JPEG)."""
    index = f"hf://huggingface.co/datasets/{ref.repo}/resolve/{ref.revision}/{ref.path}"
    return _get(f"{SEARCH}/images?" + urllib.parse.urlencode({"asset_url": index}))


def thumbnails(hits: list[Hit], folder: str | Path, prefix: str = "") -> list[Path]:
    """Each hit's thumbnail in `folder`, named ``<prefix><rank>_<package>.jpg``, to look through."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def one(k: int) -> Path:
        f = folder / f"{prefix}{k + 1}_{hits[k].ref.package}.jpg"
        f.write_bytes(thumbnail(hits[k].ref))
        return f

    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(one, range(len(hits))))


def pin(ref: Ref) -> Ref:
    """`ref` at the commit its revision names now (a branch such as "main" moves; a commit does not)."""
    if ref.pinned:
        return ref
    info = json.loads(_get(f"{HUB}/api/datasets/{ref.repo}/revision/{urllib.parse.quote(ref.revision, safe='')}"))
    return Ref(ref.repo, info["sha"], ref.path)


# --- the library -----------------------------------------------------------------------------------


def library() -> Path:
    return config.path("central")


def folder_of(ref: Ref, root: Path | None = None) -> Path:
    """Where a package version is (or goes) in the library."""
    return (root or library()) / ref.repo / ref.package / ref.revision[:12]


def _blob(root: Path, sha256: str) -> Path:
    return root / ".store" / "sha256" / sha256[:2] / sha256


def _sha256(file: Path) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _keep(root: Path, tmp: Path, expected: str | None) -> str:
    """Move a downloaded file into the store (read-only) and return its sha256, checking it is the
    one Hugging Face lists."""
    sha = _sha256(tmp)
    if expected and sha != expected:
        tmp.unlink()
        raise OSError(f"downloaded file's sha256 {sha} is not the {expected} Hugging Face lists")
    blob = _blob(root, sha)
    blob.parent.mkdir(parents=True, exist_ok=True)
    if blob.exists():
        tmp.unlink()
    else:
        tmp.chmod(0o444)
        os.replace(tmp, blob)
    return sha


def _link(blob: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(blob, dst)
    except OSError:  # another file system
        shutil.copy2(blob, dst)


def _files(ref: Ref) -> list[dict]:
    """The package's files at its commit: path in the package, size, and sha256 where Hugging Face
    keeps one (large files; small ones are hashed once downloaded)."""
    url = f"{HUB}/api/datasets/{ref.repo}/tree/{ref.revision}/{urllib.parse.quote(ref.package)}?recursive=true"
    out = []
    for f in json.loads(_get(url)):
        if f["type"] == "file":
            out.append({"path": f["path"].split("/", 1)[1], "size": int(f["size"]),
                        "sha256": (f.get("lfs") or {}).get("oid")})  # fmt: skip
    return out


def fetch(ref: Ref | str, *, root: str | Path | None = None) -> Asset:
    """The package `ref` is in, at its commit, in the library: downloaded once (files the store
    already has are linked, not downloaded), checked against Hugging Face's hashes, written to a
    staging folder and moved into place whole. Kept as it is from then on."""
    ref = pin(Ref.parse(ref) if isinstance(ref, str) else ref)
    root = Path(root) if root else library()
    folder = folder_of(ref, root)
    if (folder / "asset.json").exists():
        return Asset(ref, folder, json.loads((folder / "asset.json").read_text()))
    files = _files(ref)
    if not any(f["path"] == ref.inside for f in files):
        raise FileNotFoundError(f"{ref.inside} is not in {ref.repo}/{ref.package} at {ref.revision}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}.", dir=folder.parent))
    downloads = root / ".store" / "incoming"
    downloads.mkdir(parents=True, exist_ok=True)

    def download(f: dict) -> None:
        # One file into the store, unless the store has its bytes already; its sha256 filled in.
        if f["sha256"] and _blob(root, f["sha256"]).exists():
            return
        in_repo = urllib.parse.quote(ref.package + "/" + f["path"])
        fd, name = tempfile.mkstemp(dir=downloads)
        with os.fdopen(fd, "wb") as out:
            out.write(_get(f"{HUB}/datasets/{ref.repo}/resolve/{ref.revision}/{in_repo}", timeout=600))
        f["sha256"] = _keep(root, Path(name), f["sha256"])

    # A package often ships the same bytes twice (Textures/ and source_assets/): each sha once.
    keys = [f["sha256"] or f["path"] for f in files]  # small files have no sha256 until downloaded
    first = {}
    for key, f in zip(keys, files, strict=True):
        first.setdefault(key, f)
    try:
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(download, first.values()))
        for key, f in zip(keys, files, strict=True):
            f["sha256"] = first[key]["sha256"]
            _link(_blob(root, f["sha256"]), staging / f["path"])
        info = _describe(ref, staging, files)
        (staging / "asset.json").write_text(json.dumps(info, indent=1) + "\n")
        (staging / "asset.json").chmod(0o444)
        for p in staging.rglob("*"):
            if p.is_dir():
                p.chmod(0o555)
        staging.chmod(0o555)
        os.replace(staging, folder)
    except BaseException:
        _remove(staging)
        raise
    write_catalog(root)
    return Asset(ref, folder, info)


def _remove(folder: Path) -> None:
    """Remove a package folder (made read-only) and its links; the store keeps the bytes."""
    if not folder.exists():
        return
    for p in [folder, *folder.rglob("*")]:
        if p.is_dir():
            p.chmod(0o755)
    shutil.rmtree(folder)


def _describe(ref: Ref, folder: Path, files: list[dict]) -> dict:
    """asset.json: the package's provenance, licence, root USDs and files."""
    packaging = _json(folder / "com.nvidia.simready.packaging.json")
    roots = _json(folder / ".metadata" / "com.nvidia.simready.root_usds.json").get("entries") or [ref.inside]
    licence_files = sorted(f["path"] for f in files if Path(f["path"]).name.upper().startswith(("LICENSE", "LICENCE")))
    return {
        "library": LIBRARY,
        "repo": ref.repo,
        "package": ref.package,
        "revision": ref.revision,
        "source": f"{HUB}/datasets/{ref.repo}/tree/{ref.revision}/{ref.package}",
        "package_id": packaging.get("package_id"),
        "license": packaging.get("license"),
        "license_files": licence_files,
        "roots": {r: _measure(folder / r) for r in sorted({*roots, ref.inside})},
        "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "files": sorted(files, key=lambda f: f["path"]),
    }


def _json(file: Path) -> dict:
    try:
        return json.loads(file.read_text())
    except (OSError, ValueError):
        return {}


def _measure(usd: Path) -> dict:
    """A USD file's up axis, metres per unit and size in metres (x, y, z of its own axes)."""
    try:
        from ..usd.refs import bounds, units_of, up_axis_of
    except ImportError:  # no pxr here
        return {}
    try:
        lo, hi = bounds(usd)
        unit = units_of(str(usd))
        return {
            "up": up_axis_of(str(usd)),
            "metres_per_unit": unit,
            "size": [round(float(v) * unit, 4) for v in hi - lo],
        }
    except Exception as e:  # a root that does not open is worth knowing, not worth failing the fetch
        return {"error": str(e)}


def versions(root: str | Path | None = None) -> list[dict]:
    """Every package version in the library: its asset.json, with ``folder`` added."""
    root = Path(root) if root else library()
    out = []
    for f in sorted(root.glob("*/*/*/*/asset.json")):
        info = json.loads(f.read_text())
        info["folder"] = str(f.parent.relative_to(root))
        out.append(info)
    return out


def write_catalog(root: str | Path | None = None) -> Path:
    """catalog.json: one row per package version (no file lists: those are in each asset.json)."""
    root = Path(root) if root else library()
    rows = [{k: v for k, v in info.items() if k != "files"} for info in versions(root)]
    file = root / "catalog.json"
    for name, text in (("catalog.json", json.dumps(rows, indent=1) + "\n"), ("README.md", _readme(rows))):
        tmp = root / f".{name}.tmp"
        tmp.write_text(text)
        os.replace(tmp, root / name)
    return file


def _readme(rows: list[dict]) -> str:
    """The library's README: what it is, how it is laid out, and every package version in it."""
    lines = [
        "# SimReady Central library",
        "",
        "SimReady assets found through NVIDIA's SimReady Central search and kept here by",
        "`envirogen.assets.central` (`envirogen central search|fetch|list|verify`). Written by it: do not edit.",
        "",
        "- `<org>/<repo>/<package>/<commit[:12]>/`: a package as published on Hugging Face at that commit,",
        "  read-only. Never change a file in place: a scene recolours with `central.paint`; smaller textures",
        "  are a version of their own beside it (`<commit[:12]>.tex1024/`, `central.reduce`).",
        "- `asset.json` in each: its source, commit, package id, licence, root USDs (up axis, units, size in",
        "  metres) and every file's sha256; `derived` says what a reduced version came from.",
        "- `.store/sha256/`: each file's bytes once; the packages' files are hard links to them.",
        "- `catalog.json`: the table below, for scripts.",
        "",
        "A scene that references one of these says so in the referencing prim's assetInfo (`central.used`).",
        "Check each package's licence before sharing anything made with it.",
        "",
        "| Package version | Licence | Size (m) | Source |",
        "|---|---|---|---|",
    ]
    for r in rows:
        size = next((v.get("size") for v in (r.get("roots") or {}).values() if v.get("size")), None)
        dims = " x ".join(f"{v:.2f}" for v in size) if size else ""
        lines.append(
            f"| [{r['folder']}]({r['folder']}/asset.json) | {r.get('license') or '?'} | {dims} | [{r['repo']}]({r['source']}) |"
        )
    return "\n".join(lines) + "\n"


def verify(root: str | Path | None = None) -> list[str]:
    """Problems in the library: a package's file missing, or not the bytes its asset.json lists."""
    root = Path(root) if root else library()
    bad = []
    for info in versions(root):
        folder = root / info["folder"]
        for f in info["files"]:
            p, blob = folder / f["path"], _blob(root, f["sha256"])
            if not p.exists():
                bad.append(f"{info['folder']}/{f['path']}: missing")
            elif p.stat().st_size != f["size"]:
                bad.append(f"{info['folder']}/{f['path']}: changed")
            elif not (blob.exists() and os.path.samefile(p, blob)) and _sha256(p) != f["sha256"]:
                bad.append(f"{info['folder']}/{f['path']}: changed")  # a copy (not a link) that differs
    return bad


def get(ref: Ref | str, *, root: str | Path | None = None, download: bool = True, textures: int | None = None) -> Asset:
    """The asset from the library, fetched first if it is not there (unless `download` is False).
    With `textures`, its version with no texture larger than that (`reduce`), made once."""
    ref = Ref.parse(ref) if isinstance(ref, str) else ref
    root = Path(root) if root else library()
    if ref.pinned and (folder_of(ref, root) / "asset.json").exists():
        folder = folder_of(ref, root)
        asset = Asset(ref, folder, json.loads((folder / "asset.json").read_text()))
    elif not download:
        raise FileNotFoundError(f"{ref} is not in the library at {root}: `envirogen central fetch` it")
    else:
        asset = fetch(ref, root=root)
    return reduce(asset, textures, root=root) if textures else asset


#: Picture files `reduce` makes smaller.
PICTURES = (".png", ".jpg", ".jpeg")


def reduce(asset: Asset, size: int = 1024, *, root: str | Path | None = None) -> Asset:
    """The package version with every texture at most `size` pixels on its longer side, beside the
    original as ``<commit[:12]>.tex<size>/`` (made once, read-only like the original): the same
    files, linked, but the pictures (halved until small enough, kept at their paths, their new
    bytes in the store). Its asset.json is the original's with the files' new hashes and
    ``derived`` saying from what and how. A scene of many small props wants this: NVIDIA's
    packages carry 4K tiling textures on things a hand across."""
    if asset.info.get("derived"):
        return asset
    root = Path(root) if root else library()
    folder = asset.folder.with_name(f"{asset.folder.name}.tex{size}")
    if (folder / "asset.json").exists():
        return Asset(asset.ref, folder, json.loads((folder / "asset.json").read_text()))
    from PIL import Image  # only here: the rest of this module runs without Pillow

    staging = Path(tempfile.mkdtemp(prefix=f".{folder.name}.", dir=folder.parent))
    files = [dict(f) for f in asset.info["files"]]

    def one(f: dict) -> None:
        src, dst = asset.folder / f["path"], staging / f["path"]
        if f["path"].lower().endswith(PICTURES) and "/.thumbs/" not in f"/{f['path']}":
            try:
                with Image.open(src) as im:
                    factor = 1
                    while max(im.size) // factor > size:
                        factor *= 2
                    if factor > 1:
                        small = im.reduce(factor)
                        fd, name = tempfile.mkstemp(dir=root / ".store" / "incoming", suffix=src.suffix)
                        os.close(fd)
                        small.save(name, format=im.format, **({"compress_level": 1} if im.format == "PNG" else {}))
                        f["sha256"] = _keep(root, Path(name), None)
                        f["size"] = _blob(root, f["sha256"]).stat().st_size
            except (OSError, ValueError):  # a picture Pillow cannot shrink stays as it was
                pass
        _link(_blob(root, f["sha256"]), dst)

    (root / ".store" / "incoming").mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(one, files))
        info = {**asset.info, "files": files, "fetched": asset.info["fetched"],
                "derived": {"from": asset.folder.name, "textures": size, "by": "envirogen.assets.central.reduce",
                            "made": time.strftime("%Y-%m-%dT%H:%M:%S%z")}}  # fmt: skip
        (staging / "asset.json").write_text(json.dumps(info, indent=1) + "\n")
        (staging / "asset.json").chmod(0o444)
        for p in [*staging.rglob("*"), staging]:
            if p.is_dir():
                p.chmod(0o555)
        os.replace(staging, folder)
    except BaseException:
        _remove(staging)
        raise
    write_catalog(root)
    return Asset(asset.ref, folder, info)


def picks(file: str | Path) -> dict[str, Ref]:
    """A scene's assets by role, from a TOML file: a table per role, its ``asset`` a `Ref`
    (anything else in the table, such as a ``note``, is for people)::

        [optical_table]
        asset = "hf://datasets/nvidia/simready-assets@21b045a8…/labware_table_thorlabs_a01/simready_usd/sm_labware_table_thorlabs_a01_01.usda"
        note = "Thorlabs breadboard"
    """
    table = tomllib.loads(Path(file).read_text())
    return {role: Ref.parse(entry["asset"]) for role, entry in table.items()}


# --- in a scene ------------------------------------------------------------------------------------


def record(prim, asset: Asset) -> None:
    """Say on `prim` (in its assetInfo) which library asset it is: identifier (the file), name (the
    package), version (the commit), and the ref, source and licence, so a scene's use of every asset
    can be traced back (`used`)."""
    from pxr import Sdf, Usd

    model = Usd.ModelAPI(prim)
    model.SetAssetIdentifier(Sdf.AssetPath(str(asset.usd)))
    model.SetAssetName(asset.ref.package)
    model.SetAssetVersion(asset.version)
    for key, value in (
        ("library", LIBRARY),
        ("ref", str(asset.ref)),
        ("source", asset.ref.page),
        ("license", asset.license),
    ):
        prim.SetAssetInfoByKey(key, value)


def reference(stage, path: str, asset: Asset, **place) -> object:
    """An Xform at `path` referencing the asset (`envirogen.usd.reference`: units to metres,
    instanceable; `place` as there: xyz, yaw, scale, up, instanceable, attrs), recorded (`record`)."""
    from ..usd.refs import reference as ref_

    prim = ref_(stage, path, asset.usd, **place)
    record(prim, asset)
    return prim


def paint(prim, material) -> None:
    """Every surface of the asset referenced at `prim` in `material`: the scene's own recolour,
    the library's file as it was published. Instancing is turned off on `prim` and inside it
    (the asset instances its own parts), so the binding, stronger than the asset's own, reaches
    every surface; the assetInfo says it was painted and with what."""
    from pxr import Usd, UsdShade

    prim.SetInstanceable(False)
    while inner := [p for p in Usd.PrimRange(prim) if p != prim and p.IsInstanceable()]:
        for p in inner:  # instances inside instances come into view as the outer ones go
            p.SetInstanceable(False)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(material), UsdShade.Tokens.strongerThanDescendants)
    prim.SetAssetInfoByKey("painted", str(UsdShade.Material(material).GetPath()))


def place(stage, root: str, picks: dict[str, Ref], layout: dict, *, textures: int | None = None,
          paints: dict | None = None, classes: dict | None = None, download: bool = True) -> dict[str, list]:  # fmt: skip
    """Each role's copies under `root`: `layout` {role: [(xyz, yaw degrees, scale (one number or one
    an axis)), ...]}, the asset `picks[role]` (fetched if missing unless not `download`; `textures`:
    its version with textures no larger), referenced at ``<root>/<Role>_<nn>`` (`reference`),
    painted with `paints[role]` (a material, `paint`) if given, labelled `classes[role]` for segmentation.
    Returns {role: [prim, ...]}."""
    import math

    from ..usd.tags import semantics

    made = {}
    for role, copies in layout.items():
        asset = get(picks[role], textures=textures, download=download)
        name = "".join(w.capitalize() for w in role.split("_"))
        made[role] = []
        for k, (xyz, yaw, scale) in enumerate(copies):
            prim = reference(stage, f"{root}/{name}_{k + 1:02d}", asset, xyz=xyz, yaw=math.radians(yaw), scale=scale)
            if classes and role in classes:
                semantics(prim, classes[role])
            if paints and role in paints:
                paint(prim, paints[role])
            made[role].append(prim)
    return made


def used(stage) -> list[dict]:
    """Every prim on `stage` that is a library asset: its path, ref, licence and source."""
    from pxr import Usd

    out = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        info = prim.GetAssetInfo()
        if info.get("library") == LIBRARY:
            row = {"prim": str(prim.GetPath()), "ref": info.get("ref"), "license": info.get("license"),
                   "source": info.get("source")}  # fmt: skip
            if info.get("painted"):
                row["painted"] = info["painted"]
            out.append(row)
    return out
