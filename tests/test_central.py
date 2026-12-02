"""envirogen.assets.central against a pretend Hugging Face (no network)."""

import hashlib
import json

import pytest
from pxr import Usd, UsdGeom

from envirogen.assets import central

REV = "0123456789abcdef0123456789abcdef01234567"
USD = b'#usda 1.0\n(\n defaultPrim = "Case"\n metersPerUnit = 1\n upAxis = "Z"\n)\ndef Cube "Case" {\n double size = 0.5\n}\n'
TEXTURE = b"\x89PNG pretend texture"
PACKAGING = json.dumps({"package_id": "simready.hf.acme.props.case_a01", "license": "CC-BY-4.0"}).encode()
#: The package as Hugging Face lists it: path in the repo -> bytes. The texture twice (as packages
#: ship it in Textures/ and source_assets/), large files with their sha256, small ones without.
FILES = {
    "case_a01/com.nvidia.simready.packaging.json": PACKAGING,
    "case_a01/.metadata/LICENSE.txt": b"Attribution 4.0 International",
    "case_a01/simready_usd/sm_case_a01.usda": USD,
    "case_a01/simready_usd/Textures/t_case_alb.png": TEXTURE,
    "case_a01/simready_usd/source_assets/t_case_alb.png": TEXTURE,
}
LARGE = {"case_a01/simready_usd/Textures/t_case_alb.png", "case_a01/simready_usd/source_assets/t_case_alb.png"}
REF = central.Ref("acme/props", REV, "case_a01/simready_usd/sm_case_a01.usda")


@pytest.fixture
def hub(monkeypatch):
    """Serve FILES as Hugging Face would; record what was downloaded."""
    got = []

    def get(url, data=None, timeout=120):
        if "/api/datasets/acme/props/tree/" in url:
            return json.dumps(
                [{"type": "directory", "path": "case_a01/simready_usd"}]
                + [
                    {
                        "type": "file",
                        "path": p,
                        "size": len(b),
                        "oid": "git",
                        **({"lfs": {"oid": hashlib.sha256(b).hexdigest()}} if p in LARGE else {}),
                    }
                    for p, b in FILES.items()
                ]  # fmt: skip
            ).encode()
        prefix = f"https://huggingface.co/datasets/acme/props/resolve/{REV}/"
        assert url.startswith(prefix), url
        got.append(url[len(prefix) :])
        return FILES[url[len(prefix) :]]

    monkeypatch.setattr(central, "_get", get)
    return got


def test_a_ref_reads_its_own_form_the_index_s_and_a_page_and_names_its_package():
    page = f"https://huggingface.co/datasets/acme/props/blob/{REV}/case_a01/simready_usd/sm_case_a01.usda"
    index = f"hf://huggingface.co/datasets/acme/props/resolve/{REV}/case_a01/simready_usd/sm_case_a01.usda"
    assert central.Ref.parse(page) == central.Ref.parse(index) == central.Ref.parse(str(REF)) == REF
    assert str(REF) == f"hf://datasets/acme/props@{REV}/case_a01/simready_usd/sm_case_a01.usda"
    assert (REF.package, REF.inside, REF.pinned) == ("case_a01", "simready_usd/sm_case_a01.usda", True)
    assert not central.Ref("acme/props", "main", REF.path).pinned
    with pytest.raises(ValueError):
        central.Ref.parse("https://example.com/case.usd")


def test_a_package_is_kept_whole_each_file_once_by_hash_read_only_with_its_provenance(tmp_path, hub):
    asset = central.fetch(REF, root=tmp_path)
    folder = tmp_path / "acme/props/case_a01" / REV[:12]
    assert asset.folder == folder and asset.usd == folder / "simready_usd/sm_case_a01.usda"
    assert asset.usd.read_bytes() == USD
    assert (
        hub.count("case_a01/simready_usd/Textures/t_case_alb.png")
        + hub.count("case_a01/simready_usd/source_assets/t_case_alb.png")
        == 1
    )  # the same bytes downloaded once
    a, b = folder / "simready_usd/Textures/t_case_alb.png", folder / "simready_usd/source_assets/t_case_alb.png"
    assert a.stat().st_ino == b.stat().st_ino  # one copy on disk
    assert not a.stat().st_mode & 0o222 and not folder.stat().st_mode & 0o222  # read-only
    info = json.loads((folder / "asset.json").read_text())
    assert info["license"] == "CC-BY-4.0" and info["package_id"] == "simready.hf.acme.props.case_a01"
    assert info["revision"] == REV and info["license_files"] == [".metadata/LICENSE.txt"]
    assert info["roots"]["simready_usd/sm_case_a01.usda"] == {"up": "Z", "metres_per_unit": 1.0, "size": [0.5] * 3}
    assert {f["path"]: f["sha256"] for f in info["files"]}["simready_usd/sm_case_a01.usda"] == hashlib.sha256(
        USD
    ).hexdigest()
    (row,) = json.loads((tmp_path / "catalog.json").read_text())
    assert row["folder"] == f"acme/props/case_a01/{REV[:12]}" and "files" not in row
    assert central.verify(tmp_path) == []


def test_fetching_again_downloads_nothing_and_a_second_package_reuses_the_store(tmp_path, hub, monkeypatch):
    central.fetch(REF, root=tmp_path)
    hub.clear()
    assert central.get(REF, root=tmp_path).usd.exists() and hub == []
    with pytest.raises(FileNotFoundError):
        central.get(central.Ref("acme/props", "f" * 40, REF.path), root=tmp_path, download=False)


def test_a_download_that_is_not_the_listed_bytes_is_refused_and_leaves_nothing(tmp_path, hub, monkeypatch):
    FILES_ = dict(FILES)
    real = central._get

    def corrupt(url, data=None, timeout=120):
        body = real(url, data, timeout)
        return b"tampered" if url.endswith("t_case_alb.png") else body

    monkeypatch.setattr(central, "_get", corrupt)
    with pytest.raises(OSError, match="sha256"):
        central.fetch(REF, root=tmp_path)
    assert not (tmp_path / "acme/props/case_a01").exists() or not any((tmp_path / "acme/props/case_a01").iterdir())
    assert FILES == FILES_


def test_verify_finds_a_file_changed_in_place(tmp_path, hub):
    asset = central.fetch(REF, root=tmp_path)
    licence = asset.folder / ".metadata/LICENSE.txt"
    licence.parent.chmod(0o755)
    licence.unlink()  # replaced by a different file, not edited through the link
    licence.write_bytes(b"something else!!!!!!!!!!!!!!!!")
    assert central.verify(tmp_path) == [f"{asset.folder.relative_to(tmp_path)}/.metadata/LICENSE.txt: changed"]


def test_a_smaller_texture_version_is_kept_beside_the_original_and_says_what_it_came_from(tmp_path, hub, monkeypatch):
    import io

    from PIL import Image

    big = io.BytesIO()
    Image.new("RGB", (64, 32), (200, 10, 10)).save(big, format="PNG")
    monkeypatch.setitem(FILES, "case_a01/simready_usd/Textures/t_case_alb.png", big.getvalue())
    monkeypatch.setitem(FILES, "case_a01/simready_usd/source_assets/t_case_alb.png", big.getvalue())
    asset = central.fetch(REF, root=tmp_path)
    small = central.get(REF, root=tmp_path, textures=16)
    assert small.folder == asset.folder.with_name(f"{REV[:12]}.tex16") and small.version == f"{REV[:12]}.tex16"
    assert Image.open(small.folder / "simready_usd/Textures/t_case_alb.png").size == (16, 8)
    assert Image.open(asset.folder / "simready_usd/Textures/t_case_alb.png").size == (64, 32)  # as published
    assert small.usd.read_bytes() == USD and small.usd.stat().st_ino == asset.usd.stat().st_ino
    assert small.info["derived"]["from"] == REV[:12] and small.info["derived"]["textures"] == 16
    assert central.reduce(small, 16) is small and central.verify(tmp_path) == []


def test_a_scene_s_picks_are_roles_in_a_toml_file(tmp_path):
    f = tmp_path / "picks.toml"
    f.write_text(f'[case]\nasset = "{REF}"\nnote = "the yellow ones at the back"\n')
    assert central.picks(f) == {"case": REF}


def test_a_referenced_asset_says_what_it_is_and_used_finds_it(tmp_path, hub):
    asset = central.fetch(REF, root=tmp_path)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    prim = central.reference(stage, "/World/Cases/Case1", asset, xyz=(1.0, 2.0, 0.0))
    assert prim.IsInstanceable() and prim.GetReferences()
    model = Usd.ModelAPI(prim)
    assert (model.GetAssetName(), model.GetAssetVersion()) == ("case_a01", REV[:12])
    assert model.GetAssetIdentifier().path == str(asset.usd)
    assert central.used(stage) == [
        {"prim": "/World/Cases/Case1", "ref": str(REF), "license": "CC-BY-4.0", "source": REF.page}
    ]
