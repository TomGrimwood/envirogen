import json

import numpy as np
import pytest

from envirogen import usd
from envirogen.assets import Parts, grass, stones
from envirogen.field import Heightfield
from envirogen.looks import Looks
from envirogen.plan import PlanSheet
from envirogen.run import RunDir
from envirogen.tools.summary import diff, problems, summarise


def test_parts_groups_and_uvs():
    p = Parts(texel=0.5)
    p.box((0, 0, 0.5), (1, 1, 1), group="Wood")
    p.cylinder((2, 0, 0), (2, 0, 1), 0.05, group="Steel", sides=8)
    p.tube(np.array([[0, 0, 0], [1, 0, 0], [2, 1, 0]]), 0.1, group="Pipe")
    p.sweep(np.array([[0, 0, 0], [5, 0, 0]]), [(-0.1, 0), (-0.1, 0.15), (0.1, 0.15), (0.1, 0)], group="Kerb")
    p.ribbon(np.array([[0, 0, 1], [3, 0, 1]]), 0.075, group="Tape")
    m = p.mesh()
    assert m.group_names == ["Wood", "Steel", "Pipe", "Kerb", "Tape"]
    assert m.indices.max() < m.n_points and len(m.st) == m.n_points
    assert set(m.subsets()) == set(m.group_names)
    box = m.points[m.indices[: m.counts[:6].sum()]]
    assert np.allclose(box.min(0), [-0.5, -0.5, 0]) and np.allclose(box.max(0), [0.5, 0.5, 1])


def test_stones():
    rng = np.random.default_rng(0)
    s = stones.crushed_stone(rng, 0.02)
    assert s.n_points == 12 and s.points[:, 2].min() > -0.02
    b = stones.rounded_stone(rng, 0.3)
    assert b.n_faces == 320 and np.ptp(b.points[:, 0]) < 1.0


def test_grass_and_gravel_write(tmp_path):
    st, _ = usd.new_stage(tmp_path / "g.usda", "/World")
    looks = Looks(st)
    n = 20
    rng = np.random.default_rng(0)
    pos = np.c_[rng.uniform(0, 5, (n, 2)), np.zeros(n)]
    nrm = np.tile([0, 0, 1.0], (n, 1))
    inst = grass.write_grass(st, "/World/Grass/Tufts", looks, tmp_path, pos, nrm, rng.uniform(0, 6, n), np.ones(n),
                             rng.integers(0, len(grass.TUFTS), n))  # fmt: skip
    assert len(inst.GetPrototypesRel().GetTargets()) == len(grass.TUFTS)
    assert (tmp_path / "assets/grass_blades_summer.png").exists()
    stones.write_gravel(st, "/World/Gravel/Stones", looks, pos, nrm, np.zeros(n), np.ones(n), seed=1)
    st.Save()
    s = summarise(tmp_path / "g.usda")
    assert s["instances"] == 2 * n and not s["unbound_meshes"] and not s["untagged_materials"]
    assert not s["assets_missing"]


def test_rundir_and_plan(tmp_path):
    run = RunDir.new(tmp_path / "out", tag="t")
    with run.stage("a"):
        pass
    run.write_json("plan.json", {"x": np.arange(3), "p": tmp_path})
    rec = run.finish(seed=1)
    assert "a" in rec["stages_s"] and json.loads((run / "plan.json").read_text())["x"] == [0, 1, 2]
    (run.path / "x").write_text("")
    with pytest.raises(SystemExit):
        RunDir.new(tmp_path / "out", run.path.name)
    hf = Heightfield.from_function((0, 0), (30, 20), 0.5, lambda x, y: np.sin(x / 5))
    sheet = PlanSheet(hf, px_per_m=4)
    sheet.line(np.array([[0, 0], [30, 20]]))
    sheet.discs(np.array([[10, 10]]), 2.0)
    sheet.camera((5, 5, 2), (10, 10, 0), "cam")
    out = sheet.save(tmp_path / "plan.png", title="t", notes=["n"])
    assert out.exists()


def test_summary_problems_and_diff(tmp_path):
    st, root = usd.new_stage(tmp_path / "a.usda", "/World")
    from envirogen.meshdata import MeshData

    usd.write_mesh(st, "/World/M", MeshData([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [3], [0, 1, 2]))
    st.Save()
    a = summarise(tmp_path / "a.usda")
    assert any("no material" in p for p in problems(a)) and any("no cameras" in p for p in problems(a))
    usd.look_at(st, "/World/Cameras/c", (1, 1, 1), (0, 0, 0))
    st.Save()
    b = summarise(tmp_path / "a.usda")
    assert any("cameras new" in line for line in diff(a, b))


def test_rundir_replace_remakes_in_place_and_rolls_back(tmp_path):
    first = RunDir.replace(tmp_path, "scene", prefix="t")
    (first / "a.txt").write_text("one")
    first.finish()
    again = RunDir.replace(tmp_path, "scene", prefix="t")
    assert again.path == first.path and not (again / "a.txt").exists()  # remade empty, same folder
    (again / "a.txt").write_text("two")
    again.finish()
    assert (tmp_path / "scene/a.txt").read_text() == "two"
    assert not (tmp_path / ".scene.previous").exists()  # the old one gone once the new is done
    failed = RunDir.replace(tmp_path, "scene", prefix="t")
    (failed / "half.txt").write_text("partial")
    failed.abandon()
    assert (tmp_path / "scene/a.txt").read_text() == "two"  # the last good build put back
    assert not (tmp_path / "scene/half.txt").exists()
