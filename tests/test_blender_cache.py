"""BlenderJob's cache (run(cache=True)): the same job finds what Blender wrote for it, a changed one
does not, and only the latest few results are kept. No Blender needed."""

import os
import time

import numpy as np

from envirogen.tools import blender
from envirogen.tools.blender import BlenderJob


def _job(z: float) -> BlenderJob:
    job = BlenderJob()
    job.meta["season"] = "summer"
    job.arrays["ground_z"] = np.full((4, 4), z, np.float32)
    return job


def test_key_is_the_job(tmp_path):
    script, extra = tmp_path / "make.py", tmp_path / "chapel.py"
    script.write_text("print('hello')")
    extra.write_text("walls = 20")
    exe = tmp_path / "blender"
    key = _job(1.0)._key(script, exe, (extra,))
    assert _job(1.0)._key(script, exe, (extra,)) == key  # the same job, the same key
    assert _job(1.5)._key(script, exe, (extra,)) != key  # an array changed
    other = _job(1.0)
    other.meta["season"] = "winter"
    assert other._key(script, exe, (extra,)) != key  # its meta
    extra.write_text("walls = 21")
    assert _job(1.0)._key(script, exe, (extra,)) != key  # a file the script reads


def test_keeps_only_the_latest(tmp_path):
    out = tmp_path / "features.usdc"
    out.write_text("usd")
    for k in range(blender.KEEP + 2):
        d = tmp_path / "cache" / f"job{k}"
        blender._keep(d, [out, tmp_path / "missing.json"])  # a file the script did not write is skipped
        os.utime(d, (time.time() - 100 + k, time.time() - 100 + k))  # each later than the last
    kept = sorted(p.name for p in (tmp_path / "cache").iterdir())
    assert len(kept) == blender.KEEP and "job0" not in kept
    assert (tmp_path / "cache" / kept[-1] / "features.usdc").read_text() == "usd"
