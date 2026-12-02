"""The fast paths make what the plain ones do: features worked on the part of the grid they touch
(`Site._local`) as on the whole grid, noise in pieces on threads, and on the GPU when there is one."""

from contextlib import contextmanager

import numpy as np
import pytest

from envirogen.field import noise
from envirogen.site import Site


def _scene(whole: bool) -> Site:
    if whole:
        original = Site._local

        @contextmanager
        def everywhere(self, lo, hi):
            yield lambda a: a

        Site._local = everywhere
    try:
        site = Site((40, 30), seed=3, cell=0.05)
        site.ground(cover="fill", relief=0.3, scale=20, roughness=0.05)
        site.history(passes=3.0, filled=4.0, scrapes=3.0, dumps=4.0, puddles=3.0)
        site.old_run([(-15, -8), (-5, -6), (4, -9)], vehicle="loader", weeks=3.0)
        pile = site.stockpile((8, 6), height=1.5, length=5, width=2, heading=0.4, ramps=20, surface="loose_fill")
        site.pushed_up(pile, pushes=6, reach=(3.0, 8.0))
        site.drive([(-12, 4), (-2, 5), (6, 3)], vehicle="dozer", level=0.5, groove_surface="dirt")
        site.drive([(-12, 5), (-3, 6), (5, 4)], vehicle="truck", surface="dirt")  # over the same lane: ruts
    finally:
        if whole:
            Site._local = original
    return site


def test_local_features_match_whole_grid():
    part, whole = _scene(False), _scene(True)
    # to a micrometre: a small part's noise is numpy's, the whole grid's may be the GPU's (float32 rounding)
    assert np.abs(part.hf.z - whole.hf.z).max() < 1e-6
    assert part.layers.keys() == whole.layers.keys()
    for name in whole.layers:
        assert np.abs(part.layers[name] - whole.layers[name]).max() < 1e-5, name
    assert part.truth["history"] == whole.truth["history"]
    assert [s["volume_m3"] for s in part.truth["stockpiles"]] == [s["volume_m3"] for s in whole.truth["stockpiles"]]


def test_local_puts_back_new_layers_and_leaves_the_rest():
    site = Site((40, 30), seed=1, cell=0.1)
    site.ground(cover="grass", relief=0.2)
    before = site.hf.z.copy()
    with site._local((0, 0), (3, 3)) as cut:
        assert site.hf.z.shape == cut(before).shape != before.shape
        site.hf.z = site.hf.z + 1.0
        site.paint("gravel", site.hf.like(1.0))
    changed = site.hf.z != before
    assert changed.any() and changed.sum() < 0.05 * changed.size
    assert site.layers["gravel"].shape == before.shape
    assert np.array_equal(site.layers["gravel"] > 0, changed)


Y, X = np.mgrid[-20:20:500j, -30:30:600j]


def test_noise_in_pieces_is_the_same():
    P = np.c_[X.ravel() / 3.0, Y.ravel() / 3.0, np.full(X.size, 0.37)]
    one = noise._fbm3(P, 3, 12.0, 2.03, 0.5, 7)
    assert np.array_equal(noise._split(lambda Q: noise._fbm3(Q, 3, 12.0, 2.03, 0.5, 7), P), one)
    assert np.array_equal(noise.perlin3(P), noise._perlin3(P, 7))
    flat = noise._cells2(X.ravel() / 0.3, Y.ravel() / 0.3, 5, 0.9)
    assert np.array_equal(
        noise._split(lambda a, b: noise._cells2(a, b, 5, 0.9), X.ravel() / 0.3, Y.ravel() / 0.3), flat
    )


@pytest.mark.skipif(noise._gpu() is None, reason="no Warp or no CUDA device")
def test_noise_on_gpu_matches_numpy():
    gpu = noise._gpu()
    P = np.c_[X.ravel() / 3.0, Y.ravel() / 3.0, np.full(X.size, 0.37)]
    a = noise._fbm3(P, 4, -7.5, 2.03, 0.5, 11)
    b = gpu.fbm3(P, 4, -7.5, 2.03, 0.5, 11, noise._tables(11))
    assert b.dtype == a.dtype and np.abs(a - b).max() < 1e-4
    x, y = X.ravel() / 0.22, Y.ravel() / 0.22
    assert np.abs(gpu.cells2(x, y, 5, 0.9) - noise._cells2(x, y, 5, 0.9)).max() < 1e-9
