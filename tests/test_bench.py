"""bench/bench.py's comparison: the same state passes, a moved height or a lost layer does not."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("bench", Path(__file__).parent.parent / "bench" / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def _state():
    rng = np.random.default_rng(0)
    return {"z": rng.normal(size=(40, 30)).astype(np.float32),
            "L_fill": rng.random((40, 30)).astype(np.float16)}  # fmt: skip


def test_same_state_is_same():
    a = _state()
    same, lines = bench.compare_states(a, {k: v.copy() for k, v in a.items()})
    assert same, lines


def test_height_change_over_tolerance_is_different():
    a, b = _state(), _state()
    b["z"][5, 5] += 0.002
    assert not bench.compare_states(a, b)[0]
    b = _state()
    b["z"][5, 5] += 0.0005  # under 1 mm
    assert bench.compare_states(a, b)[0]


def test_lost_layer_and_grid_change_are_different():
    a, b = _state(), _state()
    del b["L_fill"]
    assert not bench.compare_states(a, b)[0]
    assert not bench.compare_states(a, {"z": np.zeros((20, 15), np.float32)})[0]


def test_truth_diff():
    assert bench.compare_truth({"a": [1.0, 2.0]}, {"a": [1.0, 2.0005]}) == []
    assert bench.compare_truth({"a": [1.0, 2.0]}, {"a": [1.0, 2.5]})


def test_timer_counts_outer_calls_once():
    t = bench.Timer()

    def f(n):
        return n if n == 0 else timed(n - 1)

    timed = t.wrap(f, "f")
    timed(3)
    assert t.calls["f"] == 4 and t.total["f"] > 0
