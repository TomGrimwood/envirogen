"""envirogen.tools.look's sheets and comparisons (the Blender render itself is not run here)."""

import numpy as np
from PIL import Image

from envirogen.tools import look


def test_a_comparison_puts_the_photo_and_render_side_by_side_and_a_cell_is_the_same_part_of_each(tmp_path):
    photo, render = tmp_path / "photo.jpg", tmp_path / "Photo.png"
    a = Image.new("RGB", (400, 300), (0, 0, 0))
    a.paste((255, 0, 0), (0, 0, 80, 60))  # its top left cell (A1 of 5x5) red
    a.save(photo)
    b = Image.new("RGB", (800, 600), (0, 0, 0))
    b.paste((0, 0, 255), (0, 0, 160, 120))  # the render twice the size, its A1 blue
    b.save(render)
    whole = Image.open(look.compare(render, photo, tmp_path / "grid.jpg", width=400))
    assert whole.size == (810, 300)
    one = Image.open(look.cell(render, photo, tmp_path / "a1.jpg", "A1", width=400, margin=0.0))
    assert one.size == (170, 60)
    r, g, bl = one.getpixel((40, 30))
    assert r > 200 and bl < 60
    r, g, bl = one.getpixel((80 + 10 + 40, 30))
    assert bl > 200 and r < 60
    assert look.sheet(tmp_path).name == "sheet.jpg"


def test_solving_for_lights_finds_how_bright_each_was_and_their_tint():
    from envirogen.tools.look import solve_lights

    rng = np.random.default_rng(3)
    parts = {n: rng.random((30, 40, 3)) * 0.2 for n in ("A", "B", "C")}
    tint = np.array([1.1, 1.0, 0.8])
    target = (2.0 * parts["A"] + 0.5 * parts["B"]) * tint  # C off
    weights, found = solve_lights(parts, target)
    assert np.isclose(weights["C"], 0.0, atol=0.02)
    assert np.isclose(weights["A"] / weights["B"], 4.0, rtol=0.05)
    assert np.allclose(found, tint, rtol=0.05)


def test_a_lit_sign_glows_most_in_its_middle():
    from envirogen.looks.procedural import centre_glow

    glow = centre_glow(np.full((30, 80, 3), 255, np.uint8), edge=0.1)
    assert glow[15, 40].mean() > 0.9 and glow[0, 0].mean() < 0.15
    assert glow[15, 40, 0] > glow[15, 60, 0] > glow[15, 79, 0]
