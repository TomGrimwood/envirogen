"""Paintings for the chapel's walls, as textures.

    make("ecce_homo", file)   # your own picture of it if you have put one in `paintings/`, else one drawn here
    ecce_homo(file)           # an Ecce Homo after the famous over-eager restoration: crimson robe, long hair,
                              # a crown of thorns, and a face smudged into a hairy blur by a well-meant brush

A picture in `paintings/<name>.jpg` (or .png) at the repository's top, put there by you, is used instead of
the drawn one: cropped from its middle to the canvas's shape, at the canvas's size in pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

#: The canvas, in pixels: 0.8 x 1.05 m.
W, H = 640, 840
#: Pictures you supply, by name.
SUPPLIED = Path(__file__).resolve().parent.parent / "paintings"


def make(name: str, file: Path) -> str:
    """The texture of painting `name` at `file`; says which it is: "supplied" or "drawn"."""
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        src = SUPPLIED / f"{name}{ext}"
        if src.is_file():
            im = Image.open(src).convert("RGB")
            scale = max(W / im.width, H / im.height)
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
            x0, y0 = (im.width - W) // 2, (im.height - H) // 2
            im.crop((x0, y0, x0 + W, y0 + H)).save(file)
            return "supplied"
    globals()[name](file)
    return "drawn"


def _strokes(img: Image.Image, mask: np.ndarray, colours, n: int, length, width, rng, angle=None) -> None:
    """Short brush strokes over `mask`, each a colour of `colours`, jittered: thick paint, laid by hand."""
    d = ImageDraw.Draw(img)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return
    for k in rng.integers(0, len(xs), n):
        x, y = float(xs[k]), float(ys[k])
        a = rng.uniform(0, np.pi) if angle is None else angle(x, y) + rng.normal(0, 0.25)
        ln = rng.uniform(*length)
        c = np.asarray(colours[rng.integers(len(colours))], float) * rng.uniform(0.9, 1.1)
        dx, dy = np.cos(a) * ln / 2, np.sin(a) * ln / 2
        d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=tuple(int(v) for v in np.clip(c, 0, 255)),
               width=int(rng.uniform(*width)))


def ecce_homo(file: Path, seed: int = 2012) -> None:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    # The ground: olive ochre, darker to the edges, inside a painted round-headed niche.
    r = np.hypot((xx - W / 2) / W, (yy - H * 0.42) / H)
    base = np.array([150, 132, 86]) * (1.05 - 0.9 * r[..., None] ** 1.6)
    base += rng.normal(0, 5, (H, W, 1))
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    m = 34
    spring = m + (W / 2 - m)
    for x in (m + 7, W - m - 7):
        d.line([(x, spring), (x, H - m)], fill=(70, 52, 30), width=14)
    d.line([(m, H - m - 7), (W - m, H - m - 7)], fill=(70, 52, 30), width=14)
    d.arc([m, m, W - m, m + 2 * (W / 2 - m)], 180, 360, fill=(70, 52, 30), width=14)
    # The robe: a crimson mantle over the shoulders, its folds darker, a pale tunic at the neck.
    robe = Image.new("L", (W, H))
    rd = ImageDraw.Draw(robe)
    rd.ellipse([40, 560, W - 40, 1250], fill=255)
    rd.polygon([(170, 640), (250, 545), (390, 545), (470, 640)], fill=255)
    robe_m = np.asarray(robe) > 0
    img.paste((150, 26, 30), mask=robe)
    _strokes(img, robe_m, [(170, 34, 36), (120, 18, 24), (185, 52, 44), (95, 12, 20)], 700, (30, 80), (8, 16), rng,
             angle=lambda x, y: np.arctan2(y - 560, x - W / 2))
    img = Image.composite(img.filter(ImageFilter.GaussianBlur(3)), img, robe)
    d = ImageDraw.Draw(img)
    for k in range(7):  # the folds, falling from the shoulders
        x0 = 120 + k * 65 + rng.normal(0, 10)
        d.line([(x0, 650 + abs(x0 - W / 2) * 0.15), (x0 + rng.normal(0, 25), H)], fill=(80, 10, 18), width=7)
    d.polygon([(268, 548), (372, 548), (348, 610), (292, 610)], fill=(205, 192, 160))
    # The hair, long to the shoulders, dark brown in strands.
    hair = Image.new("L", (W, H))
    ImageDraw.Draw(hair).ellipse([178, 150, 462, 640], fill=255)
    hair_m = np.asarray(hair) > 0
    img.paste((66, 44, 28), mask=hair)
    _strokes(img, hair_m, [(84, 58, 36), (52, 34, 22), (102, 72, 44)], 1400, (20, 55), (2, 5), rng,
             angle=lambda x, y: np.pi / 2 + (x - W / 2) * 0.004)
    # The face: once a fine one; now a soft round blur of pinkish brown, the beard melting into it.
    face = Image.new("L", (W, H))
    ImageDraw.Draw(face).ellipse([222, 215, 418, 505], fill=255)
    face_m = np.asarray(face) > 0
    img.paste((178, 128, 96), mask=face)
    _strokes(img, face_m, [(196, 146, 112), (160, 108, 80), (206, 160, 126), (140, 96, 70)], 1500, (6, 22), (4, 11),
             rng)
    beard = Image.new("L", (W, H))
    ImageDraw.Draw(beard).ellipse([240, 395, 400, 585], fill=255)
    _strokes(img, np.asarray(beard) > 0, [(96, 66, 42), (120, 84, 54), (80, 54, 34)], 700, (8, 26), (4, 10), rng,
             angle=lambda x, y: np.pi / 2)
    # The famous smudge: the whole head gone soft, dabbed over again in a hurry.
    head = Image.new("L", (W, H))
    ImageDraw.Draw(head).ellipse([190, 175, 450, 600], fill=255)
    head = head.filter(ImageFilter.GaussianBlur(28))
    img = Image.composite(img.filter(ImageFilter.GaussianBlur(7)), img, head)
    d = ImageDraw.Draw(img)
    for _ in range(90):  # dabs of beige and brown, round and heavy
        x, y = rng.normal(320, 48), rng.normal(370, 70)
        rr = rng.uniform(5, 15)
        c = [(190, 150, 118), (150, 104, 76), (110, 76, 50), (205, 168, 136)][rng.integers(4)]
        d.ellipse([x - rr, y - rr * 0.8, x + rr, y + rr * 0.8], fill=c)
    img = Image.composite(img.filter(ImageFilter.GaussianBlur(5)), img, head)
    d = ImageDraw.Draw(img)
    # Eyes, small and not quite level, under brows that wander; a nose and a dark little mouth.
    for (ex, ey, er) in ((288, 322, 9), (352, 328, 7.5)):
        d.ellipse([ex - er * 1.4, ey - er, ex + er * 1.4, ey + er], fill=(214, 196, 168))
        d.ellipse([ex - er * 0.6, ey - er * 0.7, ex + er * 0.6, ey + er * 0.7], fill=(30, 20, 14))
        d.line([(ex - 20, ey - 20 + rng.normal(0, 3)), (ex + 18, ey - 24 + rng.normal(0, 3))], fill=(70, 46, 30), width=6)
    d.line([(322, 335), (318, 392)], fill=(205, 160, 125), width=10)
    d.ellipse([304, 392, 338, 408], fill=(150, 100, 76))
    d.ellipse([306, 428, 334, 444], fill=(62, 26, 22))
    # The crown of thorns, a dark woven band across the brow, its thorns sticking out.
    for k in range(3):
        d.arc([196, 196 + k * 6, 444, 300 + k * 6], 195, 345, fill=(58, 46, 26), width=6)
    for a in np.linspace(np.radians(198), np.radians(342), 18):
        x, y = 320 + 124 * np.cos(a), 250 + 54 * np.sin(a)
        d.line([(x, y), (x + 16 * np.cos(a + rng.normal(0, 0.5)), y + 16 * np.sin(a + rng.normal(0, 0.5)))],
               fill=(46, 36, 20), width=3)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    a = np.asarray(img, float)
    # Canvas weave, cracks in old paint, and the varnish yellowed with candle smoke.
    weave = 1 + 0.05 * np.sin(xx * 1.9) * np.sin(yy * 1.9)
    cracks = np.ones((H, W))
    cimg = Image.new("L", (W, H), 255)
    cd = ImageDraw.Draw(cimg)
    for _ in range(260):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        pts = [(x, y)]
        for _ in range(rng.integers(3, 9)):
            x, y = x + rng.normal(0, 14), y + rng.normal(0, 14)
            pts.append((x, y))
        cd.line(pts, fill=150, width=1)
    cracks = np.asarray(cimg, float) / 255
    a = a * weave[..., None] * (0.75 + 0.25 * cracks[..., None]) * np.array([1.0, 0.94, 0.78])
    a *= 1 - 0.35 * r[..., None] ** 2
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(file)
