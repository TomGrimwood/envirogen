"""The optics lab's charts, drawn: a colour checker, AprilTag and ChArUco boards (OpenCV's
own dictionaries), QR codes (segno), a resolution chart, survey targets and the floor."""

from __future__ import annotations

import itertools
import math

import cv2
import numpy as np
import segno
from PIL import Image, ImageDraw, ImageFont

from .posters import BLACK, WHITE

#: The 24 patches of a colour checker (X-Rite's ColorChecker Classic, sRGB), row by row.
PATCHES = (
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
    (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
    (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
)  # fmt: skip


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


#: An X-Rite ColorChecker Classic's card (metres, across and up, landscape), and its patches'
#: side and the gaps between them.
COLOUR_CHECKER, PATCH, PATCH_GAP = (0.2794, 0.2159), 0.040, 0.0055


def colour_checker(per_metre: int = 4000) -> Image.Image:
    """A ColorChecker Classic, its real card's shape: six by four colour patches (its colours,
    `PATCHES`) on a black card, `per_metre` pixels a metre."""
    w, h = (round(v * per_metre) for v in COLOUR_CHECKER)
    patch, gap = PATCH * per_metre, PATCH_GAP * per_metre
    picture = Image.new("RGB", (w, h), (20, 20, 20))
    pen = ImageDraw.Draw(picture)
    x0, y0 = (w - (6 * patch + 5 * gap)) / 2, (h - (4 * patch + 3 * gap)) / 2
    for k, colour in enumerate(PATCHES):
        x, y = x0 + (k % 6) * (patch + gap), y0 + (k // 6) * (patch + gap)
        pen.rounded_rectangle((x, y, x + patch, y + patch), radius=patch / 12, fill=colour)
    return picture


#: OpenCV's tag36h11 AprilTags.
TAGS = cv2.aruco.DICT_APRILTAG_36h11

#: Where tags are on a picture: (id, left, top, size) in pixels.
Placed = list[tuple[int, int, int, int]]


def apriltags(columns: int = 4, rows: int = 3, tag: int = 200, first: int = 0) -> tuple[Image.Image, Placed]:
    """AprilTags of the tag36h11 family (OpenCV's dictionary), ids from `first`, each with its
    id beneath, on white; and where each is (its black square)."""
    family = cv2.aruco.getPredefinedDictionary(TAGS)
    gap = tag // 3
    picture = Image.new("RGB", (columns * (tag + gap) + gap, rows * (tag + gap) + gap), WHITE)
    pen = ImageDraw.Draw(picture)
    placed = []
    for k in range(columns * rows):
        x, y = gap + (k % columns) * (tag + gap), gap + (k // columns) * (tag + gap)
        marker = cv2.aruco.generateImageMarker(family, first + k, tag, borderBits=1)
        picture.paste(Image.fromarray(marker).convert("RGB"), (x, y))
        pen.text((x, y + tag + 4), f"36h11 #{first + k}", fill=BLACK, font=_font(tag // 10))
        placed.append((first + k, x, y, tag))
    return picture, placed


def apriltag(number: int, tag: int = 400) -> tuple[Image.Image, Placed]:
    """One tag36h11 AprilTag, a white margin round it and its id beneath."""
    return apriltags(1, 1, tag, number)


def charuco(columns: int = 9, rows: int = 6, square: int = 120) -> Image.Image:
    """A ChArUco board (OpenCV's: chessboard squares with ArUco 5x5 markers in the white ones)."""
    board = cv2.aruco.CharucoBoard(
        (columns, rows), 1.0, 0.75, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    )
    margin = square // 2
    pixels = board.generateImage(
        (columns * square + 2 * margin, rows * square + 2 * margin), marginSize=margin
    )
    return Image.fromarray(pixels).convert("RGB")


def qr_codes(
    texts: tuple[str, ...] = ("strider lab A", "strider lab B", "strider lab C", "strider lab D"),
) -> Image.Image:
    """QR codes of `texts`, two across, each with its text beneath."""
    codes = [segno.make(t, error="m") for t in texts]
    scale = 12
    size = max(c.symbol_size(scale=scale)[0] for c in codes)
    gap = size // 6
    picture = Image.new("RGB", (2 * size + 3 * gap, ((len(codes) + 1) // 2) * (size + 2 * gap) + gap), WHITE)
    pen = ImageDraw.Draw(picture)
    for k, (code, text) in enumerate(zip(codes, texts, strict=True)):
        matrix = np.array([list(row) for row in code.matrix_iter(scale=scale, border=2)], bool)
        image = Image.fromarray(np.where(matrix, 15, 245).astype(np.uint8)).convert("RGB")
        x, y = gap + (k % 2) * (size + gap), gap + (k // 2) * (size + 2 * gap)
        picture.paste(image, (x, y))
        pen.text((x + scale * 2, y + image.height), text, fill=BLACK, font=_font(size // 14))
    return picture


def resolution(width: int = 1600, height: int = 900) -> Image.Image:
    """A resolution chart in the manner of ISO 12233: wedges of lines closing in, numbered by
    line pairs, across and up the middle; bar groups at six spacings; slanted squares in its
    corners for edges; a frame."""
    big = 2  # drawn twice as big, then shrunk: its finest lines stay even
    w, h = width * big, height * big
    picture = Image.new("RGB", (w, h), WHITE)
    pen = ImageDraw.Draw(picture)
    pen.rectangle((20 * big, 20 * big, w - 20 * big, h - 20 * big), outline=BLACK, width=6 * big)
    small = _font(14 * big)
    # A wedge across: five lines from wide apart (left) to close (right).
    for row, (y0, y1) in enumerate(((0.12, 0.22), (0.78, 0.88))):
        top, bottom = h * y0, h * y1
        for i in range(5):
            start = top + (bottom - top) * i / 4
            end = top + (bottom - top) * (0.4 + 0.2 * i / 4)
            pen.line(((w * 0.18, start), (w * 0.82, end)), fill=BLACK, width=3 * big)
        for k, x in enumerate(np.linspace(0.2, 0.8, 7)):
            pen.text((w * x, bottom + 6 * big), str(200 + 150 * k), fill=BLACK, font=small)
    # A wedge upright, the same.
    for x0, x1 in ((0.05, 0.11), (0.89, 0.95)):
        left, right = w * x0, w * x1
        for i in range(5):
            start = left + (right - left) * i / 4
            end = left + (right - left) * (0.4 + 0.2 * i / 4)
            pen.line(((start, h * 0.25), (end, h * 0.75)), fill=BLACK, width=3 * big)
    # Bar groups: three bars at six spacings, across and upright.
    for k, spacing in enumerate((24, 18, 13, 9, 6, 4)):
        s = spacing * big
        x, y = w * (0.22 + 0.1 * k), h * 0.32
        for b in range(3):
            pen.rectangle((x + 2 * b * s, y, x + 2 * b * s + s - 1, y + 10 * s), fill=BLACK)
            pen.rectangle((x, y + 14 * s + 2 * b * s, x + 10 * s, y + 14 * s + 2 * b * s + s - 1), fill=BLACK)
    # Slanted squares in the corners: edges 5° off the pixel grid.
    for cx, cy in ((0.1, 0.12), (0.9, 0.12), (0.1, 0.88), (0.9, 0.88)):
        half, a = h * 0.06, math.radians(5)
        corners = [
            (w * cx + x * math.cos(a) - y * math.sin(a), h * cy + x * math.sin(a) + y * math.cos(a))
            for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))
        ]
        pen.polygon(corners, fill=BLACK)
    pen.text((w * 0.4, h * 0.94), "resolution  line pairs a picture height", fill=BLACK, font=small)
    return picture.resize((width, height), Image.Resampling.LANCZOS)


def survey_target(number: int, size: int = 600) -> Image.Image:
    """A scanner's checkered target: a square in four quadrants, black and white across, a fine
    cross through its middle, its number beneath (as survey and mobile-mapping crews pin up)."""
    picture = Image.new("RGB", (size, int(size * 1.3)), WHITE)
    pen = ImageDraw.Draw(picture)
    m, c = size * 0.1, size / 2
    pen.rectangle((m, m, c, c), fill=BLACK)
    pen.rectangle((c, c, size - m, size - m), fill=BLACK)
    pen.rectangle((m, m, size - m, size - m), outline=BLACK, width=size // 100)
    pen.line((c, m, c, size - m), fill=(128, 128, 128), width=1)
    pen.line((m, c, size - m, c), fill=(128, 128, 128), width=1)
    text = f"T{number:02d}"
    font = _font(size // 6, bold=True)
    box = pen.textbbox((0, 0), text, font=font)
    pen.text(((size - box[2]) / 2, size * 1.02), text, fill=BLACK, font=font)
    return picture


def floor(left: float, right: float, behind: float, ahead: float, per_metre: int = 160) -> Image.Image:
    """The lab's floor from above, ahead (+Y) up the picture, the sensor's foot at (0, 0): grey,
    a taped ring round the foot every metre (its distance by it, ahead), a heavier one every 5,
    and a taped ray out from the foot every 15 degrees all round, its angle by it 3.5 m out
    (L left, R right of ahead). Tape 5 cm wide (10 cm every 5 m), drawn twice as big and shrunk
    so its edges stay smooth."""
    big = 2 * per_metre
    w, h = int((right - left) * big), int((ahead - behind) * big)
    picture = Image.new("RGB", (w, h), (150, 151, 150))
    pen = ImageDraw.Draw(picture)
    fx, fy = -left * big, ahead * big  # the foot, in pixels
    tape, ray = (226, 226, 220), (205, 206, 200)
    font, small = _font(int(big * 0.3), bold=True), _font(int(big * 0.22), bold=True)
    for metres in range(1, int(max(-left, right, -behind, ahead) * 1.5)):
        r = metres * big
        thick = round(big * (0.1 if metres % 5 == 0 else 0.05))
        pen.ellipse((fx - r, fy - r, fx + r, fy + r), outline=tape, width=thick)
        pen.text((fx + 0.12 * big, fy - r + 0.08 * big), f"{metres}", fill=tape, font=font)
    far = 2 * max(w, h)
    for degrees in range(-165, 181, 15):
        a = math.radians(degrees)
        d = (-math.sin(a), -math.cos(a))  # left of ahead, in the picture
        thick = round(big * (0.08 if degrees == 0 else 0.04))
        pen.line((fx, fy, fx + d[0] * far, fy + d[1] * far), fill=tape if degrees == 0 else ray, width=thick)
        if degrees:
            said = "180" if degrees == 180 else f"{abs(degrees)}{'L' if degrees > 0 else 'R'}"
            x, y = fx + d[0] * 3.5 * big, fy + d[1] * 3.5 * big
            box = pen.textbbox((0, 0), said, font=small)
            pen.text((x - box[2] / 2 + 0.2 * big, y - box[3] / 2), said, fill=ray, font=small)
    return picture.resize((w // 2, h // 2), Image.Resampling.LANCZOS)


def degree_band(
    start: tuple[float, float], end: tuple[float, float], tall: float = 0.14, per_metre: int = 400
) -> Image.Image:
    """A strip along a wall from `start` to `end` (x, y from the sensor, metres), `tall` high,
    ticked by the angle each point of it is from ahead as the sensor sees it: a short tick
    every degree, a longer every 5, the longest every 15 with its angle (L left, R right)."""
    length = math.dist(start, end)
    w, h = int(length * per_metre), int(tall * per_metre)
    picture = Image.new("RGB", (w, h), (240, 240, 236))
    pen = ImageDraw.Draw(picture)
    u = (np.arange(w) + 0.5) / w
    xs, ys = start[0] + (end[0] - start[0]) * u, start[1] + (end[1] - start[1]) * u
    angle = np.degrees(np.arctan2(-xs, ys))  # left of ahead
    font = _font(int(h * 0.42), bold=True)
    pen.rectangle((0, 0, w - 1, 2), fill=BLACK)
    for k in range(w - 1):
        if abs(angle[k + 1] - angle[k]) > 180:  # straight behind: from 180 to -180
            continue
        for degrees in range(
            math.ceil(min(angle[k], angle[k + 1])), math.floor(max(angle[k], angle[k + 1])) + 1
        ):
            if not (min(angle[k], angle[k + 1]) <= degrees < max(angle[k], angle[k + 1])):
                continue
            long = 0.42 if degrees % 15 == 0 else 0.3 if degrees % 5 == 0 else 0.15
            pen.line(
                (k, 0, k, h * long),
                fill=BLACK,
                width=3 if degrees % 5 == 0 else 1,
            )
            if degrees % 15 == 0:
                said = (
                    "0"
                    if not degrees
                    else "180"
                    if abs(degrees) == 180
                    else f"{abs(degrees)}{'L' if degrees > 0 else 'R'}"
                )
                box = pen.textbbox((0, 0), said, font=font)
                pen.text((k - box[2] / 2, h * 0.42), said, fill=BLACK, font=font)
    return picture


#: Dry-wipe markers' inks (linear-ish sRGB 0..1).
MARKERS = {
    "black": (0.10, 0.11, 0.13),
    "blue": (0.08, 0.22, 0.62),
    "red": (0.72, 0.10, 0.12),
    "green": (0.07, 0.42, 0.22),
}


#: How dried out each marker is (0 fresh, 1 all but dead).
DRY = {"black": 0.75, "blue": 0.45, "red": 0.35, "green": 0.55}


class Board:
    """A whiteboard written on in marker, drawn twice as big (`SCALE`) and shrunk at the end:
    strokes laid as ink the way trenchgen sprays paint (coverage from the stroke's distance,
    uneven, pooled at its edges and ends, a little see-through), in a hand that wobbles."""

    SCALE = 2

    def __init__(self, width: int, height: int, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.w, self.h = width * self.SCALE, height * self.SCALE
        self.rgb = np.full((self.h, self.w, 3), 0.965)
        from HersheyFonts import HersheyFonts

        self.fonts = {}
        for name in ("futural", "scripts"):
            font = HersheyFonts()
            font.load_default_font(name)
            font.normalize_rendering(100)
            self.fonts[name] = font

    def ink(self, paths: list[np.ndarray], colour: str, nib: float, alpha: float = 0.85) -> None:
        """Polylines `paths` (pixels at the board's size) laid in `colour` by a chisel-nibbed
        whiteboard marker `nib` pixels across, drying out (`DRY`): its felt's fibres each drag
        a line of their own, some all but dry, so a stroke is streaked along its length, and
        its ink thins the further a stroke runs; wide one way, narrow across, darker where
        the nib stopped."""
        s = self.SCALE
        dry = DRY[colour]
        held = math.radians(self.rng.uniform(35, 55))  # the angle the nib is held at
        axis = np.array([math.cos(held), math.sin(held)])
        fibres = 9
        cover = np.zeros((self.h, self.w), np.float32)
        for path in paths:
            p = np.asarray(path, float) * s
            run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            fade = np.clip(np.exp(-run / (self.rng.uniform(900, 2600) * s * (1.2 - dry))), 0.45, 1)
            wet = np.clip(self.rng.normal(1 - 0.55 * dry, 0.25 + 0.2 * dry, fibres), 0.05, 1)
            for k, t in enumerate(np.linspace(-0.5, 0.5, fibres)):
                strand = p + axis * t * nib * s
                width = max(1, round(nib * s / fibres * 1.9))
                for a, b, f in zip(strand[:-1], strand[1:], fade[1:], strict=True):
                    ink = float(wet[k] * f * self.rng.uniform(0.85, 1.0))
                    cv2.line(cover, tuple(np.int32(a)), tuple(np.int32(b)), ink, width, cv2.LINE_AA)
            for end in (p[0], p[-1]):  # the nib rests a moment where a stroke starts and stops
                cv2.circle(
                    cover, tuple(np.int32(end)), int(nib * s * 0.35), float(1 - 0.4 * dry), -1, cv2.LINE_AA
                )
        grain = cv2.GaussianBlur(self.rng.random((self.h, self.w)).astype(np.float32), (0, 0), 0.7 * s)
        a = np.clip(cover * (0.85 + 0.3 * (grain - 0.5)), 0, 1) * alpha
        self.rgb = self.rgb * (1 - a[..., None]) + np.array(MARKERS[colour]) * a[..., None]

    def hand(self, points: np.ndarray, wobble: float = 1.0) -> np.ndarray:
        """`points` as a hand draws them: subdivided, with a slow drift and a little tremor."""
        pts = np.asarray(points, float)
        fine = np.concatenate(
            [
                np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 6)), endpoint=False)
                for a, b in itertools.pairwise(pts)
            ]
            + [pts[-1:]]
        )
        drift = np.cumsum(self.rng.normal(0, 0.35 * wobble, fine.shape), axis=0)
        drift -= np.linspace(0, 1, len(fine))[:, None] * drift[-1]  # it still ends where it meant to
        return fine + drift + self.rng.normal(0, 0.25 * wobble, fine.shape)

    def line(self, points, colour: str, nib: float = 7.0, wobble: float = 1.0) -> None:
        self.ink([self.hand(np.array(points, float), wobble)], colour, nib)

    def write(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        colour: str,
        font: str = "futural",
        nib: float = 9.0,
        slant: float = 0.0,
    ) -> None:
        """`text` written from (x, y) (its baseline's start), letters `size` pixels tall, each a
        little off in size and place as by hand; `slant` degrees, the line rising."""
        f = self.fonts[font]
        strokes: list[list[tuple[float, float]]] = []
        for a, b in f.lines_for_text(text):
            if strokes and np.allclose(strokes[-1][-1], a):
                strokes[-1].append(b)
            else:
                strokes.append([a, b])
        k = size / 100
        rise = math.tan(math.radians(slant))
        paths = []
        for stroke in strokes:
            pts = np.array(stroke, float) * k
            pts = pts[0] + (pts - pts[0]) * (1 + self.rng.normal(0, 0.03))  # each a little off in size
            pts[:, 1] = -pts[:, 1]  # Hershey's y is up
            pts += (x, y)
            pts[:, 1] -= (pts[:, 0] - x) * rise
            paths.append(self.hand(pts, 0.5))
        self.ink(paths, colour, nib)

    def ghosts(self, count: int) -> None:
        """What was written before and wiped: faint, smeared, and the eraser's swipes."""
        before = np.zeros((self.h, self.w))
        keep = self.rgb
        self.rgb = np.ones_like(keep)
        for _ in range(count):
            text = "".join(
                self.rng.choice(list("abcdefghk xyz=+-()/0123")) for _ in range(int(self.rng.integers(6, 16)))
            )
            self.write(
                text,
                self.rng.uniform(0, self.w / self.SCALE - 500),
                self.rng.uniform(80, self.h / self.SCALE),
                self.rng.uniform(40, 80),
                "black",
            )
        before = 1 - self.rgb.mean(axis=2)
        self.rgb = keep
        before = cv2.GaussianBlur(before, (0, 0), 5 * self.SCALE)
        swipe = np.zeros_like(before)
        for _ in range(count // 2):
            cx, cy = self.rng.uniform(0, self.w), self.rng.uniform(0, self.h)
            cv2.ellipse(
                swipe,
                (int(cx), int(cy)),
                (int(self.rng.uniform(150, 400) * self.SCALE), int(30 * self.SCALE)),
                self.rng.uniform(-20, 20),
                0,
                360,
                1.0,
                -1,
            )
        swipe = cv2.GaussianBlur(swipe, (0, 0), 25 * self.SCALE)
        grey = np.clip(0.12 * before + 0.025 * swipe, 0, 1)
        self.rgb = self.rgb * (1 - grey[..., None]) + 0.55 * grey[..., None]

    def picture(self) -> Image.Image:
        rgb = cv2.resize(self.rgb, (self.w // self.SCALE, self.h // self.SCALE), interpolation=cv2.INTER_AREA)
        return Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))


def whiteboard(width: int = 2400, height: int = 1200, seed: int = 3) -> Image.Image:
    """A whiteboard a sensor team has been using, at a pixel a millimetre: the pole sketched with
    its sensors' fields of view, sums, a graph of return against angle, a to-do list with ticks,
    and the ghosts of what was wiped off. Its sticky notes are paper of their own (`sticky_note`)."""
    b = Board(width, height, seed)
    b.ghosts(10)
    # The pole, its sensors, their fields of view.
    b.write("R12i pole", 90, 130, 95, "blue", "scripts", nib=11)
    b.line([(250, 1130), (253, 290)], "black", 14)
    b.line([(170, 1130), (340, 1127)], "black", 12)
    for y, colour, spread, label in (
        (330, "red", 0.62, "cam 68"),
        (540, "blue", 0.23, "Reaper 26"),
        (760, "green", 0.7, "ML-30s 73"),
    ):
        b.line([(262, y), (600, y - spread * 300)], colour, 10)
        b.line([(262, y), (600, y + spread * 300)], colour, 10)
        b.line([(600, y - spread * 300), (618, y), (600, y + spread * 300)], colour, 8, 1.6)
        b.write(label, 630, y + 20, 50, colour)
    b.line([(330, 1050), (330, 930), (316, 958)], "black", 8)
    b.line([(330, 1050), (470, 1050), (442, 1036)], "black", 8)
    b.write("z", 292, 945, 50, "black")
    b.write("y", 480, 1100, 50, "black")
    # Sums.
    b.write("u = fx X/Z + cx", 990, 170, 64, "black", slant=1.0)
    b.write("fov = 2 atan(w/2f)", 990, 290, 64, "black", slant=0.8)
    b.write("= 68.0 deg", 1090, 390, 58, "blue", slant=0.8)
    b.write("d = c dt / 2", 990, 520, 64, "black", slant=0.5)
    # A graph: return against angle of incidence, as cos.
    ox, oy = 1120, 1080
    b.line([(ox, oy - 360), (ox, oy), (ox + 520, oy)], "black", 9)
    angles = np.linspace(0, 85, 18)
    b.line([(ox + a * 5.8, oy - 330 * math.cos(math.radians(a))) for a in angles], "red", 10)
    for a in (25, 50, 75):
        x, y = ox + a * 5.8, oy - 330 * math.cos(math.radians(a))
        b.line([(x - 4, y), (x + 4, y + 1)], "red", 26)
    b.write("I", ox - 60, oy - 300, 70, "black", "scripts")
    b.write("angle", ox + 330, oy + 75, 56, "black")
    b.write("cos?", ox + 330, oy - 170, 66, "red", "scripts")
    # To do.
    b.write("TODO", 1880, 150, 90, "green", "scripts", nib=11)
    for k, (item, done) in enumerate(
        (("extrinsics", True), ("tags", True), ("shutter", False), ("retro", False), ("frosted?", False))
    ):
        y = 260 + 140 * k
        b.line([(1880, y), (1936, y + 3), (1934, y + 58), (1879, y + 56), (1880, y)], "black", 7, 0.6)
        if done:
            b.line([(1886, y + 28), (1910, y + 56), (1966, y - 18)], "green", 11)
        b.write(item, 1975, y + 54, 54, "black")
    return b.picture()


def sticky_note(
    lines: tuple[str, ...], colour: tuple[int, int, int], size: int = 300, seed: int = 0
) -> Image.Image:
    """A sticky note 76 mm square (`size` pixels), written on in pen: its face's picture."""
    note = Board(size, size, seed)
    note.rgb[:] = np.array(colour) / 255
    for k, line in enumerate(lines):
        note.write(
            line, size * 0.08, size * (0.36 + 0.32 * k), size * 0.17, "black", "scripts", nib=size * 0.012
        )
    return note.picture()


def dotted_ball(width: int = 2048, dots: int = 64, gap: float = 3.5, seed: int = 5) -> Image.Image:
    """Leica's vPole ball's skin, as a sphere's texture (longitude across, latitude up): white,
    `dots` round red dots of mixed sizes spread over it, none closer to another than `gap`
    degrees edge to edge (each placed only where it clears every dot before it)."""
    rng = np.random.default_rng(seed)
    height = width // 2
    centres: list[np.ndarray] = []
    sizes: list[float] = []
    for _ in range(20000):
        if len(centres) == dots:
            break
        c = rng.normal(size=3)
        c /= np.linalg.norm(c)
        r = float(rng.choice([5.0, 7.0, 9.0, 12.0], p=[0.25, 0.3, 0.3, 0.15]))
        apart = [
            math.degrees(math.acos(np.clip(c @ o, -1, 1))) - r - q
            for o, q in zip(centres, sizes, strict=True)
        ]
        if all(d >= gap for d in apart):
            centres.append(c)
            sizes.append(r)
    lon = (np.arange(width) + 0.5) / width * 2 * math.pi
    lat = math.pi / 2 - (np.arange(height) + 0.5) / height * math.pi
    lon, lat = np.meshgrid(lon, lat)
    where = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    red = np.zeros((height, width))
    for centre, size in zip(centres, sizes, strict=True):
        angle = np.degrees(np.arccos(np.clip(where @ centre, -1, 1)))
        red = np.maximum(red, np.clip((size - angle) / 0.25 + 0.5, 0, 1))  # a clean, smooth edge
    white, ink = np.array((242, 242, 240.0)), np.array((214, 32, 38.0))
    pixels = white * (1 - red[..., None]) + ink * red[..., None]
    return Image.fromarray(pixels.astype(np.uint8))


def prism_plate(width: int = 1270, height: int = 1000) -> Image.Image:
    """A survey prism's target plate, face on: yellow, black wedges from its middle (two up, one
    to each side twice, two down) for aiming at, fine cross lines through the middle, arrow
    heads pointing in at its sides and foot, its prism constant printed in a corner."""
    big = 2
    w, h = width * big, height * big
    plate = Image.new("RGB", (w, h), (0, 0, 0))
    pen = ImageDraw.Draw(plate)
    pen.rounded_rectangle((0, 0, w - 1, h - 1), radius=w // 18, fill=(244, 202, 22))
    cx, cy, reach = w / 2, h / 2, w
    for middle, half in ((62, 13), (118, 13), (163, 8), (197, 8), (17, 8), (343, 8), (242, 11), (298, 11)):
        a0, a1 = math.radians(middle - half), math.radians(middle + half)
        pen.polygon(
            [
                (cx, cy),
                (cx + reach * math.cos(a0), cy - reach * math.sin(a0)),
                (cx + reach * math.cos(a1), cy - reach * math.sin(a1)),
            ],
            fill=(18, 18, 18),
        )
    corners = Image.new("L", (w, h), 0)
    ImageDraw.Draw(corners).rounded_rectangle((0, 0, w - 1, h - 1), radius=w // 18, fill=255)
    plate = Image.composite(plate, Image.new("RGB", (w, h), (244, 202, 22)), corners)
    pen = ImageDraw.Draw(plate)
    pen.line((cx, 0, cx, h), fill=(18, 18, 18), width=3 * big)
    pen.line((0, cy, w, cy), fill=(18, 18, 18), width=3 * big)
    arrow = (198, 214, 40)
    for (x, y), d in (((w * 0.2, cy), (1, 0)), ((w * 0.8, cy), (-1, 0)), ((cx, h * 0.86), (0, -1))):
        tip = (x + d[0] * 75 * big, y + d[1] * 75 * big)
        side = (-d[1] * 55 * big, d[0] * 55 * big)
        pen.polygon([tip, (x + side[0], y + side[1]), (x - side[0], y - side[1])], fill=arrow)
    font = _font(36 * big, bold=True)
    pen.text((w * 0.79, h * 0.08), "K=-35.0MM", fill=(18, 18, 18), font=font)
    pen.text((w * 0.82, h * 0.14), "OFFSET", fill=(18, 18, 18), font=font)
    return plate.resize((width, height), Image.Resampling.LANCZOS)


#: Kalibr's usual AprilGrid: a tag's side (metres); its gaps are 0.3 of it.
KALIBR_TAG = 0.088


def aprilgrid_width(picture: Image.Image, tag: int = 160) -> float:
    """How wide an `aprilgrid` drawn with tags `tag` pixels is in metres, printed at Kalibr's
    usual size (`KALIBR_TAG`)."""
    return picture.width * KALIBR_TAG / tag


def aprilgrid(columns: int = 6, rows: int = 6, tag: int = 160, first: int = 0) -> tuple[Image.Image, Placed]:
    """A Kalibr AprilGrid: tag36h11 tags in a grid, `0.3` of a tag apart, a black square at each
    corner where four meet (so a corner finder can sharpen them); ids from `first`, row by row."""
    family = cv2.aruco.getPredefinedDictionary(TAGS)
    gap = round(tag * 0.3)
    margin = tag // 2
    w, h = columns * tag + (columns - 1) * gap + 2 * margin, rows * tag + (rows - 1) * gap + 2 * margin
    picture = Image.new("RGB", (w, h), WHITE)
    pen = ImageDraw.Draw(picture)
    placed = []
    for r in range(rows):
        for c in range(columns):
            x, y = margin + c * (tag + gap), margin + r * (tag + gap)
            number = first + r * columns + c
            picture.paste(
                Image.fromarray(cv2.aruco.generateImageMarker(family, number, tag, borderBits=1)).convert(
                    "RGB"
                ),
                (x, y),
            )
            placed.append((number, x, y, tag))
    for r in range(rows + 1):
        for c in range(columns + 1):
            x, y = margin + c * (tag + gap) - gap, margin + r * (tag + gap) - gap
            pen.rectangle((x, y, x + gap - 1, y + gap - 1), fill=BLACK)
    return picture, placed


def circle_grid(columns: int = 4, rows: int = 11, spacing: int = 100) -> Image.Image:
    """OpenCV's asymmetric circles grid: `rows` rows of `columns` black dots, every other row
    shifted half a step, on white."""
    margin = spacing
    w, h = (2 * columns - 1) * spacing + 2 * margin, (rows - 1) * spacing + 2 * margin
    picture = Image.new("RGB", (w, h), WHITE)
    pen = ImageDraw.Draw(picture)
    r = spacing * 0.3
    for row in range(rows):
        for col in range(columns):
            x = margin + (2 * col + row % 2) * spacing
            y = margin + row * spacing
            pen.ellipse((x - r, y - r, x + r, y + r), fill=BLACK)
    return picture


def smpte_bars(width: int = 1600, height: int = 900) -> Image.Image:
    """SMPTE colour bars, as a test pattern poster: seven bars at 75%, a castellation row under
    them, and the -I, white, +Q and PLUGE blocks along the foot."""
    picture = Image.new("RGB", (width, height), (0, 0, 0))
    pen = ImageDraw.Draw(picture)
    top = [
        (191, 191, 191),
        (191, 191, 0),
        (0, 191, 191),
        (0, 191, 0),
        (191, 0, 191),
        (191, 0, 0),
        (0, 0, 191),
    ]
    mid = [
        (0, 0, 191),
        (19, 19, 19),
        (191, 0, 191),
        (19, 19, 19),
        (0, 191, 191),
        (19, 19, 19),
        (191, 191, 191),
    ]
    bar = width / 7
    for k, (a, b) in enumerate(zip(top, mid, strict=True)):
        pen.rectangle((k * bar, 0, (k + 1) * bar, height * 0.67), fill=a)
        pen.rectangle((k * bar, height * 0.67, (k + 1) * bar, height * 0.75), fill=b)
    foot = [
        (0, 33, 76, 1.25),
        (255, 255, 255, 1.25),
        (50, 0, 106, 1.25),
        (19, 19, 19, 1.25),
        (9, 9, 9, 1 / 3),
        (19, 19, 19, 1 / 3),
        (29, 29, 29, 1 / 3),
        (19, 19, 19, 1),
    ]
    x = 0.0
    for r_, g_, b_, share in foot:
        pen.rectangle((x, height * 0.75, x + share * bar, height), fill=(r_, g_, b_))
        x += share * bar
    return picture


def clock_face(hour: int = 4, minute: int = 20, size: int = 800) -> Image.Image:
    """An office clock's face reading `hour`:`minute`: white, a tick a minute, numbers, hands."""
    picture = Image.new("RGB", (size, size), (245, 245, 240))
    pen = ImageDraw.Draw(picture)
    c, r = size / 2, size * 0.48
    for k in range(60):
        a = math.radians(6 * k)
        inner = r * (0.86 if k % 5 == 0 else 0.93)
        pen.line(
            (c + inner * math.sin(a), c - inner * math.cos(a), c + r * math.sin(a), c - r * math.cos(a)),
            fill=BLACK,
            width=8 if k % 5 == 0 else 3,
        )
    font = _font(int(size * 0.09), bold=True)
    for n in range(1, 13):
        a = math.radians(30 * n)
        x, y = c + r * 0.72 * math.sin(a), c - r * 0.72 * math.cos(a)
        box = pen.textbbox((0, 0), str(n), font=font)
        pen.text((x - box[2] / 2, y - box[3] / 2), str(n), fill=BLACK, font=font)
    for angle, length, width in ((30 * (hour % 12) + minute / 2, 0.5, 18), (6 * minute, 0.8, 10)):
        a = math.radians(angle)
        pen.line((c, c, c + r * length * math.sin(a), c - r * length * math.cos(a)), fill=BLACK, width=width)
    pen.ellipse((c - 14, c - 14, c + 14, c + 14), fill=(200, 30, 30))
    return picture


def exit_sign(width: int = 800, height: int = 300) -> Image.Image:
    """An emergency exit sign's face: a running figure and an arrow, white on green."""
    picture = Image.new("RGB", (width, height), (0, 150, 70))
    pen = ImageDraw.Draw(picture)
    white = (245, 255, 245)
    h = height
    pen.ellipse((0.12 * h, 0.12 * h, 0.3 * h, 0.3 * h), fill=white)  # head
    pen.line((0.24 * h, 0.32 * h, 0.16 * h, 0.62 * h), fill=white, width=int(0.09 * h))  # body
    for a, b in (
        ((0.16, 0.62), (0.32, 0.85)),
        ((0.16, 0.62), (0.02, 0.9)),
        ((0.22, 0.4), (0.38, 0.52)),
        ((0.22, 0.4), (0.06, 0.45)),
    ):
        pen.line((a[0] * h, a[1] * h, b[0] * h, b[1] * h), fill=white, width=int(0.07 * h))
    pen.rectangle((0.45 * h, 0.12 * h, 0.75 * h, 0.88 * h), outline=white, width=int(0.06 * h))  # door
    y = h / 2
    pen.line((0.95 * h, y, width - 0.35 * h, y), fill=white, width=int(0.12 * h))
    pen.polygon(
        [(width - 0.12 * h, y), (width - 0.4 * h, y - 0.25 * h), (width - 0.4 * h, y + 0.25 * h)], fill=white
    )
    return picture
