"""Debug sheet for a build: what the drawing was read as, and where everything went.

    python debug_plan.py out/sketch2          # needs Pillow and numpy; writes out/sketch2/debug_plan.png

1. the drawing
2. how it was read: black / blue / red pixel classes, the trench centre lines (green) and pipe
   centre lines extracted from them, free ends (circles) and junctions (squares)
3. the site plan in metres: trench outlines, spoil heaps (shaded by height), the work side (arrows),
   pipes by role (laid solid, existing crossing services dashed), road plates and walkways, the
   laydowns (pipe stock, fittings pallets, sand piles), the pump and its puddle, pegs, barrier
   tape, profile boards, SimReady kit, preview cameras; dug and heaped volumes
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import plan

W_OUT = 1600
PIPE_COL = {"pvc_blue": (30, 90, 240), "ductile_iron": (30, 90, 240), "pvc_red": (220, 30, 30),
            "hdpe_black": (40, 40, 40), "pvc_orange": (240, 140, 20), "concrete": (130, 130, 130)}
YARD_COL = {"SAND": (235, 205, 140), "GRAVEL": (170, 170, 165), "TOPSOIL": (95, 70, 45)}
# scale bar: lengths it may take (m) and how many black / white segments each is split into
SCALE_BARS = {1: 5, 2: 4, 5: 5, 10: 5, 20: 4, 50: 5, 100: 5}
SCALE_SHARE = 0.18           # the bar is the longest of those up to this share of the plan's width
_FONTS = {}


def font(size=15):
    if size not in _FONTS:
        _FONTS[size] = ImageFont.load_default(size=size)
    return _FONTS[size]


def wrap(dr, text, width, fnt):
    """text in lines no wider than width px (broken at spaces)."""
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and dr.textlength(cur + " " + word, font=fnt) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    return lines + [cur]


def title(img, text, y=0, fg=(255, 255, 255), bg=(0, 0, 0), fnt=None):
    """text in a band at the top left (from y down), wrapped to the image's width; returns the y below it."""
    fnt = fnt or font()
    dr = ImageDraw.Draw(img)
    step = fnt.size + 6
    for line in wrap(dr, text, img.width - 16, fnt):
        dr.rectangle((0, y, dr.textlength(line, font=fnt) + 16, y + step), fill=bg)
        dr.text((8, y + 3), line, fill=fg, font=fnt)
        y += step
    return y


def drawing_panels(image, scale, width=W_OUT):
    """Panels 1 and 2: the drawing, and how it was read."""
    src = Image.open(image).convert("RGBA")
    rgba = np.asarray(src).astype(np.float32)[::-1] / 255
    black, blue, red = plan.classify(rgba)
    read = plan.read_plan(rgba, scale)
    Hpx, Wpx = black.shape
    rr, cc = np.nonzero(black | blue | red)                  # crop both panels to what was drawn
    m = 40
    box = (max(cc.min() - m, 0), max(Hpx - 1 - rr.max() - m, 0), min(cc.max() + m, Wpx), min(Hpx - rr.min() + m, Hpx))
    k = width / (box[2] - box[0])
    size = (width, int((box[3] - box[1]) * k))
    panels = [src.convert("RGB").crop(box).resize(size)]
    title(panels[0], "1  drawing")
    cls = np.full((Hpx, Wpx, 3), 255, np.uint8)
    cls[black] = (90, 90, 90)
    cls[blue] = (120, 170, 255)
    cls[red] = (255, 140, 140)
    im = Image.fromarray(cls[::-1]).crop(box).resize(size, Image.NEAREST)
    dr = ImageDraw.Draw(im)
    to_px = lambda p: ((p[0] / scale + Wpx / 2 - box[0]) * k, (Hpx / 2 - p[1] / scale - box[1]) * k)
    for t in read["trenches"]:
        xy = [to_px(p) for p in t["path"]]
        dr.line(xy, fill=(0, 170, 60), width=3)
        for e, end in zip(t["free"], (t["path"][0], t["path"][-1])):
            x, y = to_px(end)
            (dr.ellipse if e else dr.rectangle)((x - 6, y - 6, x + 6, y + 6), outline=(0, 120, 40), width=2)
    for q in read["pipes"]:
        xy = [to_px(p) for p in q["path"]]
        dr.line(xy, fill=(0, 40, 200) if q["colour"] == "blue" else (200, 0, 0), width=2)
        dr.text(xy[len(xy) // 2], f"{plan._length(q['path']):.1f} m", fill=(0, 0, 0), font=font())
    title(im, f"2  read: {len(read['trenches'])} trench runs, {len(read['pipes'])} pipe strokes "
              "(grey/blue/red pixels; green centre lines; o free end, [] junction)")
    panels.append(im)
    return panels


def scale_bar(img, ppm, margin=14, bar_h=7):
    """An architect's scale bar in the bottom-left corner: alternating segments, 0 and its length in m."""
    dr = ImageDraw.Draw(img)
    fits = [L for L in SCALE_BARS if L * ppm <= SCALE_SHARE * img.width]
    L = max(fits) if fits else min(SCALE_BARS)
    n, seg = SCALE_BARS[L], L * ppm / SCALE_BARS[L]
    fnt = font(13)
    x0, y0 = margin, img.height - margin - bar_h
    end = f"{L} m"
    box = (x0 - 6, y0 - 22, x0 + L * ppm + dr.textlength(end, font=fnt) / 2 + 6, y0 + bar_h + 6)
    dr.rectangle(box, fill=(255, 255, 255))
    for k in range(n):
        dr.rectangle((x0 + k * seg, y0, x0 + (k + 1) * seg, y0 + bar_h),
                     fill=(0, 0, 0) if k % 2 == 0 else (255, 255, 255), outline=(0, 0, 0))
    for x, text in ((x0, "0"), (x0 + L * ppm, end)):
        dr.line((x, y0 - 4, x, y0), fill=(0, 0, 0), width=1)
        dr.text((x - dr.textlength(text, font=fnt) / 2, y0 - 20), text, fill=(0, 0, 0), font=fnt)
    return box


def site_panel(P, heap, width=W_OUT, labels=True, height=None, view=None, fill=False):
    """Panel 3: the site plan in metres (P: plan.json's dict; heap: the spoil heights over its grid),
    width px wide, or narrower to fit within height. view: (lo, hi) in m to show at least (a live
    view keeps its framing); the one used is left in the image's info["view"]. labels=False: the
    GUI's preview, the main things only and no text. fill (with height): exactly width x height, more
    ground shown round the site to fill it."""
    simple = not labels
    scene = P.get("scene", {})
    pts = np.array([p for r in P["runs"] for p in r["outline"]])   # the site: the road and swale run off its edges
    g = P["grid"]
    glo, res, (ny, nx) = np.array(g["lo"]), g["res"], g["shape"]
    ghi = glo + res * np.array([nx - 1, ny - 1])
    pad = 1.0
    lo, hi = np.minimum(glo, pts.min(0)) - pad, np.maximum(ghi, pts.max(0)) + pad
    if view is not None:
        lo, hi = np.minimum(lo, view[0]), np.maximum(hi, view[1])
    if fill and height:                                   # widen the view (about its middle) to the box's shape
        span, want = hi - lo, width / height
        grow = np.array([span[1] * want - span[0], 0.0]) if span[0] / span[1] < want else np.array([0.0, span[0] / want - span[1]])
        lo, hi = lo - grow / 2, hi + grow / 2
    ppm = width / (hi[0] - lo[0])
    if height:
        ppm = min(ppm, height / (hi[1] - lo[1]))
        width = int((hi[0] - lo[0]) * ppm)
    H_OUT = int((hi[1] - lo[1]) * ppm)
    fnt = font(15 if width >= 900 else 13)
    img = Image.new("RGB", (width, H_OUT), (232, 240, 222))
    shade = np.clip(heap / max(float(heap.max()), 1e-3), 0, 1)
    hm = np.zeros((ny, nx, 4), np.uint8)
    hm[..., :3] = (150, 105, 60)
    hm[..., 3] = (shade * 230).astype(np.uint8)
    hm_img = Image.fromarray(hm[::-1], "RGBA").resize((int(nx * res * ppm), int(ny * res * ppm)))
    ox, oy = (glo[0] - lo[0]) * ppm, (hi[1] - ghi[1]) * ppm
    dr = ImageDraw.Draw(img)
    M = lambda p: ((p[0] - lo[0]) * ppm, (hi[1] - p[1]) * ppm)
    for poly, fill in scene.get("bands", []):             # the swale and road reserve, under the spoil
        dr.polygon([M(p) for p in poly], fill=tuple(fill))
    img.paste(hm_img, (int(ox), int(oy)), hm_img)
    if not simple:
        dr.rectangle((*M((glo[0], ghi[1])), *M((ghi[0], glo[1]))), outline=(160, 170, 150), width=1)

    def rect(c, t, half_along, half_across, **kw):
        c, t = np.asarray(c), np.asarray(t)
        n = np.array([-t[1], t[0]])
        dr.polygon([M(c + t * u + n * v) for u, v in ((-half_along, -half_across), (half_along, -half_across),
                                                        (half_along, half_across), (-half_along, half_across))], **kw)

    notes = []                                            # (rank, point, text, colour): placed last

    def label(p, text, col=(0, 0, 0), rank=5):
        if labels:
            notes.append((rank, len(notes), p, text, col))

    def dashed(path, col, w, on=0.35, off=0.25):
        path = np.asarray(path)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        L = np.r_[0, np.cumsum(seg)]
        for i in range(len(path) - 1):
            if (L[i] % (on + off)) < on:
                dr.line([M(path[i]), M(path[i + 1])], fill=col, width=w)

    for line, col, w, dash in scene.get("lines", []):     # swale centre, road centre line
        line = np.asarray(line, float)
        if dash:
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            q = np.linspace(0, L[-1], max(int(L[-1] / 0.1), 2))
            dashed(np.c_[np.interp(q, L, line[:, 0]), np.interp(q, L, line[:, 1])], tuple(col), w, 0.8, 0.5)
        else:
            dr.line([M(p) for p in line], fill=tuple(col), width=w)
    for k, r in enumerate(P["runs"]):
        dr.polygon([M(p) for p in r["outline"]], fill=(70, 55, 40), outline=(20, 15, 10))
        if len(r.get("fill", [])) > 1:                    # backfilled: a pale band of fill over it
            dr.line([M(p) for p in r["fill"]], fill=(185, 160, 120), width=max(int(ppm * 1.1), 3), joint="curve")
            label(r["fill"][len(r["fill"]) // 2], "backfilled", (110, 80, 40), rank=6)
        if simple:
            continue
        c = np.array(r["centre"])
        dr.line([M(p) for p in c], fill=(200, 190, 170), width=1)
        i = len(c) // 2
        t = c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)]
        t /= np.linalg.norm(t) + 1e-9
        nrm = np.array([-t[1], t[0]]) * r["work"]
        a0, a1 = c[i] + nrm * 1.0, c[i] + nrm * 2.2
        dr.line([M(a0), M(a1)], fill=(0, 140, 60), width=3)
        label(a1, f"run {k}", (0, 110, 40), rank=8)
    for q in P["pipes"]:
        col = PIPE_COL.get(q["kind"], (0, 0, 0))
        if q["role"] == "laid":
            dr.line([M(p) for p in q["path"]], fill=col, width=4)
        else:
            dashed(q["path"], col, 3)
    pr = P.get("props", {})
    for c in pr.get("crossings", []):
        plates = c["kind"] == "plates"
        rect(c["c"], c["t"], c["half_along"], c["half_across"], fill=(110, 110, 115) if plates else (225, 150, 60),
             outline=(0, 0, 0))
        label(c["c"], "plates" if plates else "walkway")
    for k, s in enumerate(pr.get("stocks", [])):
        rect(s["c"], s["t"], 3.25, 0.45, fill=(60, 120, 230), outline=(0, 0, 60))
        label(s["c"], f"pipe stock {k}")
    for k, s in enumerate(pr.get("pallets", [])):
        rect(s["c"], s["t"], 0.6, 0.5, fill=(205, 170, 110), outline=(80, 60, 30))
        label(s["c"], f"fittings {k}")
    for w in (() if simple else pr.get("walks", [])):
        dashed(w, (150, 110, 70), 2, 0.15, 0.15)
    for s in pr.get("piles", []):
        t = np.array(s.get("t", (1.0, 0.0)))
        nrm = np.array([-t[1], t[0]])
        ring = [np.array(s["c"]) + t * s.get("e", 1.0) * s["r"] * np.cos(q) + nrm * s["r"] * np.sin(q)
                for q in np.linspace(0, 2 * np.pi, 33)]
        dr.polygon([M(p) for p in ring], fill=YARD_COL.get(s.get("label"), (235, 205, 140)), outline=(80, 60, 30))
        label(s["c"], f"{s.get('label', 'sand').lower()} {s.get('vol', 0):.1f} m3", rank=2)
    for p in pr.get("puddle", []):
        x, y = M(p)
        dr.rectangle((x - 1, y - 1, x + 1, y + 1), fill=(40, 120, 170))
    if pr.get("pump"):
        x, y = M(pr["pump"])
        dr.rectangle((x - 5, y - 5, x + 5, y + 5), fill=(220, 30, 20), outline=(0, 0, 0))
        label(pr["pump"], "pump", rank=1)
    for b in pr.get("barrier", []):                       # tape red, posts orange, a snapped span dotted
        q = b["posts"]
        for k in range(len(q) - 1):
            if k in b.get("snapped", []):
                dashed(np.linspace(q[k], q[k + 1], 16), (220, 20, 20), 2, 0.1, 0.3)
            else:
                dr.line([M(q[k]), M(q[k + 1])], fill=(220, 20, 20), width=2)
        for p in (() if simple else q):
            x, y = M(p)
            dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 120, 0), outline=(0, 0, 0))
    if simple:                                            # the small stuff: the build's plan sheet has it
        pr = {k: v for k, v in pr.items() if k not in ("pegs", "stakes", "boards", "ladders", "kit", "cameras")}
    for p in pr.get("pegs", []):
        x, y = M(p)
        dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(255, 40, 140))
    st = pr.get("stakes", [])                             # the line set out ahead: dashed, a cross at each stake
    if st:
        dashed(st, (255, 40, 140), 2, 0.3, 0.3)
        for p in st:
            x, y = M(p)
            dr.line((x - 4, y - 4, x + 4, y + 4), fill=(255, 40, 140), width=2)
            dr.line((x - 4, y + 4, x + 4, y - 4), fill=(255, 40, 140), width=2)
        label(st[-1], "stakeout", (200, 30, 110))
    for b in pr.get("boards", []):
        c, t = np.array(b["c"]), np.array(b["t"])
        n = np.array([-t[1], t[0]])
        dr.line([M(c - n * 0.8), M(c + n * 0.8)], fill=(255, 40, 140), width=3)
    for b in pr.get("ladders", []):                       # a ladder: rails across the wall, seen from above
        c, t = np.array(b["c"]), np.array(b["t"])
        n = np.array([-t[1], t[0]])
        for w in (-0.2, 0.2):
            dr.line([M(c - t * 0.5 + n * w), M(c + t * 0.5 + n * w)], fill=(170, 175, 185), width=2)
        for u in np.linspace(-0.4, 0.4, 4):
            dr.line([M(c + t * u - n * 0.2), M(c + t * u + n * 0.2)], fill=(170, 175, 185), width=1)
        label(c, "ladder", (90, 90, 100))
    counts = {}
    for kt in pr.get("kit", []):
        x, y = M(kt["xy"])
        dr.rectangle((x - 3, y - 3, x + 3, y + 3), outline=(90, 0, 120), width=2)
        counts[kt["asset"]] = counts.get(kt["asset"], 0) + 1
    sv = P.get("survey")                                  # the surveyor's walk (survey.py), over everything
    if sv and len(sv["route"]) > 1:
        dr.line([M(p) for p in sv["route"]], fill=(255, 255, 255), width=5, joint="curve")
        dr.line([M(p) for p in sv["route"]], fill=(0, 150, 255), width=3, joint="curve")
        for s in sv["stops"]:
            x, y = M(s["xy"])
            dr.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 255, 255), outline=(0, 90, 200), width=2)
        x, y = M(sv["route"][0])
        dr.rectangle((x - 6, y - 6, x + 6, y + 6), fill=(0, 150, 255), outline=(255, 255, 255), width=2)
        label(sv["route"][0], f"surveyor: {sv['metres']:.0f} m, {sv['seconds'] / 60:.1f} min", (0, 90, 200), rank=0)
    for cam in pr.get("cameras", []):
        e, t = cam["eye"], cam["target"]
        dr.line([M(e), M(t)], fill=(120, 120, 120), width=1)
        x, y = M(e)
        dr.polygon([(x, y - 5), (x - 4, y + 4), (x + 4, y + 4)], fill=(60, 60, 60))
        label(e, cam["name"], (60, 60, 60), rank=9)
    v = P["volumes"]
    yard = "   ".join(f"{k} {v[k]:.1f} m3" for k in ("sand", "gravel", "topsoil") if k in v)
    lines = [f"dug {v['dug']:.1f} m3   spoil {v['spoil']:.1f} m3   ratio {v['spoil'] / max(v['dug'], 1e-6):.2f}"
             + (f"   yard: {yard}" if yard else ""),
             "kit: " + (", ".join(f"{n} x{c}" for n, c in sorted(counts.items())) if width >= 900   # a narrow panel: just how much
                        else f"{sum(counts.values())} pieces, {len(counts)} models")]
    y = 0
    if labels:                                            # without: the picture alone (the GUI's preview)
        y = title(img, "3  site plan (m): outlines, spoil shaded, pipes laid solid / crossing dashed, run work sides "
                       "(arrows), props, cameras", fnt=fnt)
        for s in lines:
            y = title(img, s, y, fg=(0, 0, 0), bg=(255, 255, 255), fnt=fnt)
    taken = [(0, 0, img.width, y), scale_bar(img, ppm)]
    # labels, most important first, each beside its point where it covers no other label (or the
    # header and scale bar); one with nowhere to go is left out
    h = fnt.size + 2
    for _, _, p, text, col in sorted(notes, key=lambda n: n[:2]):
        x, yy = M(p)
        w = dr.textlength(text, font=fnt)
        for dx, dy in ((6, -h / 2), (-w - 6, -h / 2), (-w / 2, -h - 5), (-w / 2, 5), (6, -h - 2), (6, 2)):
            box = (x + dx - 2, yy + dy - 2, x + dx + w + 2, yy + dy + h + 2)
            if box[0] < 0 or box[1] < 0 or box[2] > img.width or box[3] > img.height:
                continue
            if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):
                continue
            taken.append(box)
            dr.text((x + dx, yy + dy), text, fill=col, font=fnt, stroke_width=2, stroke_fill=(255, 255, 255))
            break
    img.info["view"] = (lo, hi)
    return img


def sheet(P, heap, width=W_OUT):
    """The three panels stacked."""
    panels = (drawing_panels(P["image"], P["scale"], width) if P["image"] else []) + [site_panel(P, heap, width)]
    out = Image.new("RGB", (width, sum(p.height for p in panels) + 8 * len(panels)), (255, 255, 255))
    y = 0
    for p in panels:
        out.paste(p, (0, y))
        y += p.height + 8
    return out


if __name__ == "__main__":
    # debug_plan.py <build folder> [<survey folder>]: the build's sheet into its folder, or with a
    # survey's route on it into the survey's folder (each survey has a folder of its own)
    d = Path(sys.argv[1])
    into = Path(sys.argv[2]) if len(sys.argv) > 2 else d
    P = json.loads((d / "plan.json").read_text())
    if (into / "survey.json").is_file():
        P["survey"] = json.loads((into / "survey.json").read_text())
    sheet(P, np.load(d / "heap.npy")).save(into / "debug_plan.png")
    print(into / "debug_plan.png")
