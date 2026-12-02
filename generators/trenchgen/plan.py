"""Read a site plan drawn in a paint program (MS Paint and the like).

Black strokes are trenches: thick lines along any route, with bends, branches, T-junctions and
loops. Blue and red strokes are pipes: drawn along inside a trench a pipe is laid on its floor,
drawn across one it is an existing service passing through the walls. Other colours are ignored.

Pixels map to metres by `scale` (metres per pixel). The picture's centre is the origin, x to the
right and y up. Rows of `rgba` run bottom to top (Blender's order); flip a top-down image first.
Only numpy is needed.
"""
from __future__ import annotations

from collections import Counter, deque

import numpy as np
from envirogen import geom2d

N8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def classify(rgba):
    """Masks of black (trench), blue and red (pipe) pixels; tolerant of anti-aliasing and JPEG."""
    rgb = rgba[..., :3]
    opaque = rgba[..., 3] > 0.5 if rgba.shape[-1] > 3 else np.ones(rgba.shape[:2], bool)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    black = opaque & (rgb.max(-1) < 0.35)
    # drawn over black, a thin stroke anti-aliases to dark navy or maroon: judge by how coloured it is
    blue = opaque & (b > 0.3) & (b - np.maximum(r, g) > 0.12)
    red = opaque & (r > 0.3) & (r - np.maximum(g, b) > 0.15)
    return black, blue, red


# --- morphology -----------------------------------------------------------------------------
def _shift(m, dy, dx):
    out = np.zeros_like(m)
    h, w = m.shape
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        m[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def dilate(m, r):
    acc = m.copy()
    for d in range(1, r + 1):
        acc |= _shift(m, d, 0) | _shift(m, -d, 0)
    out = acc.copy()
    for d in range(1, r + 1):
        out |= _shift(acc, 0, d) | _shift(acc, 0, -d)
    return out


def erode(m, r):
    return ~dilate(~m, r)


def half_thickness(m):
    """Per pixel: steps to the background (chessboard distance), i.e. about half the stroke width."""
    ht = np.zeros(m.shape, np.int32)
    cur = m.copy()
    while cur.any():
        ht += cur
        cur = erode(cur, 1)
    return ht


def thin(mask):
    """Zhang-Suen thinning to one-pixel centre lines."""
    img = np.pad(mask, 1).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            P = img
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]
            p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            seq = (p2, p3, p4, p5, p6, p7, p8, p9, p2)
            B = p2.astype(np.int32) + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = sum(((seq[k] == 0) & (seq[k + 1] == 1)).astype(np.int32) for k in range(8))
            if step == 0:
                m = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                m = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            kill = (P[1:-1, 1:-1] == 1) & (B >= 2) & (B <= 6) & (A == 1) & m
            if kill.any():
                img[1:-1, 1:-1][kill] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


# --- centre-line graph ----------------------------------------------------------------------
def _nb(p, S):
    r, c = p
    return [(r + dr, c + dc) for dr, dc in N8 if (r + dr, c + dc) in S]


def _clusters(S):
    seen, out = set(), []
    for p in S:
        if p in seen:
            continue
        comp, q = [p], deque([p])
        seen.add(p)
        while q:
            for n in _nb(q.popleft(), S):
                if n not in seen:
                    seen.add(n); comp.append(n); q.append(n)
        out.append(comp)
    return out


def _farthest(start, S):
    par, q, last = {start: None}, deque([start]), start
    while q:
        last = q.popleft()
        for n in _nb(last, S):
            if n not in par:
                par[n] = last; q.append(n)
    return last, par


def _order(comp):
    """A chain's pixels in order along it; closed if it is a loop with no ends."""
    S = set(comp)
    ends = [p for p in comp if len(_nb(p, S)) <= 1]
    closed = not ends and len(comp) > 3
    if closed:
        S.discard(comp[0])                                # open the loop to walk it
    a = ends[0] if ends else _farthest(next(iter(S)), S)[0]
    b, par = _farthest(a, S)
    path = [b]
    while par[path[-1]] is not None:
        path.append(par[path[-1]])
    return path, closed


_length = geom2d.length


_path_length = _length


def skeleton_graph(sk, spur_px):
    """Centre lines as edges between junctions and free ends; spurs left by thinning removed."""
    S = set(zip(*map(np.ndarray.tolist, np.nonzero(sk))))
    J = {p for p in S if len(_nb(p, S)) >= 3}
    while True:                                           # until every chain is a simple path
        chains = _clusters(S - J)
        grow = set()
        for comp in chains:
            CS = set(comp)
            if sum(len(_nb(p, CS)) <= 1 for p in comp) > 2:
                grow |= {p for p in comp if len(_nb(p, CS)) >= 3}
        if not grow:
            break
        J |= grow
    node_of, nodes = {}, []
    for k, comp in enumerate(_clusters(J)):
        for p in comp:
            node_of[p] = k
        nodes.append(np.mean(comp, 0))
    edges = []
    for comp in chains:
        path, closed = _order(comp)
        touch = lambda p: sorted({node_of[n] for n in _nb(p, J)})
        ta, tb = touch(path[0]), touch(path[-1])
        if closed and not ta and not tb:
            edges.append({"pts": np.array(path + path[:1], float), "a": None, "b": None, "closed": True})
            continue
        if len(path) == 1:
            a = ta[0] if ta else None
            b = ta[1] if len(ta) > 1 else None
        else:
            a = ta[0] if ta else None
            b = tb[0] if tb else None
        pts = [nodes[a]] if a is not None else []
        pts += [np.array(p, float) for p in path]
        pts += [nodes[b]] if b is not None else []
        edges.append({"pts": np.array(pts, float), "a": a, "b": b, "closed": False})
    return _simplify(nodes, edges, spur_px)


def _simplify(nodes, edges, spur_px):
    nodes = [np.array(n, float) for n in nodes]

    def _length(pts):                                     # an edge's length, kept until its points change
        k = id(pts)
        if k not in lengths:
            lengths[k] = (pts, _path_length(pts))
        return lengths[k][1]

    lengths = {}

    def degree():
        d = Counter()
        for e in edges:
            for n in (e["a"], e["b"]):
                if n is not None:
                    d[n] += 1
        return d

    def drop(*gone):
        ids = {id(g) for g in gone}
        edges[:] = [e for e in edges if id(e) not in ids]

    def flip(e):
        e["pts"] = e["pts"][::-1].copy(); e["a"], e["b"] = e["b"], e["a"]

    def merge(link):                                      # its two junctions made one, half way
        keep, gone = link["a"], link["b"]
        nodes[keep] = (nodes[keep] + nodes[gone]) / 2
        drop(link)
        for e in edges:
            for end in ("a", "b"):
                if e[end] == gone:
                    e[end] = keep
            if e["a"] == keep:
                e["pts"][0] = nodes[keep]
                lengths.pop(id(e["pts"]), None)
            if e["b"] == keep:
                e["pts"][-1] = nodes[keep]
                lengths.pop(id(e["pts"]), None)

    while True:
        deg = degree()
        # tiny links between two junctions: one junction
        link = next((e for e in edges if e["a"] is not None and e["b"] is not None and e["a"] != e["b"]
                     and _length(e["pts"]) < 3), None)
        if link:
            merge(link); continue
        # specks, tiny loops, and short doubled links (a pinhole in the stroke splits the centre line)
        speck = next((e for e in edges if e["a"] is None and e["b"] is None
                      and _length(e["pts"]) < (2 * spur_px if e["closed"] else spur_px)), None)
        if not speck:
            speck = next((e for e in edges if e["a"] is not None and e["a"] == e["b"]
                          and _length(e["pts"]) < 4 * spur_px), None)
        if not speck:
            pairs = {}
            for e in edges:
                if e["a"] is not None and e["b"] is not None and e["a"] != e["b"]:
                    pairs.setdefault(frozenset((e["a"], e["b"])), []).append(e)
            for es in pairs.values():
                if len(es) > 1:
                    es.sort(key=lambda e: _length(e["pts"]))
                    if _length(es[-1]["pts"]) < 4 * spur_px:
                        speck = es[-1]
                        break
        if speck:
            drop(speck); continue
        # spurs: short dead ends off a junction (thinning leaves them at thick ends and corners), shortest
        # first, while the junction still has two other edges
        spurs = sorted((e for e in edges if (e["a"] is None) != (e["b"] is None) and _length(e["pts"]) < spur_px),
                       key=lambda e: _length(e["pts"]))
        gone = []
        for e in spurs:
            n = e["a"] if e["a"] is not None else e["b"]
            if deg[n] >= 3:
                gone.append(e)
                deg[n] -= 1
        if gone:
            drop(*gone); continue
        # junctions left with two edges are just a point on one line
        n2s = [n for n, d in deg.items() if d == 2]
        at = {}
        for e in edges:
            for n in {e["a"], e["b"]} - {None}:
                at.setdefault(n, []).append(e)
        for n2 in n2s:
            es = at[n2]
            if len(es) == 1:                              # a loop through the junction
                es[0].update(a=None, b=None, closed=True)
                continue
            e1, e2 = es
            if e1["a"] == n2:
                flip(e1)
            if e2["b"] == n2:
                flip(e2)
            drop(e1, e2)
            e = {"pts": np.vstack([e1["pts"], e2["pts"][1:]]), "a": e1["a"], "b": e2["b"], "closed": False}
            edges.append(e)
            for n in {e["a"], e["b"]} - {None}:
                at[n] = [x for x in at[n] if x is not e1 and x is not e2] + [e]
        if n2s:
            continue
        # a crossing split in two: thinning turns an X of two strokes into two forks joined by a short
        # link, the shallower the crossing the longer (a spur's length or so). One junction again, or
        # the pipes laid along it get a stub between two tees
        link = next((e for e in edges if e["a"] is not None and e["b"] is not None and e["a"] != e["b"]
                     and deg[e["a"]] == deg[e["b"]] == 3 and _length(e["pts"]) < spur_px), None)
        if link:
            merge(link); continue
        break
    deg = degree()
    for e in edges:                                       # a junction with one edge is a free end
        for end in ("a", "b"):
            if e[end] is not None and deg[e[end]] < 2:
                e[end] = None
    return edges


# --- smoothing ------------------------------------------------------------------------------
def _resample(p, ds):
    return geom2d.resample(p, ds)


def smooth_path(pts, closed, sigma, step):
    """Take the hand wobble out (Gaussian along the line), keep the ends where they are, resample."""
    q = _resample(pts, 0.05)
    if closed:
        q = q[:-1]
    k = min(int(3 * sigma / 0.05), len(q) // 2 - 1)
    if k >= 1:
        w = np.exp(-0.5 * (np.arange(-k, k + 1) * 0.05 / sigma) ** 2)
        w /= w.sum()
        if closed:
            pad = np.vstack([q[-k:], q, q[:k]])
        else:                                             # odd reflection pins the ends and their direction
            pad = np.vstack([2 * q[0] - q[k:0:-1], q, 2 * q[-1] - q[-2:-k - 2:-1]])
        q = np.c_[np.convolve(pad[:, 0], w, "valid"), np.convolve(pad[:, 1], w, "valid")]
    if closed:
        q = np.vstack([q, q[:1]])
    return _resample(q, step)


# --- the plan -------------------------------------------------------------------------------
def read_plan(rgba, scale, sigma=0.3, step=0.2):
    """Trenches and pipes from a drawing: {"trenches": [{path, free, closed}], "pipes": [{colour, path}],
    "size": (w, h) in metres}. Paths are (N, 2) arrays in metres."""
    black, blue, red = classify(rgba)
    blue, red = (erode(dilate(m, 2), 2) | m for m in (blue, red))   # mend strokes broken where drawn over black
    blue, red = blue | (red & erode(dilate(blue, 5), 5)), red | (blue & erode(dilate(red, 5), 5))   # and where crossed
    H, W = black.shape
    pipe = blue | red
    if black.any():
        black = erode(dilate(black, 2), 2)                # fill pinholes, which would become little loops
    if pipe.any() and black.any():
        # pipes drawn over a trench break up the black: close those gaps again (without growing the trench)
        r = int(min(8, half_thickness(pipe).max() + 1))
        black = black | (pipe & erode(dilate(black, r), r))

    def to_m(rc):
        return np.c_[(rc[:, 1] + 0.5 - W / 2) * scale, (rc[:, 0] + 0.5 - H / 2) * scale]

    def lines(mask, min_len, min_spur_m=0.0):
        if not mask.any():
            return []
        rr, cc = np.nonzero(mask)
        r0, r1, c0, c1 = max(rr.min() - 2, 0), rr.max() + 3, max(cc.min() - 2, 0), cc.max() + 3
        sub = mask[r0:r1, c0:c1]
        ht = half_thickness(sub)
        sk = thin(sub)
        spur = max(1.5 * float(np.median(ht[sk])) + 3 if sk.any() else 3, min_spur_m / scale)
        out = []
        for e in skeleton_graph(sk, spur):
            path = to_m(e["pts"] + [r0, c0])
            if _length(path) < min_len:
                continue
            out.append({"path": smooth_path(path, e["closed"], sigma, step), "closed": e["closed"],
                        "free": (e["a"] is None and not e["closed"], e["b"] is None and not e["closed"])})
        return out

    trenches = lines(black, 0.4)
    # a pipe stroke drawn over black is ragged: its centre line sprouts whiskers, which are not branches
    pipes = [dict(p, colour=c) for c, m in (("blue", blue), ("red", red)) for p in lines(m, 0.3, 1.5)]
    return {"trenches": trenches, "pipes": pipes, "size": (W * scale, H * scale)}
