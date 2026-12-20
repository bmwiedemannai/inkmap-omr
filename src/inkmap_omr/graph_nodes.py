#!/usr/bin/env python3
"""Learned notation graph (after Pacha, Calvo-Zaragoza and Hajic 2019), part 1: the NODES.

A reader strip (reader_data.strip: detector v5 class maps, 32 channels of uint8 coverage, 128 px
high, 8 px per staff space, staff centre at row 64; and the grey strip) becomes a list of
primitive objects:

  head    filled (class 2) or hollow (16) note head; merged blobs (chord seconds and thirds,
          heads touching in a run) are split into round(area / single head area) heads by a
          deterministic k-means on the blob's pixels
  stem 3, beam 13, flag 14, rest 5, dot 6, acc 29/30/31 (# b n) and 4 (other: double sharp),
  arc 15/12 (tie and slur: the detector confuses them, the graph decides), bar 26/27/28,
  ledger 17, script 7, text 11, clef 18-21, key 23-25, time 22, dyn 9

Every node: {"i", "kind", "sub", "x0", "y0", "x1", "y1" (bbox, inclusive), "cx", "cy", "area",
"conf" (mean coverage of its class group over its pixels / 255), "pix" (ys, xs of its pixels)}.
Heads also carry "pos" (staff position, diatonic steps above the bottom line: row 80 = p0,
4 px per step).

`bars` cuts a staff at its barlines (barline columns over the middle four spaces; runs closer
than 1.2 spaces are one barline: double and repeat bars); a stretch before a barline that is
followed by a clef within 3 spaces is a prefatory staff (incipit) and is left out.

`candidates` lists the candidate pairs of every relation within its radius; `crop` cuts the
model input of a pair (or a single node) out of the strip's channel stack.

Deterministic: no random numbers; k-means starts from points spread along the blob's main axis.
"""
import numpy as np

PX_SP = 8
CENTRE = 64
P0_ROW = CENTRE + 2 * PX_SP          # bottom staff line

GROUPS = {
    "head": (2, 16), "stem": (3,), "beam": (13,), "flag": (14,), "rest": (5,), "dot": (6,),
    "acc": (29, 30, 31, 4), "arc": (15, 12), "bar": (26, 27, 28), "ledger": (17,),
    "script": (7,), "text": (11,), "clef": (18, 19, 20, 21), "key": (23, 24, 25),
    "time": (22,), "dyn": (9,), "struct": (10,), "breathe": (8,),
}
THIN = {"stem", "bar", "ledger", "beam", "arc"}
THR_THIN, THR = 48, 80
ACC_SUB = {29: "#", 30: "b", 31: "n", 4: "x"}
KEY_ACC = {"23": "#", "24": "b", "25": "n"}      # key-signature class -> accidental kind


def acc_kind(d):
    """the accidental kind of an acc or key node."""
    return KEY_ACC.get(d["sub"]) if d["kind"] == "key" else d["sub"]
CLEF_SUB = {18: "g", 19: "f", 20: "c", 21: "8"}
MIN_AREA = {"head": 12, "stem": 6, "beam": 10, "flag": 6, "rest": 10, "dot": 2, "acc": 8,
            "arc": 8, "bar": 10, "ledger": 4, "script": 4, "text": 6, "clef": 20, "key": 6,
            "time": 10, "dyn": 6, "struct": 10, "breathe": 4}
HEAD_AREA = 0.95 * PX_SP * PX_SP     # filled single head (holes filled), fallback


def pos_of(cy):
    return int(round((P0_ROW - cy) / (PX_SP / 2)))


def class_map(maps):
    """Per pixel the v5 class among the symbol classes (not paper, not staff) where its
    coverage reaches the group threshold, else 0."""
    sym = maps[2:].astype(np.int32)
    arg = sym.argmax(0) + 2
    val = sym.max(0)
    thr = np.full(32, THR, np.int32)
    for g, cs in GROUPS.items():
        if g in THIN:
            thr[list(cs)] = THR_THIN
    return np.where(val >= thr[arg], arg, 0).astype(np.uint8)


def _fill_holes(mask):
    import cv2
    m = mask.astype(np.uint8)
    h, w = m.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = m
    flood = pad.copy()
    ff = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return mask | holes


def _kmeans(pts, k, iters=20):
    """deterministic k-means of points [N, 2] (y, x): starts spread along the main axis."""
    c = pts.mean(0)
    d = pts - c
    if len(pts) > 1:
        _u, _s, vt = np.linalg.svd(d, full_matrices=False)
        ax = vt[0]
    else:
        ax = np.array([0.0, 1.0])
    proj = d @ ax
    qs = np.quantile(proj, (np.arange(k) + 0.5) / k)
    cent = c + qs[:, None] * ax[None, :]
    lab = np.zeros(len(pts), np.int64)
    for _ in range(iters):
        dist = ((pts[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        lab = dist.argmin(1)
        new = np.array([pts[lab == j].mean(0) if (lab == j).any() else cent[j]
                        for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    return lab, cent


def _node(i, kind, sub, ys, xs, cov):
    return {"i": i, "kind": kind, "sub": sub,
            "x0": int(xs.min()), "y0": int(ys.min()), "x1": int(xs.max()), "y1": int(ys.max()),
            "cx": float(xs.mean()), "cy": float(ys.mean()), "area": int(len(xs)),
            "conf": round(float(cov[ys, xs].mean()) / 255, 4),
            "pix": (ys.astype(np.int16), xs.astype(np.int16))}


def nodes(maps):
    """strip maps [32, 128, W] -> list of nodes (see module text), sorted by (cx, cy, kind)."""
    import cv2
    cm = class_map(maps)
    out = []
    head_blobs = []
    for g, cs in GROUPS.items():
        mask = np.isin(cm, cs)
        if not mask.any():
            continue
        cov = maps[list(cs)].astype(np.int32).sum(0).clip(0, 255)
        if g == "head":
            mask = _fill_holes(mask)
        n, lab, st, _cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            if st[k, 4] < MIN_AREA[g]:
                continue
            ys, xs = np.nonzero(lab == k)
            if g == "head":
                head_blobs.append((ys, xs, cov))
                continue
            cls_here = cm[ys, xs]
            cls_here = cls_here[cls_here > 0]
            main = int(np.bincount(cls_here).argmax()) if len(cls_here) else cs[0]
            sub = ACC_SUB.get(main) if g == "acc" else CLEF_SUB.get(main) if g == "clef" \
                else str(main) if g in ("bar", "key", "arc") else None
            nd = _node(0, g, sub, ys, xs, cov)
            if g == "arc":
                lm, rm = xs <= xs.min() + 2, xs >= xs.max() - 2
                nd["lx"], nd["ly"] = float(xs[lm].mean()), float(ys[lm].mean())
                nd["rx"], nd["ry"] = float(xs[rm].mean()), float(ys[rm].mean())
                # the detector's own call (class 15 tie, 12 slur): share of tie pixels (round 2)
                nd["tie_share"] = round(float((cls_here == 15).sum()) / max(1, len(cls_here)), 4)
            out.append(nd)
    # single-head area: median of the blobs that look like one head
    singles = [len(xs) for ys, xs, _c in head_blobs
               if xs.max() - xs.min() + 1 <= 1.7 * PX_SP and ys.max() - ys.min() + 1 <= 1.4 * PX_SP
               and len(xs) >= 0.4 * HEAD_AREA]
    a1 = float(np.median(singles)) if len(singles) >= 3 else HEAD_AREA
    a1 = min(max(a1, 0.6 * HEAD_AREA), 1.4 * HEAD_AREA)
    for ys, xs, cov in head_blobs:
        k = max(1, int(round(len(xs) / a1)))
        k = min(k, max(1, len(xs) // 20))
        cls_px = cm[ys, xs]
        if k == 1:
            parts = [(ys, xs)]
        else:
            lab, _c = _kmeans(np.stack([ys, xs], 1).astype(np.float64), k)
            parts = [(ys[lab == j], xs[lab == j]) for j in range(k) if (lab == j).sum() >= 4]
        for py, px in parts:
            c = cm[py, px]
            hollow = int((c == 16).sum()) > int((c == 2).sum())
            nd = _node(0, "head", "hollow" if hollow else "filled", py, px, cov)
            nd["pos"] = pos_of(nd["cy"])
            nd["split"] = len(parts)
            out.append(nd)
        del cls_px
    snap_ledgers(out)
    out.sort(key=lambda d: (round(d["cx"], 2), round(d["cy"], 2), d["kind"]))
    for i, d in enumerate(out):
        d["i"] = i
    return out


def snap_ledgers(nds):
    """positions of heads beyond the staff from their nearest ledger line: the detector gives
    the part of a head that touches a ledger to the ledger, so the head's centre moves off the
    line by 1-3 px and the plain formula reads a head in the space by a ledger one step too far
    out (round g1, Haydn parts: 77 of 79 position errors were ledger heads, 75 of them one step
    out).  A ledger overlapping the head (columns) gives an even position (a line); the head is
    on it (centre within 2 px), or in the space above / below it (2-6.5 px)."""
    ledgers = [d for d in nds if d["kind"] == "ledger"]
    for h in nds:
        if h["kind"] != "head" or -1 <= h["pos"] <= 9:
            continue
        near = [l for l in ledgers if l["x1"] >= h["x0"] - 2 and l["x0"] <= h["x1"] + 2
                and abs(l["cy"] - h["cy"]) <= 7]
        if not near:
            continue
        l = min(near, key=lambda l: (abs(l["cy"] - h["cy"]), l["i"] if "i" in l else 0, l["cx"]))
        pl = 2 * int(round((P0_ROW - l["cy"]) / PX_SP))
        d = l["cy"] - h["cy"]                    # > 0: the head is above the line
        if abs(d) < 2:
            p = pl
        elif 2 <= d <= 6.5:
            p = pl + 1
        elif -6.5 <= d <= -2:
            p = pl - 1
        else:
            continue
        if p != h["pos"]:
            h["pos_raw"] = h["pos"]
            h["pos"] = p


def barlines(maps, nds=None):
    """x of the barlines of a strip: columns where barline classes cover >= half of the middle
    four spaces; runs closer than 1.2 spaces merged (double / repeat bars) -> [(x0, x1, kind)]
    with kind "bar", "double", "repeat"."""
    cm = class_map(maps)
    band = cm[CENTRE - 2 * PX_SP:CENTRE + 2 * PX_SP]
    col = np.isin(band, GROUPS["bar"]).mean(0) >= 0.5
    edges = np.flatnonzero(np.diff(np.r_[0, col.astype(np.int8), 0]))
    runs = [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])]
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 1.2 * PX_SP:
            merged[-1][1] = r[1]
            merged[-1].append("m")
        else:
            merged.append(r)
    out = []
    for r in merged:
        x0, x1 = r[0], r[1]
        seg = band[:, x0:x1 + 1]
        kinds = np.bincount(seg[np.isin(seg, GROUPS["bar"])], minlength=32)
        kind = "repeat" if kinds[28] > 0.5 * kinds.sum() else \
            "double" if (kinds[27] > 0.3 * kinds.sum() or len(r) > 2) else "bar"
        out.append((x0, x1, kind))
    return out


EVENT_KINDS = ("head", "rest")


EMPTY_MIN = 3.0          # spaces: an empty stretch between two barlines this wide is a bar (round 2)
PRE_KINDS = ("clef", "key", "time")


def bars(maps, nds, empty=True):
    """cut a staff into bars -> list of (x_lo, x_hi, barline kind closing it or None).
    The stretch before the first barline holds the clef etc. and the first bar; a stretch whose
    next barline is followed by a clef within 3 spaces is a prefatory staff (incipit):
    everything up to that barline is left out.  A stretch with a head or rest is a bar.
    Round 2 (empty=True): a stretch without one is a bar too when it lies between two barlines,
    after the staff's leading clef / key / time signs, and is at least EMPTY_MIN spaces wide
    (whole-bar and multi-bar rests the detector does not call rests; round 1 dropped them and
    lost the staff's bar count: 34 of the 44 Haydn test staves with another bar count were one
    bar short); empty stretches split by a "repeat" barline are one bar (the serifs of a
    multi-bar rest read as thick barlines).  Measured on the Haydn train pages (% 4 in {0, 2}):
    staves with the label's bar count 701 -> 771 of 805; NBA training rows 1,100 -> 1,102 of
    1,114.  Such a bar has no events: the decoder leaves it open ("empty")."""
    bl = barlines(maps, nds)
    W = maps.shape[2]
    cuts = [(-1, -1, None)] + bl
    segs = []
    for (a0, a1, ak), nxt in zip(cuts, cuts[1:] + [(W, W, None)]):
        lo, hi = a1 + 1, nxt[0] - 1
        if hi - lo < PX_SP:
            continue
        segs.append((lo, hi, nxt[2], ak))
    clefs = [d for d in nds if d["kind"] == "clef"]
    start = 0
    for k, (lo, hi, _kind, _ak) in enumerate(segs[:-1]):
        nlo = segs[k + 1][0]
        if any(nlo - PX_SP <= c["x0"] <= nlo + 3 * PX_SP for c in clefs) and \
                any(c["x1"] < hi for c in clefs):
            start = k + 1                # a clef right after this barline: a new staff start
    evx = [d["cx"] for d in nds if d["kind"] in EVENT_KINDS and _in_staff(d)]
    x_first = min(evx + [W])
    pre = [d["x1"] for d in nds if d["kind"] in PRE_KINDS and d["cx"] < x_first
           and abs(d["cy"] - CENTRE) <= 3 * PX_SP]
    x_pre = max(pre) if pre else 0
    out = []
    prev_empty = False
    for lo, hi, kind, ak in segs[start:]:
        if any(lo <= x <= hi for x in evx):
            out.append((lo, hi, kind))
            prev_empty = False
            continue
        if not empty:
            continue
        inner = ak is not None and kind is not None and lo >= x_pre
        if not inner or (hi - lo < EMPTY_MIN * PX_SP and not prev_empty):
            prev_empty = False
            continue
        if prev_empty and ak == "repeat":
            out[-1] = (out[-1][0], hi, kind)
        else:
            out.append((lo, hi, kind))
        prev_empty = True
    return out


def _in_staff(d):
    """an event node that can belong to this staff: its centre within 7 spaces of the centre
    (heads on up to 5 ledger lines), not the lyrics line far below."""
    return abs(d["cy"] - CENTRE) <= 7 * PX_SP


# relations: name -> (kind A, kind B, number of classes)
REL = {
    "head_stem": ("head", "stem", 2),
    "stem_beam": ("stem", "beam", 5),      # number of beam lines the stem meets in that beam
    "stem_flag": ("stem", "flag", 5),      # number of flags
    "head_acc": ("head", "acc", 2),
    "head_dot": ("head", "dot", 2),
    "head_tie": ("head", "arc", 2),        # a tie starts at this head
    "head_head": ("head", "head", 2),      # same chord (one event)
    "rest_dot": ("rest", "dot", 2),
    "rest_val": ("rest", None, 9),         # 0 = not a rest, 1..8 = d0 d1 d2 d4 d8 d16 d32 d64
    "head_kind": ("head", None, 3),        # 0 normal, 1 grace / cue-size grace, 2 not a head
    "head_t3": ("head", None, 2),          # the head's event is a triplet member
    "script_ferm": ("script", None, 2),    # the script is a fermata
    # the number of beam lines + flags the stem carries (its stem-beam / stem-flag edges
    # counted): the detector merges the beam lines of a group into components whose split
    # varies, so the per-component multiplicities above could be labelled only where the split
    # was clear (round g1 read mixed 16th / 32nd groups badly); the count per stem is labelled
    # for every stem of a matched head
    "stem_nbeam": ("stem", None, 5),
    # round 2: the same head-arc pair seen at the arc's END (crop centred on the arc's right
    # end: the head it lands on, the barline it crosses, the staff end it runs to); the
    # decoder averages the two links' logits
    "tie_end": ("head", "arc", 2),
}
REL_ID = {r: k for k, r in enumerate(REL)}
REST_VALUES = [None, 0, 1, 2, 4, 8, 16, 32, 64]


def _box_gap(a, b):
    dx = max(0, max(a["x0"], b["x0"]) - min(a["x1"], b["x1"]))
    dy = max(0, max(a["y0"], b["y0"]) - min(a["y1"], b["y1"]))
    return dx, dy


def stem_heads(s, nds):
    """heads at a stem: beside it (centre within half a head + 0.7 spaces) and level with its
    span (+-0.8 spaces)."""
    return [h for h in nds if h["kind"] == "head"
            and abs(h["cx"] - s["cx"]) <= (h["x1"] - h["x0"]) / 2 + 0.7 * PX_SP
            and s["y0"] - 0.8 * PX_SP <= h["cy"] <= s["y1"] + 0.8 * PX_SP]


def stem_inner_tip(s, nds):
    """the crop centre for a stem's beam count: one space in from its far end (the end away
    from its heads; without heads its centre)."""
    hs = stem_heads(s, nds)
    if not hs:
        return s["cx"], s["cy"]
    hy = float(np.mean([h["cy"] for h in hs]))
    if abs(hy - s["y1"]) < abs(hy - s["y0"]):
        return s["cx"], s["y0"] + PX_SP          # heads at the bottom: the tip is the top
    return s["cx"], s["y1"] - PX_SP


def stem_tips(s, heads_near):
    """the far end of a stem (the end away from its heads): (x, y)."""
    if heads_near:
        hy = np.mean([h["cy"] for h in heads_near])
        far = s["y0"] if abs(hy - s["y1"]) < abs(hy - s["y0"]) else s["y1"]
    else:
        far = s["y0"] if s["cy"] < CENTRE else s["y1"]
    return s["cx"], float(far)


def candidates(nds):
    """candidate pairs per relation: [(rel, a index, b index or -1)].  Radii (spaces):
    head-stem: stem within 0.9 of the head's left/right edge, its span within 1.2 of the head's
    centre row; stem-beam / stem-flag: beam / flag within 1.5 of the stem's span; head-acc: acc
    right edge within 4 left of the head, rows within 2; head-dot: dot within 3 right, rows
    within 1.2; head-tie: arc starting within 2.5 of the head (x), rows within 3; head-head:
    centres within 2.2 (x) and 7 (y); rest-dot: dot within 3 right."""
    S = PX_SP
    by = {}
    for d in nds:
        by.setdefault(d["kind"], []).append(d)
    heads, stems = by.get("head", []), by.get("stem", [])
    out = []
    for h in heads:
        for s in stems:
            if h["x0"] - 0.9 * S <= s["cx"] <= h["x1"] + 0.9 * S and \
                    s["y0"] - 1.2 * S <= h["cy"] <= s["y1"] + 1.2 * S:
                out.append(("head_stem", h["i"], s["i"]))
    for s in stems:
        for kind, rel in (("beam", "stem_beam"), ("flag", "stem_flag")):
            for b in by.get(kind, []):
                if b["x0"] - 1.0 * S <= s["cx"] <= b["x1"] + 1.0 * S and \
                        b["y0"] - 1.5 * S <= s["y1"] and s["y0"] <= b["y1"] + 1.5 * S:
                    out.append((rel, s["i"], b["i"]))
    for h in heads:
        # key-signature classes too: the detector calls an accidental right after the key
        # signature (a staff's first note) a key accidental at times; the link decides
        for a in by.get("acc", []) + by.get("key", []):
            if h["x0"] - 4 * S <= a["x1"] <= h["x0"] + 0.5 * S and abs(a["cy"] - h["cy"]) <= 2 * S:
                out.append(("head_acc", h["i"], a["i"]))
        for d in by.get("dot", []):
            if h["x1"] - 0.2 * S <= d["cx"] <= h["x1"] + 3 * S and abs(d["cy"] - h["cy"]) <= 1.2 * S:
                out.append(("head_dot", h["i"], d["i"]))
        for c in by.get("arc", []):
            if h["cx"] - 0.5 * S <= c["lx"] <= h["x1"] + 2.5 * S and \
                    abs(c["ly"] - h["cy"]) <= 2.5 * S and c["x1"] > h["x1"]:
                out.append(("head_tie", h["i"], c["i"]))
                out.append(("tie_end", h["i"], c["i"]))
    for k, h in enumerate(heads):
        for g in heads[k + 1:]:
            if abs(g["cx"] - h["cx"]) <= 2.2 * S and abs(g["cy"] - h["cy"]) <= 7 * S:
                a, b = (h, g) if (h["cx"], h["cy"]) <= (g["cx"], g["cy"]) else (g, h)
                out.append(("head_head", a["i"], b["i"]))
    for r in by.get("rest", []):
        out.append(("rest_val", r["i"], -1))
        for d in by.get("dot", []):
            if r["x1"] - 0.2 * S <= d["cx"] <= r["x1"] + 3 * S and abs(d["cy"] - r["cy"]) <= 2 * S:
                out.append(("rest_dot", r["i"], d["i"]))
    for h in heads:
        out.append(("head_kind", h["i"], -1))
        out.append(("head_t3", h["i"], -1))
    for s in by.get("script", []):
        out.append(("script_ferm", s["i"], -1))
    for s in stems:
        out.append(("stem_nbeam", s["i"], -1))
    out.sort(key=lambda t: (REL_ID[t[0]], t[1], t[2]))
    return out


# ---- model input ----
CROP = 40                     # 5 spaces
N_CH = 9
CH_GROUPS = [None, (2,), (16,), (3,), (13, 14), (5, 4, 29, 30, 31, 6, 7, 11, 9),
             (12, 15, 17, 26, 27, 28)]
N_GEO = 32


def channel_stack(maps, grey):
    """[7, H, W] uint8: ink, filled heads, hollow heads, stems, beams+flags, symbols (rests,
    accidentals, dots, scripts, text, dynamics), lines (arcs, ledgers, barlines)."""
    out = np.empty((7,) + maps.shape[1:], np.uint8)
    out[0] = 255 - grey
    for k, cs in enumerate(CH_GROUPS[1:], 1):
        out[k] = maps[list(cs)].astype(np.int32).sum(0).clip(0, 255)
    return out


def pair_centre(rel, a, b, nds):
    """the crop centre of a pair: stem-beam/flag at the stem's far end, head-tie at the head's
    right edge, else the midpoint of the two centres (one node: its centre)."""
    if rel == "stem_nbeam":
        return stem_inner_tip(a, nds)
    if b is None:
        return a["cx"], a["cy"]
    if rel in ("stem_beam", "stem_flag"):
        # the beam's / flag's end nearest the stem's span
        far = a["y0"] if abs(b["cy"] - a["y0"]) < abs(b["cy"] - a["y1"]) else a["y1"]
        return a["cx"], float(far)
    if rel == "head_tie":
        return (a["x1"] + b["x0"]) / 2 + 0.5 * PX_SP, (a["cy"] + b["cy"]) / 2
    if rel == "tie_end":
        return b["rx"], b["ry"]
    return (a["cx"] + b["cx"]) / 2, (a["cy"] + b["cy"]) / 2


def _paste_mask(d, cx, cy, out):
    ys, xs = d["pix"]
    yy = ys.astype(np.int32) - int(round(cy)) + CROP // 2
    xx = xs.astype(np.int32) - int(round(cx)) + CROP // 2
    ok = (yy >= 0) & (yy < CROP) & (xx >= 0) & (xx < CROP)
    out[yy[ok], xx[ok]] = 255


def crop(stack, rel, a, b, nds):
    """model input of a pair (b None: a node) -> (uint8 [N_CH, CROP, CROP], float32 [N_GEO])."""
    cx, cy = pair_centre(rel, a, b, nds)
    H, W = stack.shape[1:]
    x0, y0 = int(round(cx)) - CROP // 2, int(round(cy)) - CROP // 2
    img = np.zeros((N_CH, CROP, CROP), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + CROP), min(H, y0 + CROP)
    if sx1 > sx0 and sy1 > sy0:
        img[:7, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = stack[:, sy0:sy1, sx0:sx1]
    if rel == "tie_end":
        # node A's mask: the head the arc lands on (often outside the crop: then empty)
        t = tie_head(a, b, nds)
        if t is not None:
            _paste_mask(t, cx, cy, img[7])
    else:
        _paste_mask(a, cx, cy, img[7])
    if b is not None:
        _paste_mask(b, cx, cy, img[8])
    g = geo(rel, a, b)
    if rel in ("head_tie", "tie_end"):
        g[20:24] = tie_target(a, b, nds)
        g[24:32] = tie_feats(a, b, nds)
    return img, g


def tie_head(h, arc, nds):
    """the head nearest the arc's right end among the staff's heads right of h (or None)."""
    tg = [g for g in nds if g["kind"] == "head" and g["cx"] > h["cx"] + PX_SP and _in_staff(g)]
    if not tg:
        return None
    return min(tg, key=lambda g: ((g["cx"] - arc["rx"]) ** 2 + (g["cy"] - arc["ry"]) ** 2, g["cx"]))


def tie_feats(h, arc, nds):
    """round 2: where the arc of a head-arc pair goes (8 numbers): the detector's tie share of
    the arc's pixels; a barline between the head and the arc's right end; the nearest barline
    right of the head against the arc's right end (spaces, clipped -2..4, / 4); the arc ends
    with no head of the staff after it (runs to the staff end: an open-ended tie) ; the staff's
    next head after h (next column) has h's position (1 / 0, -1 none); that head's left edge
    against the arc's right end (spaces, clipped +-5, / 5); the head columns strictly under the
    arc (clipped 4, / 4: a tie spans none, a slur mostly some); the arc's sag (mean row against
    its ends' mean row, spaces: > 0 below)."""
    S = PX_SP
    out = np.zeros(8, np.float32)
    out[0] = arc.get("tie_share", 0.0)
    bls = sorted(d["cx"] for d in nds if d["kind"] == "bar" and d["y1"] - d["y0"] >= 2 * S
                 and d["cx"] > h["x1"])
    out[1] = 1.0 if any(x < arc["rx"] for x in bls) else 0.0
    out[2] = max(-2.0, min(4.0, (bls[0] - arc["rx"]) / S)) / 4 if bls else 1.0
    later = [g for g in nds if g["kind"] == "head" and _in_staff(g) and g["cx"] > h["cx"] + 0.6 * S]
    out[3] = 0.0 if any(g["cx"] > arc["rx"] - 0.5 * S for g in later) else 1.0
    if later:
        x_n = min(g["cx"] for g in later)
        col = [g for g in later if g["cx"] <= x_n + 0.6 * S]
        nxt = min(col, key=lambda g: (abs(g["pos"] - h["pos"]), g["cy"]))
        out[4] = 1.0 if nxt["pos"] == h["pos"] else 0.0
        out[5] = max(-5.0, min(5.0, (nxt["x0"] - arc["rx"]) / S)) / 5
        under = sorted(g["cx"] for g in later if g["cx"] < arc["rx"] - 1.0 * S)
        ncol, last = 0, None
        for x in under:
            if last is None or x - last > 0.6 * S:
                ncol += 1
            last = x
        out[6] = min(ncol, 4) / 4
    else:
        out[4] = -1.0
        out[5] = 1.0
    ys = arc["pix"][0].astype(np.float32)
    out[7] = max(-3.0, min(3.0, (float(ys.mean()) - (arc["ly"] + arc["ry"]) / 2) / S))
    return out


def tie_target(h, arc, nds):
    """the head where an arc from head h ends (round 3): [same position (1/0), position step
    (target - h) / 4 clipped to +-1, distance of the arc's right end to that head in spaces
    (clipped 10) / 10, no head found (1/0)].  The pair crop shows the arc's start only; a tie
    joins two heads of one position, a slur mostly not."""
    S = PX_SP
    tg = [g for g in nds if g["kind"] == "head" and g["cx"] > h["cx"] + S and _in_staff(g)]
    if not tg:
        return np.array([0.0, 0.0, 1.0, 1.0], np.float32)
    t = min(tg, key=lambda g: ((g["cx"] - arc["rx"]) ** 2 + (g["cy"] - arc["ry"]) ** 2, g["cx"]))
    d = float(np.hypot(t["cx"] - arc["rx"], t["cy"] - arc["ry"])) / S
    return np.array([1.0 if t["pos"] == h["pos"] else 0.0, max(-1.0, min(1.0, (t["pos"] - h["pos"]) / 4)),
                     min(d, 10.0) / 10, 0.0], np.float32)


def geo(rel, a, b):
    S = PX_SP
    g = np.zeros(N_GEO, np.float32)
    g[0] = (a["x1"] - a["x0"] + 1) / S
    g[1] = (a["y1"] - a["y0"] + 1) / S
    g[2] = a["area"] / (S * S)
    g[3] = (a["cy"] - CENTRE) / S
    g[4] = a["conf"]
    g[5] = 1.0 if a.get("sub") == "hollow" else 0.0
    g[6] = a.get("split", 1) - 1
    if b is not None:
        g[7] = (b["cx"] - a["cx"]) / S
        g[8] = (b["cy"] - a["cy"]) / S
        g[9] = (b["x1"] - b["x0"] + 1) / S
        g[10] = (b["y1"] - b["y0"] + 1) / S
        g[11] = b["area"] / (S * S)
        g[12] = (b["cy"] - CENTRE) / S
        g[13] = b["conf"]
        dx, dy = _box_gap(a, b)
        g[14] = dx / S
        g[15] = dy / S
        g[16] = (b["x0"] - a["x1"]) / S
        g[17] = (b["y0"] - a["y1"]) / S
        g[18] = (b["x1"] - a["x0"]) / S
        g[19] = (b["y1"] - a["y0"]) / S
        if b["kind"] == "arc":          # the arc's two ends against the first node's centre
            g[16] = (b["lx"] - a["cx"]) / S
            g[17] = (b["ly"] - a["cy"]) / S
            g[18] = (b["rx"] - a["cx"]) / S
            g[19] = (b["ry"] - a["cy"]) / S
    return g


def beam_lines(s, b):
    """number of beam lines of beam node b in the column of stem s (runs of its pixels in the
    columns of the stem +-1, beam line thickness about half a space)."""
    ys, xs = b["pix"]
    m = np.abs(xs.astype(np.int32) - int(round(s["cx"]))) <= 1
    if not m.any():
        # the stem ends beside the beam: its nearest columns
        x = int(xs[np.argmin(np.abs(xs.astype(np.int32) - int(round(s["cx"]))))])
        m = xs == x
    col = np.zeros(128 + 2, np.int8)
    col[ys[m].astype(np.int32) + 1] = 1
    runs = int((np.diff(col) == 1).sum())
    thick = int(col.sum())
    return max(runs, int(round(thick / (0.55 * PX_SP))) if runs == 1 else runs)
