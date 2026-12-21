#!/usr/bin/env python3
"""Fermata arc check of a reader reading (17 Dec 2026).

A reader fermata ("^") is kept only where the detector sees a fermata arc in its bar:
an 8-connected component of the script class (v5 class 7, coverage >= SURE) at least
ARC_W staff spaces wide, at least ARC_RATIO times as wide as high, its centre 1.5-5.5
spaces from the staff centre.  A "^" in a bar that has script ink but no such arc is
demoted to "?^" (uncertain, reason "no fermata arc in bar"); a bar without any script
ink keeps its "^" (the detector may have missed the sign: no evidence either way).

Measured (NBA held-out, mvts 1/5/12/23, subagent study work/n9/fermata/): every fermata
false positive of readers M7/M8/M9 was an upright "tr" over the dotted note of the
dotted 16th + two 64ths figure, or the word "simile" (script blobs <= 1.0 sp wide, ratio
<= 1.16); true arcs 1.75-2.9 x 0.9-1.6 sp, ratio >= 1.56.  M9 ^ 54 tp / 6 fp -> 54 / 0;
Haydn Breitkopf 17/0 -> 17/0; Peters 37/2 -> 37/1 (no scored true fermata lost).  Results
did not change for ARC_W 1.2-1.6.

Strips: reader strips (128 px high, staff centre in the middle, 8 px per staff space);
maps uint8 (C, H, W) with the v5 classes.  Bars are cut at the detector's barlines
(reader_unexplained.bar_edges); when its bar count does not fit the reading's, the whole
strip is the bar.
"""
import numpy as np

SCRIPT = 7
SURE = 128
ARC_W = 1.4
ARC_RATIO = 1.3
ZONE = (1.5, 5.5)
MIN_AREA = 0.05


def script_blobs(maps):
    """[(x centre, width sp, height sp)] of the script components in the fermata zone."""
    import cv2
    h = maps.shape[1]
    sp = h / 16
    cls = maps.argmax(0)
    sure = maps.max(0) >= SURE
    n, _, st, _ = cv2.connectedComponentsWithStats(((cls == SCRIPT) & sure).astype(np.uint8),
                                                   connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if a < MIN_AREA * sp * sp:
            continue
        cy = (y + hh / 2 - h / 2) / sp
        if not ZONE[0] <= abs(cy) <= ZONE[1]:
            continue
        out.append((x + w / 2, w / sp, hh / sp))
    return out, cls, sp


def check(tokens, maps, blobs=None):
    """tokens of one staff reading -> (tokens with "^" kept or demoted to "?^",
    [{"bar": i, "kept": bool, "why": ...}] per fermata)."""
    if "^" not in tokens:
        return list(tokens), []
    from .reader_unexplained import bar_edges
    if blobs is None:
        blobs, cls, sp = script_blobs(maps)
    else:
        cls, sp = maps.argmax(0), maps.shape[1] / 16
    width = maps.shape[2]
    nb = sum(1 for t in tokens if t == "|")
    edges = bar_edges(cls, sp)
    cuts = [0] + list(edges) if len(edges) in (nb, nb - 1) else None
    out, info, bi = [], [], 0
    for t in tokens:
        if t == "^":
            if cuts and bi < len(cuts):
                x0, x1 = cuts[bi], cuts[bi + 1] if bi + 1 < len(cuts) else width
            elif cuts:
                x0, x1 = cuts[-1], width    # events after the reading's last barline
            else:
                x0, x1 = 0, width
            inb = [b for b in blobs if x0 <= b[0] <= x1]
            arc = any(w >= ARC_W and w >= ARC_RATIO * h for _x, w, h in inb)
            if arc:
                info.append({"bar": bi, "kept": True, "why": "arc"})
            elif not inb:
                info.append({"bar": bi, "kept": True, "why": "no script ink"})
            else:
                info.append({"bar": bi, "kept": False, "why": "no fermata arc in bar",
                             "blobs": [[round(w, 2), round(h, 2)] for _x, w, h in inb]})
                out.append("?^")
                continue
        if t == "|":
            bi += 1
        out.append(t)
    return out, info
