#!/usr/bin/env python3
"""Augmentation-dot check of homr's bar against the detector's dots (strand wrongbars, 26 Dec 2026).

homr loses or adds augmentation dots (a dotted quarter read as a quarter, with a rest made longer so
that the bar still has its length; a second dot not read), and readers that share the error confirm
the bar.  The detector has a pixel class for dots (6).  Per note of homr's bar (page px x, y of the
head, as the ledger check takes them): the dot components right of the head, in the row of the head
or the space above / below it; per chord (notes within CHORD_DX staff spaces in x) the dots seen
against the dots homr's durations have (0, 1 or 2).  "missed": the detector shows more dots than
homr read; "extra": fewer.

evidence(bar, blobs, sp) keeps what was seen in a wider window (JSON-able, rounded), verdict(ev) is
a pure function of it, so that thresholds can be studied offline on a read's output.
"""
from fractions import Fraction

import numpy as np

DOT = 6
MIN_AREA = 0.13        # sp² (check.py DOT_MIN_AREA 0.09: real dots >= 0.11 sp², specks <= 0.085).  On the
                       # design half of the verified pages 0.13 sees 412 of 448 dotted notes (0.09: 414)
                       # and a dot beside 12 of 5,169 undotted ones (0.09: 14); confirm half 511 of 537
                       # (513) and 7 of 5,889 (14)
BLOB_MIN = 0.045       # sp²: the smallest component kept as evidence
MAX_AREA = 0.6         # sp²: larger "dot" components are heads or text misclassified
X0, X1 = 0.55, 4.0     # dot centre right of the head centre (sp); a second dot follows within X2.
                       # X1: Novello's Elijah sets the dot 3.5 spaces from the head; on the design half
                       # of the verified pages 4.0 sees 414 of 448 dotted notes (3.0: 407) and a dot
                       # beside 14 of 5,169 undotted ones (3.0: 11), at MIN_AREA 0.09
X2 = 1.0
NEXT = 0.6             # ... and at least this far left of homr's next note (a staccato dot above or
                       # below that head is not this note's)
DY = 0.8               # dot centre above / below the head centre (sp): its own row or the next space
CHORD_DX = 0.8
WIDE = (0.2, 6.0, 1.6)  # the evidence window kept in the output: x0, x1, |dy| (sp)


def dot_blobs(cls, sp):
    """the dot components of a page's class map: [(x centre, y centre, area in sp²)]."""
    import cv2
    n, _, st, cen = cv2.connectedComponentsWithStats((cls == DOT).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = st[i][4] / (sp * sp)
        if BLOB_MIN <= a <= 2 * MAX_AREA:
            out.append((float(cen[i][0]), float(cen[i][1]), float(a)))
    out.sort()
    return out


def homr_dots(dur):
    """augmentation dots of a duration in quarters: 3 * 2^k -> 1 (3/4, 3/2, 3, 6), 7 * 2^k -> 2,
    15 * 2^k -> 3, else 0 (a triplet value has no power of two below the line)."""
    f = Fraction(str(dur))
    if f <= 0 or f.denominator & (f.denominator - 1):
        return 0
    n = f.numerator
    while n % 2 == 0:
        n //= 2
    return {3: 1, 7: 2, 15: 3}.get(n, 0)


def evidence(bar, blobs, sp):
    """per note of homr's bar with a place (rests left out): {"x", "d": homr's dots, "nx": the
    distance to homr's next note further right (None: the last note of the bar),
    "ev": [[dx, dy, area]] the dot components in the wide window}, all in staff spaces."""
    out = []
    if not blobs:
        blobs = []
    xs = np.array([b[0] for b in blobs]) if blobs else np.zeros(0)
    # homr's next note, not its next rest: where homr lost a dot it tends to put a rest at the dot
    places = sorted(float(n["x"]) for n in bar.get("notes", [])
                    if n.get("x") is not None and not n.get("rest"))
    for n in bar.get("notes", []):
        if n.get("rest") or n.get("x") is None or n.get("y") is None or n.get("dur") is None:
            continue
        x, y = float(n["x"]), float(n["y"])
        lo, hi = np.searchsorted(xs, x + WIDE[0] * sp), np.searchsorted(xs, x + WIDE[1] * sp)
        ev = [[round((b[0] - x) / sp, 2), round((b[1] - y) / sp, 2), round(b[2], 3)]
              for b in blobs[lo:hi] if abs(b[1] - y) <= WIDE[2] * sp]
        nxt = [p for p in places if p > x + CHORD_DX * sp]
        out.append({"x": round(x / sp, 2), "d": homr_dots(n["dur"]), "ev": ev,
                    "nx": round((nxt[0] - x) / sp, 2) if nxt else None})
    return out


def seen_dots(ev, nx=None, x0=X0, x1=X1, dy=DY, amin=MIN_AREA, amax=MAX_AREA, x2=X2, nxt=NEXT):
    """dots of one note in the strict window: 0, 1, or 2 (a second dot within x2 right of the
    first, in the same row).  nx: the distance to homr's next symbol; the window ends nxt
    before it."""
    hi = x1 if nx is None else min(x1, nx - nxt)
    c = sorted(e for e in ev if x0 <= e[0] <= hi and abs(e[1]) <= dy and amin <= e[2] <= amax)
    if not c:
        return 0
    first = c[0]
    second = any(0.3 <= e[0] - first[0] <= x2 and abs(e[1] - first[1]) <= 0.35 for e in c[1:])
    return 2 if second else 1


def verdict(notes, **kw):
    """evidence() of a bar -> (ok, kinds): ok None without a note, True when every chord shows the
    dots homr read, else False with kinds = sorted subset of {"missed", "extra"}."""
    if not notes:
        return None, []
    groups = []
    for n in sorted(notes, key=lambda n: n["x"]):
        if groups and n["x"] - groups[-1][-1]["x"] <= CHORD_DX:
            groups[-1].append(n)
        else:
            groups.append([n])
    kinds = set()
    for g in groups:
        d = max(n["d"] for n in g)
        s = max(seen_dots(n["ev"], n.get("nx"), **kw) for n in g)
        if s > d:
            kinds.add("missed")
        elif s < d:
            kinds.add("extra")
    return not kinds, sorted(kinds)
