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

# +dots2 (round 6, 27 Dec 2026; work/round6/REPORT.md): the same check with a wider second-dot window
# and a guard.  The detector marks a second dot 1.6 sp behind the first (Escudier's Verdi p. 35), X2
# above does not reach it.  On the verified bars of the training prints outside the gate pages (65,798
# bars of 15 prints; detector heads and dots of the reader strips) the second dot of a double-dotted
# note lies within 1.0 sp of the first at 162 of 235 (69 %), within 2.0 sp at 232 (99 %): X2_2 = 2.0;
# the second dot may then lie up to X1_2 + X2_2 right of the head.
# The first-dot window stays at 4.0: 97.8 % of 8,058 first dots lie within it and 99.8 % within 5.5, but
# reads of 294 non-gate pages of the training prints (4,012 accepted bars with a verified word) show
# what a wider one reaches: with 4.5 / 5.0 / 5.5 the check opens 23 / 27 / 39 right bars instead of 20
# and no further wrong one - the ink there stands behind the last note of the bar, at or beyond the
# barline.  (5.5 was the first frozen value; gated, it opened 36 right bars where 4.0 opens 16.)  The
# barlines right of a note are kept in the evidence ("bl") for a later bar-end limit.
# The balance: homr's places of the notes are not always the heads' (two voices, a crowded bar), and then
# the dot homr read for one note is seen beside its neighbour: one chord with a dot too many, one with a
# dot too few.  "missed" needs more surplus dots in the bar than dots homr read and the check did not
# see.  On the 294 training pages this halves the right bars the check opens (20 -> 10) and keeps the
# wrong one.
# The guard: a wider window also reaches ink that is not the note's.  The detector marks parts of an
# old-style quarter rest as hollow head + stem + dot.  A dot is not counted for a note when head-class
# ink (classes 2 / 16, a component of >= GUARD_MIN sp²) at which no note of homr's page stands
# ("foreign": no placed note within NEAR sp in x and y) lies between the note and the dot or up to
# GUARD_DX right of the dot, within GUARD_DY of the dot's height: such a dot belongs to that other
# symbol, or is a part of it.
HEADS = (2, 16)
X1_2, X2_2 = X1, 2.0
WIDE2 = (0.2, 8.0, 1.6)
HEAD_KEEP = 0.12       # sp²: the smallest head-class component kept as evidence
GUARD_MIN = 0.2        # sp²: the smallest foreign head component that takes a dot from a note
NEAR = 0.9             # sp: a head component this near a placed note of homr's (x and y) is that note
GUARD_DX, GUARD_DY = 1.0, 1.2
BARLINE = (26, 27, 28)  # barline, barline_double, barline_repeat
BAR_DY, BAR_MIN = 1.5, 0.5   # a barline column: this share of the rows within BAR_DY of the note's height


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


def head_blobs(cls, sp):
    """the head-class components (filled or hollow) of a page's class map: [(x, y, area in sp²)]."""
    import cv2
    n, _, st, cen = cv2.connectedComponentsWithStats(np.isin(cls, HEADS).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = st[i][4] / (sp * sp)
        if a >= HEAD_KEEP:
            out.append((float(cen[i][0]), float(cen[i][1]), float(a)))
    out.sort()
    return out


def foreign_heads(heads, bars, sp):
    """the head components at which no note of homr's page stands (bars: the page's bars; rests and
    notes without a place left out), sorted by x."""
    pts = sorted((float(n["x"]), float(n["y"])) for b in bars for n in b.get("notes", [])
                 if not n.get("rest") and n.get("x") is not None and n.get("y") is not None)
    xs = np.array([p[0] for p in pts]) if pts else np.zeros(0)
    out = []
    for h in heads:
        lo, hi = np.searchsorted(xs, h[0] - NEAR * sp), np.searchsorted(xs, h[0] + NEAR * sp, "right")
        if not any(abs(p[1] - h[1]) <= NEAR * sp for p in pts[lo:hi]):
            out.append(h)
    return out


def barlines_right(mask, x, y, sp, x1):
    """the barlines right of a place (mask: the page's pixels of the BARLINE classes; x, y page px):
    [dx in staff spaces] of the column runs with barline ink in at least BAR_MIN of the rows within
    BAR_DY of y, from 0.2 to x1 staff spaces right of x."""
    h, w = mask.shape
    r0, r1 = max(0, int(round(y - BAR_DY * sp))), min(h, int(round(y + BAR_DY * sp)) + 1)
    c0, c1 = max(0, int(round(x + 0.2 * sp))), min(w, int(round(x + x1 * sp)) + 1)
    if r1 <= r0 or c1 <= c0:
        return []
    col = list(mask[r0:r1, c0:c1].mean(0) >= BAR_MIN) + [False]
    out, start = [], None
    for i, v in enumerate(col):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append(round(((start + i - 1) / 2 + c0 - x) / sp, 2))
            start = None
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


def evidence(bar, blobs, sp, wide=WIDE, foreign=None, barmask=None):
    """per note of homr's bar with a place (rests left out): {"x", "d": homr's dots, "nx": the
    distance to homr's next note further right (None: the last note of the bar),
    "ev": [[dx, dy, area]] the dot components in the wide window}, all in staff spaces.
    foreign (+dots2: foreign_heads() of the page): also "fh": [[dx, dy, area]], the foreign head
    components right of the note as far as the window and GUARD_DX reach.
    barmask (np.isin(cls, BARLINE)): also "bl": barlines_right() of the note, as far."""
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
        lo, hi = np.searchsorted(xs, x + wide[0] * sp), np.searchsorted(xs, x + wide[1] * sp)
        ev = [[round((b[0] - x) / sp, 2), round((b[1] - y) / sp, 2), round(b[2], 3)]
              for b in blobs[lo:hi] if abs(b[1] - y) <= wide[2] * sp]
        nxt = [p for p in places if p > x + CHORD_DX * sp]
        out.append({"x": round(x / sp, 2), "d": homr_dots(n["dur"]), "ev": ev,
                    "nx": round((nxt[0] - x) / sp, 2) if nxt else None})
        if foreign is not None:
            out[-1]["fh"] = [[round((h[0] - x) / sp, 2), round((h[1] - y) / sp, 2), round(h[2], 3)]
                             for h in foreign
                             if wide[0] * sp <= h[0] - x <= (wide[1] + GUARD_DX) * sp
                             and abs(h[1] - y) <= (wide[2] + GUARD_DY) * sp]
        if barmask is not None:
            out[-1]["bl"] = barlines_right(barmask, x, y, sp, wide[1] + GUARD_DX)
    return out


def guarded(e, fh, gmin=GUARD_MIN):
    """+dots2: the dot e = [dx, dy, area] of a note is another symbol's: a foreign head component
    (fh: evidence()'s list) stands between the note and the dot or just behind the dot, at its height."""
    return any(f[2] >= gmin and f[0] <= e[0] + GUARD_DX and abs(f[1] - e[1]) <= GUARD_DY for f in fh)


def seen_dots(ev, nx=None, x0=X0, x1=X1, dy=DY, amin=MIN_AREA, amax=MAX_AREA, x2=X2, nxt=NEXT, fh=None,
              far2=False):
    """dots of one note in the strict window: 0, 1, or 2 (a second dot within x2 right of the
    first, in the same row).  nx: the distance to homr's next symbol; the window ends nxt
    before it.  fh (+dots2): the note's foreign heads; a dot they take (guarded) is not counted.
    far2 (+dots2): the second dot may lie beyond x1 (the first dot not)."""
    hi = x1 if nx is None else min(x1, nx - nxt)
    hi2 = hi if not far2 else x1 + x2 if nx is None else min(x1 + x2, nx - nxt)
    c = sorted(e for e in ev if x0 <= e[0] <= hi2 and abs(e[1]) <= dy and amin <= e[2] <= amax
               and not (fh and guarded(e, fh)))
    if not c or c[0][0] > hi:
        return 0
    first = c[0]
    second = any(0.3 <= e[0] - first[0] <= x2 and abs(e[1] - first[1]) <= 0.35 for e in c[1:])
    return 2 if second else 1


KW2 = {"x1": X1_2, "x2": X2_2, "far2": True}     # +dots2's windows (seen_dots)
VERDICT2 = dict(KW2, guard=True, balance=True)   # +dots2: verdict(ev, **VERDICT2)


FAR_X, FAR_DY = 8.0, 0.6   # +fdot: a first dot up to FAR_X behind the head, in its space or (a head on a line) the next one


def far_dots(notes):
    """+fdot (strand wrongbars2, 28 Dec 2026): the first dots beyond +dots2's window at notes homr reads without a
    dot: [[x of the note, dx, dy, area]] in staff spaces, from evidence(..., wide=WIDE2, foreign=, barmask=).
    The dot stands X1 to FAR_X behind the head, before the next barline and homr's next note, in the head's own
    space or the one next to its line (FAR_DY), it is no other symbol's (guarded) and no nearer dot is seen at the note's chord."""
    out = []
    for n in notes:
        near = [m for m in notes if abs(m["x"] - n["x"]) <= CHORD_DX]
        if any(m["d"] or seen_dots(m["ev"], m["nx"], fh=m.get("fh"), **KW2) for m in near):
            continue
        hi = FAR_X if n["nx"] is None else min(FAR_X, n["nx"] - NEXT)
        if n.get("bl"):
            hi = min(hi, min(n["bl"]))
        c = [e for e in n["ev"] if X1 < e[0] <= hi and abs(e[1]) <= FAR_DY and MIN_AREA <= e[2] <= MAX_AREA
             and not guarded(e, n.get("fh") or [])]
        if c:
            out.append([n["x"]] + min(c))
    return out


def verdict(notes, guard=False, balance=False, **kw):
    """evidence() of a bar -> (ok, kinds): ok None without a note, True when every chord shows the
    dots homr read, else False with kinds = sorted subset of {"missed", "extra"}.
    guard (+dots2): with the notes' foreign heads ("fh").  balance (+dots2): "missed" only when the
    bar's chords show more dots too many than dots too few."""
    if not notes:
        return None, []
    groups = []
    for n in sorted(notes, key=lambda n: n["x"]):
        if groups and n["x"] - groups[-1][-1]["x"] <= CHORD_DX:
            groups[-1].append(n)
        else:
            groups.append([n])
    kinds = set()
    more = less = 0
    for g in groups:
        d = max(n["d"] for n in g)
        s = max(seen_dots(n["ev"], n.get("nx"), fh=n.get("fh") if guard else None, **kw) for n in g)
        if s > d:
            kinds.add("missed")
            more += s - d
        elif s < d:
            kinds.add("extra")
            less += d - s
    if balance and more <= less:
        kinds.discard("missed")
    return not kinds, sorted(kinds)
