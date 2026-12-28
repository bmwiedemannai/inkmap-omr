#!/usr/bin/env python3
"""Breve check of homr's whole notes against the ink (strand wrongbars2, 28 Dec 2026; work/wrongbars2/REPORT.md).

A breve is printed as a whole-note head between short upright strokes (one or two on each side), or, in
19th-century prints, as a square body between two strokes.  homr has no breve: it writes a whole note, and
readers that never learned the sign confirm it.  In a bar without a time signature nothing else shows the
lost length.  The strokes do (+breve): a dark upright run on each side of the head the detector marks there, equally
far from its middle, equally high (same top, same bottom) and short (a barline or a stem goes on).  An
accidental or a barline beside a whole note has no such partner on the other side.  The square breve has no
head in the detector's map: +breve does not look at it.

+breve2 (strand squarebreve, 28 Dec 2026; work/squarebreve/REPORT.md) needs no head in the map: body() looks at
homr's place of the note for a body, square or round, between two strokes that touch it and stand out over it.
It sees the square breve, and the round one whose strokes the detector took into the head (Ricordi)."""
from fractions import Fraction

import numpy as np

SS = 16                  # samples per staff space of the window
HX, HY = 3.0, 3.0        # half width / height of the window (staff spaces)
DARK = 0.25              # a stroke is darker than the median of its row by this share of the contrast
LINE = 0.35              # a row whose median contrast is above this is a staff or ledger line: it shows nothing
SHEARS = (-0.12, -0.06, 0.0, 0.06, 0.12)   # leaning strokes of a photo (dx per dy)
TILTS = (0.0, -0.02, 0.02, -0.04, 0.04, -0.06, 0.06)   # rise of the staff lines (dy per dx)
MIN_LEN = 0.7            # the shortest run kept (staff spaces)
HEADS = (2, 16)          # the detector's head classes
HEAD_MIN = 0.25          # sp²: the smallest head component looked at
HEAD_DX, HEAD_DY = 1.0, 0.5   # homr's place of the note against the component (x of its middle, y of its edge)
SYM = 0.2                # the two strokes stand equally far from the head's middle up to this
SAME = 0.25              # ... with their tops, and their bottoms, equally high up to this
LENGTH = 1.0             # ... and are at least this long, reaching past the head's middle both ways
REACH = 1.3              # a barline or a stem goes on: a stroke ends within this of the (chord's) head
OUT, OUT_MIN = 0.05, 0.8     # a stroke beside the head: this far inside its edge at most, and never nearer than
                             # OUT_MIN to its middle (the black sides of a heavy whole note stand at 0.7 - 0.9)
LONG_DX = 0.15           # ... under every lean: this near a longer run no stroke is taken
LONG = 0.2               # a stroke touching the head (Litolff): higher and lower than the head by this,
IN, IN_MIN = 0.25, 0.75  # ... then up to IN inside its edge
FAR = 0.6                # a stroke stands at most this far outside the head
WHOLE, BREVE = Fraction(4), Fraction(8)   # homr's durations looked at: a whole note or longer, not a breve
CHORD_DX = 1.2           # notes of one chord (staff spaces)


def window(gray, x, y, sp, hx=HX, hy=HY):
    """the contrast (0 paper .. 1 ink) around a head, SS samples per staff space; None for a blank window."""
    import cv2
    w, h = int(2 * hx * SS) + 1, int(2 * hy * SS) + 1
    s = sp / SS
    g = gray if s <= 1.5 else cv2.GaussianBlur(gray, (0, 0), 0.35 * s)
    best = None
    for t in TILTS:                     # the staff lines of a photo are not level: the tilt with the sharpest rows
        m = np.array([[s, 0, x - hx * sp], [t * s, s, y - hy * sp - t * hx * sp]], np.float32)
        im = cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        k = (float(im.mean(1).var()), -abs(t))
        if best is None or k > best[0]:
            best = (k, im)
    im = best[1]
    paper, ink = float(np.percentile(im, 75)), float(np.percentile(im, 1.5))
    if paper - ink < 25:
        return None
    return np.clip((paper - im) / (paper - ink), 0, 1)


def strokes(c, dark=DARK):
    """the upright dark runs of a window: {lean: [(dx, top, bottom)]} in staff spaces from its centre."""
    h, w = c.shape
    med = np.median(c, axis=1)
    line = med > LINE
    my, mx = (h - 1) // 2, (w - 1) // 2
    ys = np.arange(h)
    out = {}
    for sh in SHEARS:
        off = np.round(sh * (ys - my)).astype(int)
        lean = np.stack([np.roll(c[r], -off[r]) for r in ys])
        fat = np.maximum(lean, np.roll(lean, -1, 1))       # not exactly upright: the darker of two columns
        on = (fat - np.minimum(med, LINE)[:, None] > dark) | line[:, None]
        on[1:-1] |= on[:-2] & on[2:]                       # one light sample inside a stroke
        pad = np.zeros((1, w), bool)
        d = np.diff(np.concatenate([pad, on, pad]).astype(np.int8), axis=0)
        rs = []
        for u in range(w):
            a, b = np.nonzero(d[:, u] == 1)[0], np.nonzero(d[:, u] == -1)[0]
            for t, e in zip(a, b):
                if e - t >= MIN_LEN * SS:
                    rs.append((round(float(u - mx) / SS, 2), round(float(t - my) / SS, 2),
                               round(float(e - my) / SS, 2)))
        out[sh] = rs
    return out


def pair(runs, w, h, up=0.0, down=0.0):
    """the two strokes of a breve around a head w wide and h high (staff spaces; runs: strokes() of the window
    around the head's middle): [dx left, dx right, top, bottom, "beside" / "touching"] or None.
    up / down: how far the chord's outermost heads stand above / below this one."""
    hw, half, best = w / 2, max(h / 2, 0.5), None
    top0, bottom0 = -(half + REACH + up), half + REACH + down
    # a barline or a stem seen under another lean looks short: no stroke stands where any lean shows a long run
    long = [r[0] for rs in runs.values() for r in rs if r[1] < 0.25 - half and r[2] > half - 0.25
            and (r[1] < top0 or r[2] > bottom0)]
    for rs in runs.values():
        rs = [r for r in rs if not any(abs(r[0] - x) <= LONG_DX for x in long)]
        left, right = [r for r in rs if r[0] < 0], [r for r in rs if r[0] > 0]
        for a in left:
            for b in right:
                if abs(a[0] + b[0]) > SYM or abs(a[1] - b[1]) > SAME or abs(a[2] - b[2]) > SAME:
                    continue
                if min(a[2] - a[1], b[2] - b[1]) < max(LENGTH, h - 0.3):
                    continue
                top, bottom = max(a[1], b[1]), min(a[2], b[2])          # what both reach
                if top > 0.25 - half or bottom < half - 0.25:
                    continue
                if min(a[1], b[1]) < top0 or max(a[2], b[2]) > bottom0:
                    continue
                near, far = min(-a[0], b[0]), max(-a[0], b[0])
                if far > max(hw, OUT_MIN) + FAR:
                    continue
                beside = near >= max(hw - OUT, OUT_MIN)
                if not beside and not (near >= max(hw - IN, IN_MIN)
                                       and top <= -(max(h / 2, 0.5 + up) + LONG)
                                       and bottom >= max(h / 2, 0.5 + down) + LONG):
                    continue
                k = (round(abs(a[1] - b[1]) + abs(a[2] - b[2]) + abs(a[0] + b[0]), 2), a, b, beside)
                if best is None or k < best:
                    best = k
    if best is None:
        return None
    _, a, b, beside = best
    return [a[0], b[0], round((a[1] + b[1]) / 2, 2), round((a[2] + b[2]) / 2, 2), "beside" if beside else "touching"]


def head_boxes(cls, sp):
    """the head-class components of a page's class map: [(x middle, top, height, width)] in px."""
    import cv2
    n, _, st, _ = cv2.connectedComponentsWithStats(np.isin(cls, HEADS).astype(np.uint8), connectivity=8)
    return sorted((float(st[i][0] + (st[i][2] - 1) / 2), float(st[i][1]), float(st[i][3]), float(st[i][2]))
                  for i in range(1, n) if st[i][4] >= HEAD_MIN * sp * sp)


def whole_notes(bar):
    """homr's notes of a bar the check looks at: [(x, y)] page px, one entry per place."""
    return sorted({(float(n["x"]), float(n["y"])) for n in bar.get("notes", [])
                   if not n.get("rest") and n.get("x") is not None and n.get("y") is not None
                   and n.get("dur") is not None and WHOLE <= Fraction(str(n["dur"])) < BREVE})


def evidence(bar, gray, heads, sp):
    """per whole note of homr's bar: {"head": [w, h] of the head component the detector shows there (None:
    none, not looked at), "pair": pair()}; heads: head_boxes() of the page."""
    places, out = whole_notes(bar), []
    for x, y in places:
        best = None
        for cx, top, h, w in heads:
            dx, dy = abs(cx - x) / sp, max(top - y, y - (top + h - 1), 0) / sp
            if dx <= HEAD_DX and dy <= HEAD_DY and (best is None or (dx + dy, cx, top) < best[0]):
                best = ((dx + dy, cx, top), h, w)
        if best is None:
            out.append({"head": None, "pair": None})
            continue
        (_, cx, top), h, w = best
        c = window(gray, cx, top + (h - 1) / 2, sp)
        chord = [q for p, q in places if abs(p - x) <= CHORD_DX * sp]
        out.append({"head": [round(w / sp, 2), round(h / sp, 2)],
                    "pair": None if c is None else pair(strokes(c), w / sp, h / sp, (y - min(chord)) / sp,
                                                        (max(chord) - y) / sp)})
    return out


def verdict(ev):
    """evidence() -> False: a breve's strokes stand at a note homr reads as a whole note; True: none do;
    None: no whole note with a head to look at."""
    if any(e["pair"] for e in ev):
        return False
    return True if any(e["head"] for e in ev) else None


# ---- +breve2: a body between two strokes, from the ink alone
BODY_DARK = 0.3              # a dark sample, as DARK
BODY_W = (1.45, 2.5)         # the strokes stand this far apart (staff spaces)
BODY_L = (1.4, 2.3)          # ... and are this long, without the staff lines at their ends; a chord adds its height
BODY_DX = 1.0                # their middle is this near homr's place, and they pass within
BODY_DY = 0.5                # ... this of its height
EAR = (0.06, 0.5, 0.35)      # so far they stand out over the body, above and below; at most the last where a staff
                             # line hides the other end (the ends of two ties at a whole note stand 0.4 off)
EAR_ROW = 0.35               # a row between the strokes with less ink than this is outside the body
FLANK = 0.3                  # at most this share of ink right outside each stroke (an accidental, a word)
JOIN = 2                     # samples of ink in every column beside the strokes: the body touches them
SUPPORT = 2                  # pairs of columns that must show the breve


def body(c, span=0.0):
    """the body between two strokes near the middle of a window (window() around homr's place of a note):
    [dx left, dx right, top, bottom] of the strokes in staff spaces, or None.  span: height of homr's chord of
    whole notes (their strokes may join)."""
    h, w = c.shape
    med = np.median(c, axis=1)
    line = med > LINE                                       # staff and ledger lines show nothing
    my, mx = (h - 1) // 2, (w - 1) // 2
    ys, found = np.arange(h), []
    at = lambda u: int(round(u * SS)) + mx                  # noqa: E731
    for sh in SHEARS:
        off = np.round(sh * (ys - my)).astype(int)
        lean = np.stack([np.roll(c[r], -off[r]) for r in ys])
        base = np.minimum(med, LINE)[:, None]
        ink = lean - base > BODY_DARK
        fat = (np.maximum(lean, np.roll(lean, -1, 1)) - base > BODY_DARK) & ~line[:, None]
        on = fat | line[:, None]
        on[1:-1] |= on[:-2] & on[2:]
        pad = np.zeros((1, w), bool)
        d = np.diff(np.concatenate([pad, on, pad]).astype(np.int8), axis=0)
        rs = []                                             # (dx, first dark row, last + 1), line rows cut off
        for u in range(w):
            for t, e in zip(np.nonzero(d[:, u] == 1)[0], np.nonzero(d[:, u] == -1)[0]):
                k = np.nonzero(fat[t:e, u])[0]
                if len(k) and BODY_L[0] * SS <= k[-1] - k[0] + 1 <= (BODY_L[1] + span) * SS:
                    rs.append(((u - mx) / SS, int(t + k[0]), int(t + k[-1] + 1)))
        for a in rs:
            for b in rs:
                wd = b[0] - a[0]
                if not BODY_W[0] <= wd <= BODY_W[1] or abs(a[0] + b[0]) / 2 > BODY_DX:
                    continue
                if abs(a[1] - b[1]) > SAME * SS or abs(a[2] - b[2]) > SAME * SS:
                    continue
                r0, r1 = max(a[1], b[1]), min(a[2], b[2])
                if r1 - r0 < BODY_L[0] * SS or r0 - my > BODY_DY * SS or r1 - my < -BODY_DY * SS:
                    continue
                if _ears(ink, line, r0, r1, at(a[0] + 0.15 * wd), at(b[0] - 0.15 * wd)) and \
                        _sides(ink, line, r0, r1, a[0], b[0], at):
                    found.append((abs(a[1] - b[1]) + abs(a[2] - b[2]), a[0], b[0], r0, r1))
    if len(found) < SUPPORT:
        return None
    _, x0, x1, r0, r1 = min(found)
    return [round(float(v), 2) for v in (x0, x1, (r0 - my) / SS, (r1 - my) / SS)]


def _ears(ink, line, r0, r1, x0, x1):
    """the strokes (rows r0 .. r1 - 1) stand out over what is between them (columns x0 .. x1) at both ends; at one
    end a staff line may hide it."""
    h = len(line)
    full = ink[:, x0:x1 + 1].mean(1) >= EAR_ROW
    rows = [r for r in range(r0, r1) if not line[r]]
    ears = []
    for rs, beyond in ((rows, range(r0 - 1, r0 - 4, -1)), (rows[::-1], range(r1, r1 + 3))):
        n = next((i for i, r in enumerate(rs) if full[r]), None)
        if n is None:
            return False                                    # nothing between the strokes
        if n and not EAR[0] <= n / SS <= EAR[1]:
            return False
        if not n and not any(0 <= r < h and line[r] for r in beyond):
            return False                                    # the body ends no lower than the strokes: a chord's side
        if n:
            ears.append(n / SS)
    return len(ears) == 2 or len(ears) == 1 and ears[0] <= EAR[2]


def _sides(ink, line, r0, r1, a, b, at):
    """the body touches both strokes, and right outside them the paper is free."""
    w, wd = ink.shape[1], b - a
    rows = [r for r in range(r0, r1) if not line[r]]
    for u, s in ((a, -1), (b, 1)):
        x = [v for v in (at(u + s * 0.3), at(u + s * 0.4)) if 0 <= v < w]
        if x and ink[np.ix_(rows, x)].mean() > FLANK:
            return False
    cut = 0.15 * (r1 - r0)
    mid = [r for r in rows if r0 + cut <= r <= r1 - cut]
    cols = [*range(at(a), at(a + 0.3 * wd) + 1), *range(at(b - 0.3 * wd), at(b) + 1)]
    return bool(mid) and int(ink[np.ix_(mid, cols)].sum(0).min()) >= JOIN


def evidence2(bar, gray, sp):
    """+breve2, per whole note of homr's bar: body() at its place."""
    places, out = whole_notes(bar), []
    for x, y in places:
        c = window(gray, x, y, sp)
        chord = [q for p, q in places if abs(p - x) <= CHORD_DX * sp]
        out.append(None if c is None else body(c, (max(chord) - min(chord)) / sp))
    return out


def verdict2(ev):
    """evidence2() -> False: a breve stands at a note homr reads as a whole note; True: none does; None: no whole note."""
    return None if not ev else not any(ev)
