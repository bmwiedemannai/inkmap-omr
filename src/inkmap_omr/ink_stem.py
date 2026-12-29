#!/usr/bin/env python3
"""Stem check of homr's half notes against the ink (strand sharederr, 29 Dec 2026; work/sharederr/REPORT.md).

A half note has a stem, a whole note has none.  In old engravings the two heads look alike, homr then writes a
half note for a whole one, and the readers confirm it; where the whole part has such notes its usual bar is as short.
+hstem looks at homr's place of every half note (dotted ones too), above and below the head, for an upright line.
A thin stem may be broken: what counts is the share of its rows that show ink.  Faint stems of grey scans still get
lost, so the ink alone is not enough: with the note's value doubled, homr's bar must have the length of another staff
of the system."""
from fractions import Fraction

import numpy as np

from .ink_breve import LINE, SS, window

HX, HY = 2.0, 3.5        # half width / height of the window (staff spaces)
DX = 1.2                 # a stem stands at most this far from homr's place of the note
FROM, TO = 0.8, 2.6      # ... and is looked for this far above and below it
DARK = 0.2               # a stem is darker than the median of its row by this share of the contrast
SHEARS = (-0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12)   # leaning stems (dx per dy)
HEAD_W, HEAD_DX = 1.3, 0.8   # a head is about this wide, its middle this near homr's place of the note
HEAD_DARK = 0.3          # its ink over the median of the row
SHARE = 0.5              # fewer rows with ink than this: no stem
HEAD = 0.3               # less ink than this at homr's place: no head there, homr's place is off: no opinion
OTHERS = 3               # so many other staffs with homr's length confirm it
HALF, WHOLE = Fraction(2), Fraction(4)


def stem(c):
    """the largest share of inked rows of an upright line above or below the middle of a window, rows of staff
    lines left out: 0 .. 1; None where the staff lines leave too little to see."""
    h, w = c.shape
    my, mx = (h - 1) // 2, (w - 1) // 2
    med = np.median(c, axis=1)
    n0, n1, best = int(FROM * SS), int(TO * SS), None
    u = np.arange(mx - int(DX * SS), mx + int(DX * SS) + 2)
    for rows in (np.arange(my - n1, my - n0 + 1), np.arange(my + n0, my + n1 + 1)):
        rows = rows[(rows >= 0) & (rows < h)]
        rows = rows[med[rows] <= LINE]
        if len(rows) < 0.5 * (n1 - n0):
            continue
        for sh in SHEARS:
            lean = c[rows[:, None], np.clip(u[None, :] + np.round(sh * (rows - my)).astype(int)[:, None], 0, w - 1)]
            ink = np.maximum(lean[:, :-1], lean[:, 1:]) - med[rows][:, None] > DARK    # the darker of two columns
            v = float(ink.mean(0).max())
            best = v if best is None else max(best, v)
    return None if best is None else round(best, 2)


def head(c):
    """how much ink a head's place near the middle of a window shows: the largest mean over a field one staff space
    high and HEAD_W wide, staff lines left out: 0 blank paper .. 1."""
    h, w = c.shape
    my, mx = (h - 1) // 2, (w - 1) // 2
    med = np.median(c, axis=1)
    k = int(HEAD_W * SS)
    x0 = mx - int(HEAD_DX * SS) - k // 2
    ink = (c - med[:, None] > HEAD_DARK).astype(float)
    best = 0.0
    for dy in range(-SS // 2, SS // 2 + 1, 2):
        rows = np.arange(my + dy - SS // 2, my + dy + SS // 2 + 1)
        rows = rows[med[rows] <= LINE]
        if len(rows) < SS // 2:
            continue
        s = np.concatenate([[0.0], np.cumsum(ink[rows].mean(0))])
        a = np.arange(max(0, x0), min(w - k, mx + int(HEAD_DX * SS) - k // 2) + 1)
        best = max(best, float(((s[a + k] - s[a]) / k).max()))
    return round(best, 2)


def half_notes(bar):
    """homr's half notes of a bar (dotted ones too): [(onset, duration, x, y)], strings and page px."""
    return sorted({(str(n.get("onset")), str(n["dur"]), float(n["x"]), float(n["y"])) for n in bar.get("notes", [])
                   if not n.get("rest") and n.get("x") is not None and n.get("y") is not None
                   and n.get("dur") is not None and HALF <= Fraction(str(n["dur"])) < WHOLE})


def evidence(bar, gray, sp):
    """per half note of homr's bar: [onset, duration, stem(), head()] at its place (a blank window: left out)."""
    out = []
    for on, dur, x, y in half_notes(bar):
        c = window(gray, x, y, sp, HX, HY)
        if c is not None:
            out.append([on, dur, stem(c), head(c)])
    return out


def verdict(ev, q, others):
    """evidence(), homr's length of the bar and {length: staffs} of the same bar in the system's other staffs ->
    False: a head without a stem stands where homr reads a half note, and with its value doubled the bar has the length
    of another staff; True: no such note, or homr's bar has the length of most others (OTHERS or more staffs); None: no
    half note with a head at its place, or no other staff to compare with."""
    seen = [e for e in ev or () if e[2] is not None and e[3] >= HEAD]
    n = sum(others.values())
    if not seen or not n:
        return None
    if others.get(q, 0) >= OTHERS and 2 * others[q] > n:
        return True
    sums = {q}
    for _on, dur in sorted({(e[0], e[1]) for e in seen if e[2] < SHARE}):      # a chord counts once
        sums |= {x + Fraction(dur) for x in sums}
    return not any(others.get(x) for x in sums - {q})
