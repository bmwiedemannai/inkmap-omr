#!/usr/bin/env python3
"""Notehead count check of a reader staff (17 Dec 2026).

Per bar of the reading: the number of note heads the detector shows in the bar (connected
components of the filled and hollow head classes, v5 classes 2 and 16, coverage >= SURE,
area >= MIN_AREA sp²; a component wider than 1.3 spaces counts as round(width / 1.3)
heads side by side) against the heads of the reading's bar (chord notes included, grace
notes not).  Bars are cut at the detector's barlines (reader_unexplained.bar_edges); when
its bar count does not fit the reading's, the staff has no count (None).

Measured on the NBA held-out staves (heldout2, reader M9, bars with a label): a mismatch
flags 56 of the 57 bars whose note count M9 has wrong (a run of repeated notes one short
is M9's most frequent error there), 59 of its 126 wrong bars, and 129 of 4,583 right bars
(2.8 %); on the BWV held-out bga/sibley vocal staves it flagged 13 % of the right bars and
no wrong one.  Checked only in bars whose reading has a run of RUN_MIN+ equal notes (where
the count errors are): NBA 48 of 57 wrong-count bars at 29 of 4,583 right bars (0.6 %);
BWV held-out about 2 bars flagged.  Strips: reader strips, 128 px high, 8 px per staff space, maps uint8 (C, H, W).
"""
import numpy as np

HEADS = (2, 16)
SURE = 128
MIN_AREA = 0.3
SIDE = 1.3
RUN_MIN = 3


def ink_heads(maps):
    """[(x centre, count)] of the head components of a strip."""
    import cv2
    sp = maps.shape[1] / 16
    cls = maps.argmax(0)
    sure = maps.max(0) >= SURE
    mask = np.isin(cls, HEADS) & sure
    n, _, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        _x, _y, w, _h, a = st[i]
        if a < MIN_AREA * sp * sp:
            continue
        out.append((float(cen[i][0]), max(1, round(w / (SIDE * sp)))))
    return out, cls, sp


def head_counts(maps, n_bars):
    """detector heads per bar of a staff read with n_bars bars, or None."""
    from .reader_unexplained import bar_edges
    blobs, cls, sp = ink_heads(maps)
    edges = list(bar_edges(cls, sp))
    if len(edges) not in (n_bars, n_bars - 1):
        return None
    cuts = [0] + edges + [maps.shape[2]]
    return [sum(k for x, k in blobs if cuts[b] <= x < cuts[b + 1]) for b in range(n_bars)]


def run_length(events):
    """longest run of notes with the same heads and value in one bar's events."""
    notes = [e for e in events if e.get("kind") == "note" and not e.get("grace")]
    best = run = 1 if notes else 0
    for a, b in zip(notes, notes[1:]):
        same = (tuple(map(tuple, a.get("heads") or [])), a.get("value"), a.get("dots", 0)) == \
            (tuple(map(tuple, b.get("heads") or [])), b.get("value"), b.get("dots", 0))
        run = run + 1 if same else 1
        best = max(best, run)
    return best


def reading_heads(events):
    """heads of one bar's parsed events (reader_tokens.parse), grace notes left out."""
    return sum(len(e.get("heads") or []) for e in events
               if e.get("kind") == "note" and not e.get("grace"))
