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
from fractions import Fraction

import numpy as np

from . import reader_tokens as T

HEADS = (2, 16)
SURE = 128
MIN_AREA = 0.3
SIDE = 1.3
RUN_MIN = 3
RANGE = 1.5     # head_ranges / heads_in_range: staff spaces beyond the reading's lowest / highest head


def ink_heads(maps):
    """([(x centre, count)] of the head components of a strip, its class map, its staff space)."""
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


def head_blobs(maps):
    """the head components of a strip with their heights: ([(x centre, y centre, count, y0, y1)],
    class map, staff space, bar edges, (bottom line of the staff above, top line of the staff
    below) as rows of the strip or None (reader_unexplained.neighbours))."""
    import cv2
    from .reader_unexplained import bar_edges, neighbours
    sp = maps.shape[1] / 16
    cls = maps.argmax(0)
    sure = maps.max(0) >= SURE
    mask = np.isin(cls, HEADS) & sure
    n, _, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        _x, y, w, h, a = st[i]
        if a < MIN_AREA * sp * sp:
            continue
        out.append((float(cen[i][0]), float(cen[i][1]), max(1, round(w / (SIDE * sp))),
                    int(y), int(y + h)))
    return out, cls, sp, list(bar_edges(cls, sp)), neighbours(cls, sp)


def head_counts(maps, n_bars):
    """detector heads per bar of a staff read with n_bars bars, or None."""
    from .reader_unexplained import bar_edges
    blobs, cls, sp = ink_heads(maps)
    edges = list(bar_edges(cls, sp))
    if len(edges) not in (n_bars, n_bars - 1):
        return None
    cuts = [0] + edges + [maps.shape[2]]
    return [sum(k for x, k in blobs if cuts[b] <= x < cuts[b + 1]) for b in range(n_bars)]


def head_ranges(maps, n_bars):
    """the head blobs of every bar of a staff read with n_bars bars with their heights:
    [[(y centre in strip rows, count)]] per bar, or None (as head_counts)."""
    blobs, _cls, _sp, edges, _nb = head_blobs(maps)
    if len(edges) not in (n_bars, n_bars - 1):
        return None
    cuts = [0] + edges + [maps.shape[2]]
    return [[(y, k) for x, y, k, _y0, _y1 in blobs if cuts[b] <= x < cuts[b + 1]]
            for b in range(n_bars)]


def heads_in_range(bar_blobs, events, height, margin=RANGE):
    """detector heads of one bar (head_ranges) within margin staff spaces of the lowest and the
    highest head of the reading's bar (events: reader_tokens.parse; staff position 4 = the middle
    line = the strip's middle row, height = the strip's rows = 16 staff spaces), or None for a bar
    whose reading has no head.  Measured 26 Dec 2026 (work/vetoes/REPORT.md): the heads of the
    neighbour staves of a full score and text ink stand in the strip; counted over the whole
    strip a right count was flagged in 87 of 137 checked bars of two full-score sets, with the
    range in 5, and M's wrong counts were found in 24 of 27 against 20; on the NBA held-out
    staves 0 of 206 right counts flagged against 22, all 34 wrong counts found by both."""
    ps = [h[0] for e in events if e.get("kind") == "note" and not e.get("grace")
          for h in (e.get("heads") or [])]
    if not ps:
        return None
    sp = height / 16
    mid = height / 2
    lo = mid - (max(ps) - 4) * sp / 2 - margin * sp
    hi = mid - (min(ps) - 4) * sp / 2 + margin * sp
    return sum(k for y, k in bar_blobs if lo <= y <= hi)


def bar_places(tokens):
    """(the place among all bars of the reading of every bar that has an event, the number of
    all bars).  The detector's barlines close every bar, also one without an event (a multi-bar
    rest written as "?mr |"), which reader_eval.staff_bars leaves out: head_counts takes the
    number of all bars, and a bar of staff_bars finds its count at its place."""
    bars = T.parse(tokens)[3]
    return [k for k, b in enumerate(bars) if b], len(bars)


def bar_metres(tokens, bar_q=None):
    """Per bar of the reading (as its "|" close them) the bar length in quarters of the metre
    that holds there: the staff's ctx token, then every printed time signature from its own bar
    on; where the reading names no metre (ctx:? and no time signature so far) bar_q, the
    caller's bar length (reader_job: the part's usual one), or None."""
    out, q = [], bar_q
    for t in tokens:
        if t.startswith(("ctx:", "time:")) and "/" in t:
            num, den = (int(x) for x in t.split(":")[1].split("/"))
            q = Fraction(4 * num, den)
        elif t == "|":
            out.append(q)
    return out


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


def _bar_events(toks, lo, hi):
    """events of the bar tokens toks[lo:hi]: [(start, end, core tokens)], end exclusive and
    after the event's dots / triplet mark; marks (a:*, dyn:*, ^, ?*, sm, ~) are not core."""
    out, cur, start = [], [], None
    i = lo
    while i < hi:
        t = toks[i]
        if t.startswith(("a:", "dyn:", "?")) or t in ("^", "sm", "~", "g"):
            i += 1
            continue
        if start is None:
            start = i
        cur.append(t)
        i += 1
        if t.startswith("d") and t[1:].isdigit():
            while i < hi and toks[i] in (".", "..", "t3"):
                cur.append(toks[i])
                i += 1
            out.append((start, i, cur))
            cur, start = [], None
    return out


def _quarters(core):
    v = [x for x in core if x.startswith("d") and x[1:].isdigit()][0]
    q = Fraction(4, int(v[1:])) if v != "d0" else Fraction(8)
    if "." in core:
        q *= Fraction(3, 2)
    if ".." in core:
        q *= Fraction(7, 4)
    if "t3" in core:
        q *= Fraction(2, 3)
    return q


def repair_runs(tokens, maps, run_min=RUN_MIN, bar_q=None):
    """A repeated run one note short (17 Dec 2026, reader M9's most frequent error on the NBA
    held-out staves): a bar is repaired when its reading has a run of run_min+ equal notes, the
    detector shows exactly one head more than the reading, and the bar is short of the metre
    (bar_metres: the reading's ctx token or the time signature that holds in the bar; a staff
    without either is measured by bar_q, or left alone) by exactly one note of the run.  The run gets one more
    note, equal to its notes, after its last one.  NBA heldout4: M9 33 bars repaired, all 33
    wrong before and right after, none broken (M10: 28 / 28).
    -> (tokens, [(bar index, insert position, inserted tokens)])"""
    metres = bar_metres(tokens, bar_q)
    bars, lo = [], 0
    for i, t in enumerate(tokens):
        if t == "|":
            bars.append((lo, i))
            lo = i + 1
    if not any(metres) or "v1" in tokens or "v2" in tokens:
        return list(tokens), []
    hc = head_counts(maps, len(bars))
    if hc is None:
        return list(tokens), []
    edits = []
    for b, (lo, hi) in enumerate(bars):
        ev = _bar_events(tokens, lo, hi)
        bar_q = metres[b]
        if not ev or bar_q is None or any(t.startswith("time:") for t in tokens[lo:hi]):
            continue
        best, run, end = 1, 1, 0
        for i in range(1, len(ev)):
            same = ev[i][2] == ev[i - 1][2] and ev[i][2][0] != "r" and "+" not in ev[i][2]
            run = run + 1 if same else 1
            if run > best:
                best, end = run, i
        heads = sum(1 for e in ev if e[2][0] != "r") + sum(e[2].count("+") for e in ev)
        total = sum(_quarters(e[2]) for e in ev)
        if best >= run_min and hc[b] == heads + 1 and total + _quarters(ev[end][2]) == bar_q:
            pos = ev[end + 1][0] if end + 1 < len(ev) else hi
            # marks right after the run's last note stay with it: insert before the next
            # event's first core token, after any marks
            edits.append((b, pos, list(ev[end][2])))
    out = list(tokens)
    for _b, pos, ins in sorted(edits, key=lambda e: -e[1]):
        out[pos:pos] = ins
    return out, edits


def repair_32nds(tokens, bar_q=None):
    """32nds read as 16ths (17 Dec 2026, reader M9's most frequent error in bars with 32nds on
    the NBA held-out staves): a bar longer than the metre (bar_metres: the reading's ctx token
    or the time signature that holds in the bar; a staff without either is measured by bar_q,
    or left alone) where
    halving exactly one choice of plain 16ths - all of them, or one run of consecutive ones -
    makes it fill gets those 16ths as 32nds; two choices that fit: left as it is.  NBA heldout4:
    M9 49 bars repaired, all wrong before and right after (M10: 46 of 47).
    -> (tokens, [(bar index, [token positions changed])])"""
    metres = bar_metres(tokens, bar_q)
    if not any(metres) or "v1" in tokens or "v2" in tokens:
        return list(tokens), []
    out, edits, lo, b = list(tokens), [], 0, 0
    for i, t in enumerate(tokens):
        if t != "|":
            continue
        hi = i
        ev = _bar_events(tokens, lo, hi)
        bar_q = metres[b]
        lo, b = i + 1, b + 1
        if not ev or bar_q is None or any(x.startswith("time:") for x in tokens[ev[0][0]:hi]):
            continue
        total = sum(_quarters(e[2]) for e in ev)
        if total <= bar_q:
            continue
        excess = total - bar_q
        runs, k = [], 0
        while k < len(ev):
            if ev[k][2][-1] == "d16":
                m = k
                while m < len(ev) and ev[m][2][-1] == "d16":
                    m += 1
                runs.append((k, m))
                k = m
            else:
                k += 1
        cands = []
        n16 = sum(m - k for k, m in runs)
        if n16 and Fraction(n16, 8) == excess:
            cands.append(tuple(runs))
        for rr in runs:
            if Fraction(rr[1] - rr[0], 8) == excess and (rr,) not in cands:
                cands.append((rr,))
        if len(set(cands)) != 1:
            continue
        pos = []
        for k, m in cands[0]:
            for e in ev[k:m]:
                p = e[1] - 1                       # the event's value token (no dots: plain d16)
                if out[p] == "d16":
                    out[p] = "d32"
                    pos.append(p)
        edits.append((b - 1, pos))
    return out, edits
