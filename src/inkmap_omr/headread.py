#!/usr/bin/env python3
"""Head reader (20 Dec 2026, prototype): one answer per detected object of a staff strip.

The sequence reader (M9) writes a bar as tokens and has nothing that ties a written note to one
object on the page; its remaining errors on engravings are counts (a run one note short), rests
and values.  This reader starts from the detector's objects instead:

  objects   every note-head candidate of the strip (peaks of the distance transform of the
            head classes 2 + 16, so two heads that touch are two candidates), every rest
            candidate (class 5 components, near pieces joined) and every barline
            (reader_unexplained.bar_edges); the bars are the spans between the barlines and
            the order inside a bar is the x order: neither is learnt
  model     headread_model.HeadReader: a CNN over the strip (maps + grey), sampled on a
            grid around each object, then a transformer over the objects of the staff (beams,
            chords and bar context are resolved across objects), then per object:
              kind   false | note (one head) | note2 (two heads a second apart, merged into
                     one candidate) | rest | grace
              dpos   staff position minus the one the candidate's height gives (-2..2)
              acc    printed accidental (none # b n ## bb)
              value  1 2 4 8 16 32 64 breve; dots 0-2; triplet; tie; fermata
              pair   two note candidates on one stem (a chord)
  assembly  deterministic: false candidates and graces out, chords = linked pairs, events in
            x order, tokens as reader_tokens writes them; a bar is OPEN (no answer) when its
            printed length is not the metre's, when it holds what the reader does not write
            (two voices, a flag), or when its confidence is under the threshold.  Every bar
            and note carries a confidence: the product of the decisions it took.

Round 2 (20 Dec 2026):
  barlines  the barline candidates are classified too (kind "bar" = a bar boundary, or false):
            the bars run between the accepted ones (bar_decisions); labels from select_cuts,
            which chooses the label's boundaries among the candidates by aligning the label bars
            (a 2-best dynamic programme over clusters of candidates with nothing between them)
  ties      a tie partner head per note head: no tie, the staff's end (a tie that leaves the
            staff), or one of the next NXT_M heads to its right (next_heads); the score of a
            partner sees both heads, the feature map between them and their relative height.
            Assembly: an event is tied with the probability of a partner head at the same staff
            position in the next event (over the barline too), or of the staff's end after the
            staff's last event (tie_rule; off: 1 - p(no tie)); carry_ties checks a tie that
            leaves the staff against the next system's first note where that is read

Training labels (cmd build): the bar token labels of the real sets (and the exact tokens of the
synthetic strips) aligned to the candidates bar by bar.  A bar is used only where the alignment
is unambiguous: a dynamic programme over the candidates in x order matches every label event to
consecutive candidates whose heights fit its staff positions (a candidate left over is a false
detection; two label heads a second apart may share one candidate) and the best alignment must
beat the second best by a margin.  Bars with two voices, flags, grace chords, or a different
bar count than the detector's barlines are left out (and counted).

Strip geometry (reader_data.strip): 128 px high, 8 px per staff space, the staff centre at
row 63.5, so staff position p (p0 = bottom line) sits at row Y0 - 4 p.

Usage:
  headread.py build --rows SET=DIR[:GOLD][,...] --out ANN.jsonl [--shard K/N] [--exclude-mvts 1,5,12,23]
                    [--pages-mod 4:1,3]   (leave out the rows whose page index % 4 is 1 or 3)
  headread.py build-synth --synth DIR --out ANN.jsonl [--shard K/N] [--max-pages N]
                    [--page-out 2:5:0]   (leave out the pages with (page // 2) % 5 == 0)
  headread.py stats ANN.jsonl ...
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from fractions import Fraction

import numpy as np

from . import reader_tokens as T

SP = 8.0                     # strip px per staff space
Y0 = 79.5                    # strip row of staff position 0 (the bottom line)
HEADS = (2, 16)
HOLLOW = 16
REST = 5
BARLINES = (26, 27, 28)
SURE = 128
MIN_HEAD = 0.3               # sp^2
MIN_REST = 0.12
PEAK_MERGE = 0.75            # sp: two distance-transform peaks closer than this are one head
ONE_W, ONE_H = 1.75, 1.5     # sp: a head component this small is one head (no peak search)
CUT_MERGE = 1.5              # sp: barlines closer than this are one bar boundary
TOL = 0.8                    # steps: a candidate fits a label head this far off
XSPAN = 3.0                  # sp: the heads of one chord lie within this width
C_FALSE = 1.0                # alignment cost of a candidate left over (false detection)
C_MERGE = 0.3                # cost of two label heads a second apart sharing one candidate
MARGIN = 0.5                 # the best alignment must beat the second best by this much
REST_OFF = 8.0               # steps: a rest of this staff lies at most this far from the middle line
C_REST = 0.06                # cost per step a rest lies more than 2 steps off the middle line

KINDS = ["false", "note", "note2", "rest", "grace", "bar"]   # "bar": a barline candidate that
K_BAR = 5                                          # is a bar boundary (round 2; round-1 models: 5)
ACC_LIST = [None, 1, -1, 0, 2, -2]                 # none # b n ## bb
VAL_LIST = [1, 2, 4, 8, 16, 32, 64, 0]             # 0 = breve
DPOS = 2                                           # dpos classes -2..2
TYP_HEAD, TYP_REST, TYP_BAR = 0, 1, 2
N_GEO = 12
TIE_NONE, TIE_END = -3, -2   # tie partner targets (tiej): a candidate index, no tie, or the staff's
                             # end (a tie that leaves the staff); -1 = no target
NXT_M = 10                   # tie partner slots: the next NXT_M head candidates to the right ...
NXT_WIN = 96.0               # sp: ... within this distance (a tie over a wide orchestral bar
                             # spans up to ~70 spaces: 18 % of the NBA ties are over 24) ...
NXT_MIN = 0.5                # sp: ... and more than this far right (not a head of the same chord)
NOALIGN = 50.0               # barline selection: cost of a label bar its segment cannot align
VCE_SHARED = 3               # voice classes (round 4, "vce"): 0 = no voice mark (a one-voice bar, or
                             # an event of both voices: a chord on one stem, a shared rest), 1 = the
                             # upper voice, 2 = the lower voice, 3 = one head of both voices (a unison)
XSPAN_COL = 4.0              # sp: the heads and rests of one onset of two voices lie within this width
ORDER_TOL = 0.5              # sp: a later onset of the other voice lies at most this far to the left
HOLLOW_VALS = (1, 2, 0)      # note values with a hollow head
HOL_MARGIN = 0.25            # two heads of a unison side by side: the hollow one's hollow share is
                             # this much above the filled one's, or which is which stays unknown
REST_OFF_V = 14.0            # steps: the rest of one of two voices lies this far from the middle line
VOICES = os.environ.get("HEADREAD_VOICES", "1") == "1"   # 0: bars with voice marks are left out (ann7)
CLUSTER_FIRST = os.environ.get("HEADREAD_CLUSTER_FIRST", "0") == "1"   # the r2s0/r2s1 labels (ann3)


def pos_of_y(y):
    return (Y0 - y) / 4.0


def bar_cuts(cls):
    """barline x positions (reader_unexplained.bar_edges); lines closer than CUT_MERGE spaces
    (a double bar, a final thin-thick bar, a repeat sign's two lines) are one cut, at their
    mean (NBA heldout4: all 63 staves with more cuts than bars had such a pair)."""
    from .reader_unexplained import bar_edges
    xs = [int(x) for x in bar_edges(cls, SP)]
    out, grp = [], []
    for x in xs:
        if grp and x - grp[-1] >= CUT_MERGE * SP:
            out.append(int(round(sum(grp) / len(grp))))
            grp = []
        grp.append(x)
    if grp:
        out.append(int(round(sum(grp) / len(grp))))
    return out


def _head_peaks(sub):
    """peaks of the distance transform of one head component (bool array) -> [(x, y)] in its
    coordinates: centroid of the component's pixels nearest to each peak."""
    import cv2
    pad = np.pad(sub.astype(np.uint8), 1)
    # a hollow head's mask can be a ring: its peaks would lie around the hole
    cnt, _h = cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(pad, cnt, -1, 1, thickness=cv2.FILLED)
    sub = pad[1:-1, 1:-1].astype(bool)
    h, w = sub.shape
    if w <= ONE_W * SP and h <= ONE_H * SP:
        ys, xs = np.nonzero(sub)
        return [(float(xs.mean()), float(ys.mean()))]
    dt = cv2.distanceTransform(pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
    mx = cv2.dilate(dt, np.ones((5, 5), np.uint8))
    cand = (dt >= mx - 1e-6) & (dt >= 1.5) & sub
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    pk = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        pk.append((float(dt[ys, xs].max()), float(xs.mean()), float(ys.mean())))
    pk.sort(key=lambda p: (-p[0], p[1], p[2]))
    keep = []
    for v, x, y in pk:
        if all((x - a) ** 2 + (y - b) ** 2 >= (PEAK_MERGE * SP) ** 2 for _v, a, b in keep):
            keep.append((v, x, y))
    ky = int(round(h / SP / 1.05))
    if len(keep) < ky and w <= ONE_W * SP:
        # heads stacked on one stem without a waist between them: one peak ridge; cut the
        # component into ky equal bands of rows
        ys, xs = np.nonzero(sub)
        y0, y1 = ys.min(), ys.max() + 1
        out = []
        for k in range(ky):
            m = (ys >= y0 + (y1 - y0) * k / ky) & (ys < y0 + (y1 - y0) * (k + 1) / ky)
            if m.any():
                out.append((float(xs[m].mean()), float(ys[m].mean())))
        return sorted(out)
    if len(keep) <= 1:
        ys, xs = np.nonzero(sub)
        return [(float(xs.mean()), float(ys.mean()))]
    ys, xs = np.nonzero(sub)
    d = np.stack([(xs - a) ** 2 + (ys - b) ** 2 for _v, a, b in keep])
    near = d.argmin(0)
    out = []
    for k in range(len(keep)):
        m = near == k
        out.append((float(xs[m].mean()), float(ys[m].mean())) if m.any() else (keep[k][1], keep[k][2]))
    return sorted(out)


def propose(maps):
    """candidates of a strip (maps uint8 [32, 128, W]) -> (objs, cuts): objs a list of dicts
    {x, y, typ, geo} sorted by (x, y), cuts the barline x positions."""
    import cv2
    cls = maps.argmax(0)
    sure = maps.max(0) >= SURE
    cuts = bar_cuts(cls)
    objs = []
    hm = np.isin(cls, HEADS) & sure
    n, lab, st, _cen = cv2.connectedComponentsWithStats(hm.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < MIN_HEAD * SP * SP:
            continue
        sub = lab[y:y + h, x:x + w] == i
        hol = float((cls[y:y + h, x:x + w][sub] == HOLLOW).mean())
        pk = _head_peaks(sub)
        for px, py in pk:
            objs.append({"x": x + px, "y": y + py, "typ": TYP_HEAD,
                         "w": w / SP, "h": h / SP, "a": a / SP / SP, "hol": hol, "k": len(pk)})
    rm = (cls == REST) & sure
    n, lab, st, _cen = cv2.connectedComponentsWithStats(rm.astype(np.uint8), connectivity=8)
    boxes = [tuple(int(v) for v in st[i]) for i in range(1, n) if st[i][4] >= MIN_REST * SP * SP]
    # join rest pieces whose boxes (grown by 0.4 sp) touch: a 16th rest's two hooks, a broken glyph
    g = int(0.4 * SP)
    groups = []
    for b in sorted(boxes):
        bx = [b[0] - g, b[1] - g, b[0] + b[2] + g, b[1] + b[3] + g, b[4], [b]]
        for G in groups:
            if bx[0] <= G[2] and G[0] <= bx[2] and bx[1] <= G[3] and G[1] <= bx[3]:
                G[0], G[1] = min(G[0], bx[0]), min(G[1], bx[1])
                G[2], G[3] = max(G[2], bx[2]), max(G[3], bx[3])
                G[4] += bx[4]
                G[5].append(b)
                break
        else:
            groups.append(bx)
    for G in groups:
        x0 = min(b[0] for b in G[5])
        y0 = min(b[1] for b in G[5])
        x1 = max(b[0] + b[2] for b in G[5])
        y1 = max(b[1] + b[3] for b in G[5])
        objs.append({"x": (x0 + x1 - 1) / 2, "y": (y0 + y1 - 1) / 2, "typ": TYP_REST,
                     "w": (x1 - x0) / SP, "h": (y1 - y0) / SP, "a": G[4] / SP / SP, "hol": 0.0,
                     "k": len(G[5])})
    # a first segment without any head or rest (clef, key and time before a start barline)
    # is not a bar
    if cuts and not any(o["x"] < cuts[0] for o in objs):
        cuts = cuts[1:]
    for c in cuts:
        objs.append({"x": float(c), "y": 63.5, "typ": TYP_BAR, "w": 0.0, "h": 0.0, "a": 0.0,
                     "hol": 0.0, "k": 0})
    objs.sort(key=lambda o: (o["x"], -o["y"], o["typ"]))
    return objs, cuts


def bar_index(x, cuts):
    """bar of an x position: number of cuts left of it."""
    return int(np.searchsorted(np.asarray(cuts, float), x, side="right"))


def next_heads(objs, M=NXT_M):
    """[N, M] int64: per head candidate the indices of the next M head candidates to its right
    (more than NXT_MIN, at most NXT_WIN spaces), nearest first (objs are in x order), -1 padded;
    the tie partner slots.  Rows of rests and barlines are all -1."""
    n = len(objs)
    out = np.full((n, M), -1, np.int64)
    hj = [j for j, o in enumerate(objs) if o["typ"] == TYP_HEAD]
    hx = np.array([objs[j]["x"] for j in hj], float)
    for i, o in enumerate(objs):
        if o["typ"] != TYP_HEAD:
            continue
        k = int(np.searchsorted(hx, o["x"] + NXT_MIN * SP, side="right"))
        c = 0
        while k < len(hj) and c < M and hx[k] - o["x"] <= NXT_WIN * SP:
            out[i, c] = hj[k]
            c += 1
            k += 1
    return out


def geo(objs, cuts, width):
    """[N, N_GEO] float32 geometry features of the candidates."""
    out = np.zeros((len(objs), N_GEO), np.float32)
    edges = [0.0] + [float(c) for c in cuts] + [float(width)]
    for i, o in enumerate(objs):
        b = bar_index(o["x"], cuts)
        lo, hi = edges[min(b, len(edges) - 2)], edges[min(b + 1, len(edges) - 1)]
        out[i] = [(o["y"] - 63.5) / 32, pos_of_y(o["y"]) / 8, o["w"] / 3, o["h"] / 3, o["a"] / 4,
                  o["hol"], o["k"] / 3, (o["x"] - lo) / SP / 20, (hi - o["x"]) / SP / 20,
                  o["typ"] == TYP_HEAD, o["typ"] == TYP_REST, o["typ"] == TYP_BAR]
    return out


# ---------------------------------------------------------------- label alignment

def cv_units(events, cols):
    """alignment units of a bar of a cv row (reader_cv: chords / two voices written from the
    text; no rests, no accidentals).  cols: per onset the indices of its events.  One unit per
    onset: the heads of all its events from the bottom up ("evs" / "es": per head its event id
    and event).  Two events of one onset with the same length get no pair target (the text does
    not say whether the two heads share a stem): the heads of the second carry event id -1.
    Two voices on one staff position at one onset (one shared head, or two side by side): no
    target for the bar."""
    units = []
    for col in cols:
        hs = []
        seen = {}
        for ei in col:
            e = events[ei]
            if e["kind"] != "note" or e.get("graces"):
                return None, "cv_form"
            key = (e["value"], e["dots"], e["tup"])
            ev = -1 if key in seen else ei
            seen.setdefault(key, ei)
            # voice class: the event's mark; without one, 0 when the onset has one event (with
            # more the text does not say whether they share a stem: no target)
            vc = e.get("voice") or (0 if len(col) == 1 else -1)
            for p, _a in e.get("heads") or [(e["pos"], None)]:
                hs.append((p, ev, e, vc))
        hs.sort(key=lambda h: h[0])
        if len({h[0] for h in hs}) != len(hs):
            return None, "cv_unison"
        units.append({"kind": "note", "pos": [h[0] for h in hs], "acc": [None] * len(hs),
                      "evs": [h[1] for h in hs], "es": [h[2] for h in hs], "ev": col[0],
                      "vces": [h[3] for h in hs], "e": events[col[0]], "cv": True})
    if not units:
        return None, "empty"
    return units, None


def bar_units(events):
    """parsed events of one label bar -> alignment units, or (None, reason)."""
    units = []
    if VOICES and any(e.get("voice") for e in events):
        return voice_units(events)
    for ei, e in enumerate(events):
        if e.get("voice"):
            return None, "voices"
        for g in e.get("graces") or []:
            hs = g.get("heads") or [(g["pos"], g.get("acc"))]
            if len(hs) != 1:
                return None, "grace_chord"
            units.append({"kind": "grace", "pos": [hs[0][0]], "acc": [hs[0][1]], "ev": ei, "e": g})
        if e["kind"] == "rest":
            units.append({"kind": "rest", "ev": ei, "e": e})
        else:
            hs = sorted(e.get("heads") or [(e["pos"], e.get("acc"))], key=lambda h: h[0])
            units.append({"kind": "note", "pos": [p for p, _a in hs], "acc": [a for _p, a in hs],
                          "ev": ei, "e": e})
    return units, None


def voice_cols(events):
    """the onsets of a parsed bar with two voices (reader_tokens' rule: onsets run per voice, an
    event without a voice mark starts where the later voice stands and moves both)
    -> [(onset, [event indices])] in the order of the onsets."""
    on = {1: Fraction(0), 2: Fraction(0)}
    cols = {}
    for ei, e in enumerate(events):
        du = T.quarters(e["value"], e["dots"], e["tup"])
        v = e.get("voice", 0)
        vs = (v,) if v else (1, 2)
        o = max(on[x] for x in vs)
        cols.setdefault(o, []).append(ei)
        for x in vs:
            on[x] = o + du
    return sorted(cols.items())


def chain_next(events):
    """per event of a bar the events that follow it in its voice (an event without a voice mark
    is in both voices), and the first event of each voice.
    -> ([[event indices]], {voice: event index}); a one-voice bar: [[1], [2], ..., []], {1: 0, 2: 0}."""
    last = {}
    nxt = [[] for _ in events]
    first = {}
    for ei, e in enumerate(events):
        v = e.get("voice", 0)
        for x in ((v,) if v else (1, 2)):
            if x not in last:
                first[x] = ei
            elif ei not in nxt[last[x]]:
                nxt[last[x]].append(ei)
            last[x] = ei
    return nxt, first


def voice_units(events):
    """alignment units of a bar with voice marks (round 4): one unit per onset, holding the heads
    of all its notes from the bottom up and its rests.  Per head (pos, acc, event, second event
    or -1, voice class).  A unison (the two voices on one staff position): two heads side by
    side ("alts"[0]; which head is which voice's: _match_col); when the two notes have the same
    value the print may also show one head with two stems: one candidate of class VCE_SHARED
    that belongs to both events ("alts"[1])."""
    units = []
    for _o, col in voice_cols(events):
        rests, hs = [], []
        for ei in col:
            e = events[ei]
            if e.get("graces"):
                return None, "voice_grace"
            if e["kind"] == "rest":
                rests.append(ei)
            else:
                for p, a in e.get("heads") or [(e["pos"], e.get("acc"))]:
                    hs.append((p, e.get("voice", 0), a, ei))
        if len(rests) > 2 or len(col) > 2 and any(not events[ei].get("voice") for ei in col):
            return None, "voice_form"
        hs.sort(key=lambda h: (h[0], h[1]))
        sep = [(p, a, ei, -1, v) for p, v, a, ei in hs]
        alts = [sep]
        dup = [k for k in range(len(hs) - 1) if hs[k][0] == hs[k + 1][0]]
        if dup:
            if len(dup) != len({hs[k][0] for k in dup}) or any(hs[k][3] == hs[k + 1][3] for k in dup):
                return None, "voice_unison3"          # three heads on a position, or one event twice
            if all(_same_value(events[hs[k][3]], events[hs[k + 1][3]]) for k in dup):
                sh = []
                for k, (p, v, a, ei) in enumerate(hs):
                    if k in dup:
                        a2, e2 = hs[k + 1][2], hs[k + 1][3]
                        sh.append((p, a if a is not None else a2, ei, e2, VCE_SHARED))
                    elif k - 1 not in dup:
                        sh.append((p, a, ei, -1, v))
                alts.append(sh)
        rests.sort(key=lambda ei: events[ei].get("voice", 0))
        units.append({"kind": "col", "alts": alts, "rests": rests, "ev": col[0],
                      "e": events[col[0]], "events": events})
    if not units:
        return None, "empty"
    return units, None


def _same_value(a, b):
    return (a["value"], a["dots"], a["tup"]) == (b["value"], b["dots"], b["tup"])


def _match_col(dets, u, i, heads):
    """cost and per-candidate label of onset unit u (voice_units) with the head list `heads` on
    candidates i..i+g-1 (g = heads + rests), or None.  Heads: from the bottom up; rests: from
    the top down (the upper voice's rest is the upper).  Two heads on one staff position (a
    unison printed side by side; LilyPond puts either voice on the left): which head is which
    voice's is known only when one is hollow and the other filled (the candidates' hollow share
    decides, HOL_MARGIN); else the two heads are "amb": no voice, value and stem targets."""
    ev = u["events"]
    g = len(heads) + len(u["rests"])
    ds = dets[i:i + g]
    hk = [k for k in range(g) if ds[k]["typ"] == TYP_HEAD]
    rk = [k for k in range(g) if ds[k]["typ"] == TYP_REST]
    if len(hk) != len(heads) or len(rk) != len(u["rests"]):
        return None
    if max(d["x"] for d in ds) - min(d["x"] for d in ds) > XSPAN_COL * SP:
        return None
    cost, lab = 0.0, [None] * g
    hk.sort(key=lambda k: (int(round(ds[k]["pd"])), ds[k]["x"]))
    amb = {}
    for n_ in range(len(heads) - 1):
        if heads[n_][0] != heads[n_ + 1][0]:
            continue
        ka, kb = hk[n_], hk[n_ + 1]
        ea, eb = ev[heads[n_][2]], ev[heads[n_ + 1][2]]
        ha, hb = ea["value"] in HOLLOW_VALS, eb["value"] in HOLLOW_VALS
        dh = ds[ka]["hol"] - ds[kb]["hol"]
        if ha != hb and abs(dh) >= HOL_MARGIN:
            if (dh > 0) != ha:
                hk[n_], hk[n_ + 1] = kb, ka
        else:
            amb[n_], amb[n_ + 1] = eb, ea
    for n_, (k, (p, a, e1, e2, v)) in enumerate(zip(hk, heads)):
        dd = abs(ds[k]["pd"] - p)
        if dd > TOL:
            return None
        cost += dd
        lab[k] = {"kind": "note", "pos": int(p), "acc": a, "ev": e1, "ev2": e2, "vce": v,
                  "e": ev[e1], "e2": ev[e2] if e2 >= 0 else None}
        if n_ in amb:
            lab[k].update(amb=True, e_alt=amb[n_])
    rk.sort(key=lambda k: ds[k]["y"])
    for k, ei in zip(rk, u["rests"]):
        off = abs(ds[k]["pd"] - 4)
        if off > REST_OFF_V:
            return None
        cost += C_REST * max(0.0, off - 6)
        lab[k] = {"kind": "rest", "ev": ei, "ev2": -1, "vce": ev[ei].get("voice", 0), "e": ev[ei]}
    return cost, lab


def _match_note(dets, u, i, g):
    """cost and per-candidate (kind, pos, acc) of label note unit u on candidates i..i+g-1, or
    None.  g = heads, or heads - 1 with one second merged into one candidate."""
    ds = dets[i:i + g]
    if any(d["typ"] != TYP_HEAD for d in ds):
        return None
    if max(d["x"] for d in ds) - min(d["x"] for d in ds) > XSPAN * SP:
        return None
    P, A = u["pos"], u["acc"]
    order = sorted(range(g), key=lambda k: (ds[k]["pd"], ds[k]["x"]))
    best = None
    if g == len(P):
        opts = [(None, [(p, a, 1) for p, a in zip(P, A)])]
    else:
        opts = []
        for m in range(len(P) - 1):
            if P[m + 1] - P[m] == 1 and A[m + 1] is None:
                tg = [(p, a, 1) for p, a in zip(P[:m], A[:m])] + [(P[m] + 0.5, A[m], 2)] + \
                     [(p, a, 1) for p, a in zip(P[m + 2:], A[m + 2:])]
                opts.append((m, tg))
    for m, tg in opts:
        cost, lab = (C_MERGE if m is not None else 0.0), [None] * g
        ok = True
        for k, (p, a, n) in zip(order, tg):
            dd = abs(ds[k]["pd"] - p)
            if dd > TOL:
                ok = False
                break
            cost += dd
            lab[k] = ("note" if n == 1 else "note2", int(p - 0.5) if n == 2 else int(p), a)
        if ok and (best is None or cost < best[0]):
            best = (cost, lab)
    return best


def align_bar(dets, units):
    """2-best dynamic programme: candidates (x order) against label units.
    -> (labels per candidate or None, best cost, second cost)."""
    n, m = len(dets), len(units)
    INF = float("inf")
    # a cv bar (cv_units) does not know its rests: a rest candidate is passed over at no cost
    # and gets no target ("skip")
    cv = bool(units) and bool(units[0].get("cv"))
    # best[i][j] = sorted list of up to 2 (cost, back) for state (i, j)
    best = [[[] for _ in range(m + 1)] for _ in range(n + 1)]
    best[0][0] = [(0.0, None)]

    def push(i, j, c, back):
        L = best[i][j]
        L.append((c, back))
        L.sort(key=lambda t: t[0])
        del L[2:]

    for i in range(n + 1):
        for j in range(m + 1):
            for r, (c, _b) in enumerate(best[i][j]):
                if c == INF:
                    continue
                if i < n and cv and dets[i]["typ"] == TYP_REST:
                    push(i + 1, j, c, (i, j, r, "skip", None))
                elif i < n:
                    push(i + 1, j, c + C_FALSE, (i, j, r, "false", None))
                if j < m and i < n:
                    u = units[j]
                    if u["kind"] == "col":
                        for hs in u["alts"]:
                            g = len(hs) + len(u["rests"])
                            if i + g > n:
                                continue
                            mt = _match_col(dets, u, i, hs)
                            if mt is not None:
                                push(i + g, j + 1, c + mt[0], (i, j, r, "col", mt[1]))
                    elif u["kind"] == "rest":
                        off = abs(dets[i]["pd"] - 4)
                        if dets[i]["typ"] == TYP_REST and off <= REST_OFF:
                            push(i + 1, j + 1, c + C_REST * max(0.0, off - 2),
                                 (i, j, r, "rest", None))
                    elif u["kind"] == "grace":
                        d = dets[i]
                        if d["typ"] == TYP_HEAD and abs(d["pd"] - u["pos"][0]) <= TOL:
                            push(i + 1, j + 1, c + abs(d["pd"] - u["pos"][0]),
                                 (i, j, r, "grace", [("grace", u["pos"][0], u["acc"][0])]))
                    else:
                        k = len(u["pos"])
                        for g in {k, k - 1} - {0}:
                            if i + g > n:
                                continue
                            mt = _match_note(dets, u, i, g)
                            if mt is not None:
                                push(i + g, j + 1, c + mt[0], (i, j, r, "note", mt[1]))
    fin = best[n][m]
    if not fin:
        return None, INF, INF
    c1 = fin[0][0]
    c2 = fin[1][0] if len(fin) > 1 else INF
    labs = [None] * n
    i, j, r = n, m, 0
    while (i, j) != (0, 0):
        _c, back = best[i][j][r]
        pi, pj, pr, what, lab = back
        if what in ("false", "skip"):
            labs[pi] = {"kind": what}
        elif what == "rest":
            labs[pi] = {"kind": "rest", "unit": pj}
        elif what == "col":
            for k, lb in enumerate(lab):
                labs[pi + k] = dict(lb, unit=pj)
        else:
            for k, (kind, p, a) in enumerate(lab):
                labs[pi + k] = {"kind": kind, "pos": p, "acc": a, "unit": pj}
        i, j, r = pi, pj, pr
    return labs, c1, c2


def obj_labels(dets, labs, units):
    """per candidate the training targets (dict of ints, -1 = no target) and its event id; None
    for a candidate without any target (a rest candidate of a cv bar).  A head of a cv bar
    (cv_units) has no accidental, tie and fermata target: the text does not give them."""
    out = []
    for d, lb in zip(dets, labs):
        if lb["kind"] == "skip":
            out.append(None)
            continue
        t = {"kind": KINDS.index(lb["kind"]), "dpos": -1, "acc": -1, "val": -1, "dots": -1,
             "tup": -1, "tie": -1, "ferm": -1, "ev": -1, "tiej": -1, "vce": -1, "ev2": -1}
        if "vce" in lb:
            # a head or rest of a bar with voice marks (voice_units): its own event's value; a
            # shared head (two events of the same value) is tied / under a fermata when either is
            e, e2 = lb["e"], lb.get("e2")
            if lb.get("amb"):
                # one of two heads of a unison side by side, not known which: the position, and
                # the value when both notes have the same
                dp = int(lb["pos"]) - int(round(d["pd"]))
                t["dpos"] = dp + DPOS if abs(dp) <= DPOS else -1
                if _same_value(e, lb["e_alt"]):
                    t["val"] = VAL_LIST.index(e["value"]) if e.get("value") in VAL_LIST else -1
                    t["dots"] = int(e.get("dots") or 0)
                    t["tup"] = int(bool(e.get("tup")))
                out.append(t)
                continue
            t["ev"], t["ev2"], t["vce"] = lb["ev"], lb["ev2"], lb["vce"]
            t["val"] = VAL_LIST.index(e["value"]) if e.get("value") in VAL_LIST else -1
            t["dots"] = int(e.get("dots") or 0)
            t["tup"] = int(bool(e.get("tup")))
            if lb["kind"] == "note":
                t["tie"] = int(bool(e.get("tie") or (e2 and e2.get("tie"))))
                t["ferm"] = int(bool(e.get("ferm") or (e2 and e2.get("ferm"))))
                dp = int(lb["pos"]) - int(round(d["pd"]))
                t["dpos"] = dp + DPOS if abs(dp) <= DPOS else -1
                t["acc"] = ACC_LIST.index(lb["acc"]) if lb["acc"] in ACC_LIST else -1
            out.append(t)
            continue
        if lb["kind"] != "false":
            u = units[lb["unit"]]
            e = u["e"]
            t["ev"] = u["ev"] if lb["kind"] != "grace" else -1
            if lb["kind"] != "grace" and not u.get("cv"):
                t["vce"] = 0                       # a bar without voice marks
            if u.get("cv"):
                if lb["kind"] != "note":           # a merged second: which events is not known
                    out.append(None)
                    continue
                k = u["pos"].index(lb["pos"])
                e = u["es"][k]
                t["ev"] = u["evs"][k]
                t["vce"] = u["vces"][k]
                t["val"] = VAL_LIST.index(e["value"]) if e.get("value") in VAL_LIST else -1
                t["dots"] = int(e.get("dots") or 0)
                t["tup"] = int(bool(e.get("tup")))
                dp = int(lb["pos"]) - int(round(d["pd"]))
                t["dpos"] = dp + DPOS if abs(dp) <= DPOS else -1
                out.append(t)
                continue
            t["val"] = VAL_LIST.index(e["value"]) if e.get("value") in VAL_LIST else -1
            if lb["kind"] != "grace":
                t["dots"] = int(e.get("dots") or 0)
                t["tup"] = int(bool(e.get("tup")))
            if lb["kind"] in ("note", "note2"):
                t["tie"] = int(bool(e.get("tie")))
                t["ferm"] = int(bool(e.get("ferm")))
            if lb["kind"] in ("note", "note2", "grace"):
                dp = int(lb["pos"]) - int(round(d["pd"]))
                t["dpos"] = dp + DPOS if abs(dp) <= DPOS else -1
                t["acc"] = ACC_LIST.index(lb["acc"]) if lb["acc"] in ACC_LIST else -1
        out.append(t)
    return out


def _units_of(toks, cols=None):
    """label bar tokens -> (units, events) or (None, reason).  cols: the bar of a cv row
    (reader_cv), per onset the indices of its events."""
    if any(t in T.FLAG_TOKENS for t in toks):
        return None, "flag"
    if "..." in toks:                   # vocabulary v7: the dots head has the classes 0-2
        return None, "dots3"
    bars = T.parse(["<bos>"] + list(toks))[3]
    events = bars[0] if bars else []
    if not events:
        return None, "empty"
    units, why = cv_units(events, cols) if cols is not None else bar_units(events)
    if units is None:
        return None, why
    return units, events


def _segment(objs, cuts, lo, hi):
    """indices of the head / rest candidates from cut lo (-1: strip start) to cut hi (None:
    strip end): cuts[lo] <= x < cuts[hi], as bar_index counts."""
    a = -np.inf if lo < 0 else cuts[lo]
    b = np.inf if hi is None else cuts[hi]
    return [i for i, o in enumerate(objs) if o["typ"] != TYP_BAR and a <= o["x"] < b]


def cut_clusters(objs, cuts):
    """the barline candidates grouped into clusters: consecutive candidates with no head or rest
    candidate between them (the lines of a double bar or a repeat sign further apart than
    CUT_MERGE, a section line next to a barline).  -> list of lists of cut indices."""
    xs = [o["x"] for o in objs if o["typ"] != TYP_BAR]
    out = []
    for c in range(len(cuts)):
        if c and not any(cuts[c - 1] <= x < cuts[c] for x in xs):
            out[-1].append(c)
        else:
            out.append([c])
    return out


def select_cuts(objs, cuts, units):
    """which barline candidates are the label's bar boundaries.  units: per label bar its
    alignment units, or a reason string (not alignable).  -> (boundaries: nb - 1 cut indices,
    {(lo, hi, bar): (idx, labs, c1, c2)}, how) or (None, cache, reason).

    With nb - 1 or nb cuts the natural choice (the first nb - 1 cuts; an nb-th is the final
    barline) is kept when every alignable bar aligns on it (round 1).  Otherwise, with more cuts
    than nb - 1, a 2-best dynamic programme over the choices of nb - 1 boundaries: cost = sum
    over the label bars of the best alignment cost of the bar on its segment (NOALIGN when it
    does not align, 0 for a bar without units); the best choice must beat the second by MARGIN
    (with nb cuts and no unique choice: the natural one)."""
    nb, K = len(units), len(cuts)
    cache = {}

    def seg(lo, hi, b):
        k = (lo, hi, b)
        if k not in cache:
            u = units[b]
            if isinstance(u, str):
                cache[k] = (None, None, 0.0, float("inf"))
            else:
                idx = _segment(objs, cuts, lo, hi)
                dets = [objs[i] for i in idx]
                if len(dets) > 160 or len(u) > 80:
                    cache[k] = (idx, None, NOALIGN, float("inf"))
                else:
                    labs, c1, c2 = align_bar(dets, u)
                    cache[k] = (idx, labs, c1 if labs is not None else NOALIGN, c2)
        return cache[k]

    def cost(lo, hi, b):
        return seg(lo, hi, b)[2]

    if nb == 0:
        return None, cache, "nobars"
    if K < nb - 1:
        return None, cache, "barcount"
    nat = list(range(nb - 1))
    bnd = [-1] + nat + [None]
    nat_ok = all(isinstance(units[b], str) or seg(bnd[b], bnd[b + 1], b)[1] is not None
                 for b in range(nb))
    if K == nb - 1 or (K == nb and nat_ok):
        return nat, cache, "natural"
    if nb == 1:
        return [], cache, "natural"
    if CLUSTER_FIRST:
        # r2s0/r2s1 labels: the choice runs over clusters of candidates (cut_clusters), each
        # standing for its last candidate.  This also merges an empty real bar (a whole-bar rest
        # the detector missed) into one boundary: on the Haydn parts the model then learnt to
        # reject such barlines
        P = [cl[-1] for cl in cut_clusters(objs, cuts)]
        if len(P) < nb - 1:
            P = list(range(K))
        sel, how = _dp_cuts(P, nb, cost)
        if sel is None and len(P) < K:
            sel, how = _dp_cuts(list(range(K)), nb, cost)
        if sel is not None:
            return sel, cache, how
    else:
        # the choice over all candidates; only where that is not unique and there are more
        # candidates than nb, over clusters (two lines of a repeat sign with nothing between them
        # are one choice, not two equal ones)
        sel, how = _dp_cuts(list(range(K)), nb, cost)
        if sel is not None:
            return sel, cache, how
        if K > nb:
            P = [cl[-1] for cl in cut_clusters(objs, cuts)]
            if nb - 1 <= len(P) < K:
                sel, how2 = _dp_cuts(P, nb, cost)
                if sel is not None:
                    return sel, cache, "dp_clusters"
    if K == nb:
        # no unique choice: with nb cuts the natural one (round 1)
        return nat, cache, "natural_fallback"
    return None, cache, how


def _dp_cuts(P, nb, cost):
    """2-best dynamic programme over the choices of nb - 1 boundaries among the cut indices P
    (cost(lo, hi, bar) of a bar's segment) -> (sorted cut indices, "dp") or (None, reason)."""
    K = len(P)
    if K < nb - 1:
        return None, "barcount"
    d = K - (nb - 1)
    INF = float("inf")
    # f[k][i]: up to 2 best (cost, back) for bars 0..k with bar k closed by cut i
    f = [dict() for _ in range(nb - 1)]

    def push(L, c, back):
        L.append((c, back))
        L.sort(key=lambda t: (t[0], str(t[1])))
        del L[2:]
    for i in range(0, d + 1):
        f[0][i] = []
        push(f[0][i], cost(-1, P[i], 0), None)
    for k in range(1, nb - 1):
        for i in range(k, k + d + 1):
            f[k][i] = []
            for ip, L in f[k - 1].items():
                if ip >= i:
                    continue
                for r, (c, _b) in enumerate(L):
                    push(f[k][i], c + cost(P[ip], P[i], k), (ip, r))
    fin = []
    for ip, L in f[nb - 2].items():
        for r, (c, _b) in enumerate(L):
            push(fin, c + cost(P[ip], None, nb - 1), (ip, r))
    if not fin or fin[0][0] >= INF:
        return None, "noselect"
    if len(fin) > 1 and fin[1][0] - fin[0][0] < MARGIN:
        return None, "ambiguous"
    out = []
    ip, r = fin[0][1]
    for k in range(nb - 2, -1, -1):
        out.append(P[ip])
        _c, back = f[k][ip][r]
        if back is None:
            break
        ip, r = back
    return sorted(out), "dp"


def label_staff(maps, bar_toks, use, cols=None):
    """objects and targets of one labelled strip.
    bar_toks: per label bar its tokens (ending with "|"); use: per bar whether it is trained.
    cols: a cv row (reader_cv), per bar the events of each onset: its bars are aligned onset by
    onset, heads only (cv_units); no rest, accidental, fermata and tie targets.
    -> (objs, cuts, targets per object or None, stat Counter)

    Round 2: the barline candidates get a target (bar boundary or not; select_cuts chooses the
    label's boundaries among them), and every note head of a trained bar a tie partner target
    (tiej): the head of the next event at its staff position (in this bar or the next), the
    staff's end for a tie on the staff's last note, or TIE_NONE."""
    objs, cuts = propose(maps)
    st = Counter()
    nb = len(bar_toks)
    st["bars"] += sum(1 for u in use if u)
    tg = [None] * len(objs)
    for o in objs:
        o["pd"] = pos_of_y(o["y"])
    parsed = [_units_of(t, cols[b] if cols is not None and use[b] else None)
              for b, t in enumerate(bar_toks)]
    if cols is not None:
        # only the bars with a target are known: the others' content is not (their tokens are
        # empty), so they must not take part in the choice of the barlines
        parsed = [p if use[b] else (None, "cv_no_target") for b, p in enumerate(parsed)]
    units = [u if u is not None else ev for u, ev in parsed]
    bnd, cache, how = select_cuts(objs, cuts, units)
    if bnd is None:
        st["bars_out_" + how] += sum(1 for u in use if u)
        st["staves_" + how] += 1
        return objs, cuts, tg, st
    st["staves_cuts_" + how] += 1
    # a boundary stands for its cluster: the cluster's last candidate is the boundary, the others
    # are not (the same bars; one convention for the model to learn)
    clus = cut_clusters(objs, cuts)
    last_of = {c: cl[-1] for cl in clus for c in cl}
    canon = [last_of[c] for c in bnd]
    if (CLUSTER_FIRST or how == "dp_clusters") and len(set(canon)) == len(canon):
        bnd = canon
    edges = [-1] + bnd + [None]
    bar_of_cut = {}
    aligned = [False] * nb             # the bar's content fits its segment (margin or not)
    al = [None] * nb                   # (idx, labs) of the bars with an unambiguous alignment
    for b in range(nb):
        u, ev = parsed[b]
        if u is None:
            if use[b]:
                st["bars_out_" + ev] += 1
            continue
        idx = _segment(objs, cuts, edges[b], edges[b + 1])
        if len(idx) > 160 or len(u) > 80:
            if use[b]:
                st["bars_out_big"] += 1
            continue
        key = (edges[b], edges[b + 1], b)
        if key in cache:
            _i, labs, c1, c2 = cache[key]
        else:
            labs, c1, c2 = align_bar([objs[i] for i in idx], u)
        if labs is None:
            if use[b]:
                st["bars_out_noalign"] += 1
            continue
        aligned[b] = True
        if c2 - c1 < MARGIN:
            if use[b]:
                st["bars_out_ambiguous"] += 1
            continue
        al[b] = (idx, labs)
        if not use[b]:
            continue
        st["bars_aligned"] += 1
        st["bars_with_false"] += any(lb["kind"] == "false" for lb in labs)
        st["bars_with_merge"] += any(lb["kind"] == "note2" for lb in labs)
        if any("vce" in lb for lb in labs):
            st["voice_bars_aligned"] += 1
            st["voice_shared_heads"] += sum(1 for lb in labs if lb.get("vce") == VCE_SHARED)
            st["voice_unison_heads_unknown"] += sum(1 for lb in labs if lb.get("amb"))
        if cols is not None:
            st["cv_bars_aligned"] += 1
            st["cv_bars_voices"] += any(e.get("voice") for e in ev)
            st["cv_bars_chord"] += any(len(e.get("heads") or []) > 1 for e in ev)
        dets = [objs[i] for i in idx]
        for i, t in zip(idx, obj_labels(dets, labs, u)):
            if t is None:
                continue
            t["bar"] = b
            tg[i] = t
    # tie partners: per aligned bar and event the heads (candidate, staff positions)
    heads = {}

    def evs_of(b, lb):
        # the events a head belongs to (two for a shared head of two voices)
        if "vce" in lb:
            return [lb["ev"]] + ([lb["ev2"]] if lb["ev2"] >= 0 else [])
        return [parsed[b][0][lb["unit"]]["ev"]]
    for b in range(nb):
        if al[b] is None:
            continue
        idx, labs = al[b]
        for i, lb in zip(idx, labs):
            if lb["kind"] in ("note", "note2") and not lb.get("amb"):
                ps = {lb["pos"]} if lb["kind"] == "note" else {lb["pos"], lb["pos"] + 1}
                for e_i in evs_of(b, lb):
                    heads.setdefault((b, e_i), []).append((i, ps))
    chains = {}

    def chain(b):
        # (next events per event, first event per voice) of label bar b, None when not parsed
        if b not in chains:
            evs = parsed[b][1] if parsed[b][0] is not None else None
            chains[b] = chain_next(evs) if isinstance(evs, list) else None
        return chains[b]
    for b in range(nb):
        if al[b] is None or not use[b] or cols is not None:
            continue                   # a cv row does not know its ties: no partner targets
        idx, labs = al[b]
        evs = parsed[b][1]
        for i, lb in zip(idx, labs):
            if lb["kind"] not in ("note", "note2") or lb.get("amb"):
                continue
            tied = [e_i for e_i in evs_of(b, lb) if evs[e_i].get("tie")]
            if not tied:
                tg[i]["tiej"] = TIE_NONE
                continue
            st["tie_heads"] += 1
            # the next event of the tied event's voice: in this bar, else the voice's first event
            # of the next bar (a one-voice bar: the next event, the next bar's first)
            e_i = tied[0]
            nxt = [(b, k) for k in chain(b)[0][e_i]]
            if not nxt and b + 1 < nb:
                v = evs[e_i].get("voice", 0)
                ch = chain(b + 1)
                first = ch[1] if ch is not None else {}
                nxt = [(b + 1, k) for k in sorted({first.get(x, 0) for x in ((v,) if v else (1, 2))})]
            elif not nxt:
                tg[i]["tiej"] = TIE_END
                st["tie_end"] += 1
                continue
            ps = {lb["pos"]} if lb["kind"] == "note" else {lb["pos"], lb["pos"] + 1}
            m = [j for nx in nxt for j, qs in heads.get(nx, []) if qs & ps]
            if m:
                tg[i]["tiej"] = m[0]
                st["tie_partner" + ("_nextbar" if nxt[0][0] != b else "")] += 1
            else:
                st["tie_unknown"] += 1
    # barline targets: a chosen boundary next to an aligned bar is a bar boundary; a candidate
    # inside an aligned bar is not, except the first one after the last bar's last event (the
    # final barline)
    bx = [o["x"] for o in objs]
    for i, o in enumerate(objs):
        if o["typ"] != TYP_BAR:
            continue
        c = cuts.index(int(round(o["x"]))) if int(round(o["x"])) in cuts else None
        if c is None:
            continue
        t = {"kind": 0, "dpos": -1, "acc": -1, "val": -1, "dots": -1, "tup": -1, "tie": -1,
             "ferm": -1, "ev": -1, "bar": -1, "tiej": -1}
        if c in bnd:
            k = bnd.index(c)
            if aligned[k] or aligned[k + 1]:
                t["kind"] = K_BAR
                tg[i] = t
                st["cut_bar"] += 1
            continue
        b = bar_index(o["x"], [cuts[k] for k in bnd])
        if not aligned[b]:
            continue
        if b == nb - 1:
            # last bar: the first candidate after its last aligned event is the final barline,
            # any further one unknown
            if al[b] is not None:
                ev_x = [objs[j]["x"] for j, lb in zip(*al[b]) if lb["kind"] != "false"]
            else:
                ev_x = [objs[j]["x"] for j in _segment(objs, cuts, edges[b], None)]
            last = max(ev_x) if ev_x else -np.inf
            if o["x"] > last:
                # the final barline: the last candidate of the first cluster after the last event;
                # the others of that cluster are not; later ones unknown
                first_after = min(x for k, x in enumerate(bx) if objs[k]["typ"] == TYP_BAR and x > last)
                fc = last_of[cuts.index(int(round(first_after)))]
                if c == fc:
                    t["kind"] = K_BAR
                    tg[i] = t
                    st["cut_final"] += 1
                elif last_of[c] == fc:
                    tg[i] = t
                    st["cut_false"] += 1
                continue
        tg[i] = t
        st["cut_false"] += 1
    return objs, cuts, tg, st


def label_bar_tokens(row):
    """bar token lists of a real label row (truth set) and which bars are trained."""
    from . import reader_real as R
    s = row["sets"]["truth"]
    lt = [T.VOCAB[t] for t in s["ids"]]
    bars = [lt[lo:hi + 1] for lo, hi in s["spans"]]
    use = [R.bar_weight(row, bi, "truth", recur_out=True)[0] for bi in range(len(bars))]
    return bars, use


def staff_record(key, objs, cuts, tg, width, extra=None):
    rec = {"key": key, "width": int(width), "cuts": cuts,
           "obj": [[round(o["x"], 2), round(o["y"], 2), o["typ"], round(o["w"], 3), round(o["h"], 3),
                    round(o["a"], 3), round(o["hol"], 3), o["k"]] for o in objs],
           "tg": [None if t is None else [t["kind"], t["dpos"], t["acc"], t["val"], t["dots"], t["tup"],
                                          t["tie"], t["ferm"], t["ev"], t["bar"], t.get("tiej", -1),
                                          t.get("vce", -1), t.get("ev2", -1)]
                  for t in tg],
           "tgv": 2}
    if extra:
        rec.update(extra)
    return rec


OBJ_FIELDS = ["x", "y", "typ", "w", "h", "a", "hol", "k"]
TG_FIELDS = ["kind", "dpos", "acc", "val", "dots", "tup", "tie", "ferm", "ev", "bar", "tiej",
             "vce", "ev2"]         # vce, ev2: round 4 (records with "tgv": 2)


def objs_of_record(rec):
    return [dict(zip(OBJ_FIELDS, o)) for o in rec["obj"]]


def page_index(pid):
    """'p-013' -> 13 (the Haydn parts pages), None when the id has no page number."""
    tail = pid.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else None


def pages_mod(spec):
    """'4:1' or '4:1,3' -> (4, {1, 3}); '' -> None."""
    if not spec:
        return None
    m, v = spec.split(":")
    return int(m), {int(x) for x in v.split(",")}


def cmd_build(a):
    from . import reader_real as R
    k, n = (int(x) for x in a.shard.split("/"))
    excl = {int(x) for x in a.exclude_mvts.split(",") if x}
    pm = pages_mod(a.pages_mod)
    btext = None
    if a.bwv_text:
        # round 2b: NBA / BWV label ties from the checked BWV 248 text (headread_text)
        from .headread_text import BwvText, retie_row_bars
        btext = BwvText(a.bwv_text)
    st = Counter()
    rows = []
    for spec in a.rows.split(","):
        name, d = spec.split("=", 1)
        for f in sorted(glob.glob(os.path.join(d, "labels-*of*.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                rows.append((name, d, r))
    rows.sort(key=lambda t: (t[0], t[2].get("src", ""), t[2]["id"], t[2]["j"]))
    out = open(a.out, "w")
    cache = {}
    for i, (name, d, r) in enumerate(rows):
        if i % n != k:
            continue
        if r["mvt"] in excl:
            st["rows_out_heldout_mvt"] += 1
            continue
        if pm and page_index(r["id"]) is not None and page_index(r["id"]) % pm[0] in pm[1]:
            st["rows_out_test_page"] += 1
            continue
        bars, use = label_bar_tokens(r)
        cols = [b.get("cols") or [] for b in r["bars"]] if r.get("cv") else None
        if btext is not None and cols is None:
            bars, nch = retie_row_bars(r, bars, btext, only=use)
            st["bars_tie_text_changed"] += nch
        if not any(use):
            st["rows_no_trained_bar"] += 1
            continue
        f = R.strip_file(d, r["id"])
        if f not in cache:
            cache.clear()
            cache[f] = np.load(f)
        z = cache[f]
        maps = z[f"m{r['j']}"]
        objs, cuts, tg, s = label_staff(maps, bars, use, cols=cols)
        st.update(s)
        st["rows"] += 1
        if cols is not None:
            st["cv_rows"] += 1
            st["cv_bars"] += sum(use)
        key = [name, r.get("src", ""), r["id"], r["j"]]
        out.write(json.dumps(staff_record(key, objs, cuts, tg, maps.shape[2],
                                          {"mvt": r["mvt"], "strip": os.path.relpath(f, d),
                                           "set": name}), sort_keys=True) + "\n")
    out.close()
    json.dump(dict(sorted(st.items())), open(a.out + ".stat.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(st.items()))))


def cmd_build_synth(a):
    from .reader_data import strip_check
    k, n = (int(x) for x in a.shard.split("/"))
    labels = {}
    for f in sorted(glob.glob(os.path.join(a.synth, "labels-*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            labels[r["page"]] = r
    files = sorted(f for f in os.listdir(os.path.join(a.synth, "strips")) if f.endswith(".npz"))
    files = [f for f in files if int(f[1:].split("-")[0].split(".")[0]) in labels]
    # the synthetic evaluation pages (index % 20 == 0) stay out, as in reader_finetune
    files = [f for f in files if int(f[1:].split("-")[0].split(".")[0]) % 20 != 0]
    if a.page_out:
        # a test slice of the set: the pages with (page // DIV) % MOD in R stay out
        dv, md, rs = a.page_out.split(":")
        rs = {int(x) for x in rs.split(",")}
        files = [f for f in files
                 if (int(f[1:].split("-")[0].split(".")[0]) // int(dv)) % int(md) not in rs]
    if a.max_pages:
        files = files[:a.max_pages]
    st = Counter()
    out = open(a.out, "w")
    name = os.path.basename(os.path.normpath(a.synth))
    for i, f in enumerate(files):
        if i % n != k:
            continue
        page = int(f[1:].split("-")[0].split(".")[0])
        try:
            z = np.load(os.path.join(a.synth, "strips", f))
        except Exception:
            st["unreadable"] += 1
            continue
        for j, stf in enumerate(labels[page]["staves"]):
            if f"m{j}" not in z:
                st["strip_missing"] += 1
                continue
            maps = z[f"m{j}"]
            if maps.shape[2] > 2048:
                st["too_wide"] += 1
                continue
            if not strip_check(maps)[0]:
                st["staff_off"] += 1
                continue
            toks = stf["tokens"]
            bars, cur = [], []
            for t in toks:
                if t in ("<bos>", "<eos>") or t.startswith(("ctx:", "clef:", "key:", "time:")):
                    continue
                cur.append(t)
                if t == "|":
                    bars.append(cur)
                    cur = []
            use = [True] * len(bars)
            objs, cuts, tg, s = label_staff(maps, bars, use)
            st.update(s)
            st["rows"] += 1
            key = [name, stf.get("src", ""), f, j]
            out.write(json.dumps(staff_record(key, objs, cuts, tg, maps.shape[2],
                                              {"strip": "strips/" + f, "set": name}),
                                 sort_keys=True) + "\n")
    out.close()
    json.dump(dict(sorted(st.items())), open(a.out + ".stat.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(st.items()))))


def cmd_stats(a):
    tot = Counter()
    kinds = Counter()
    for f in a.files:
        for line in open(f):
            r = json.loads(line)
            for t in r["tg"]:
                if t is not None:
                    kinds[KINDS[t[0]]] += 1
        s = f + ".stat.json"
        if os.path.exists(s):
            tot.update(json.load(open(s)))
    print(json.dumps({"stat": dict(sorted(tot.items())), "kinds": dict(sorted(kinds.items()))},
                     indent=1))


# ---------------------------------------------------------------- assembly

def bar_decisions(objs, pr, bars="auto"):
    """[(x, is a bar boundary, confidence)] per barline candidate: the model's decision (kind
    "bar" against "false") when it has the class and bars != "all", else every candidate."""
    bar_model = pr["kind"].shape[1] > K_BAR and bars != "all"
    out = []
    for i, o in enumerate(objs):
        if o["typ"] != TYP_BAR:
            continue
        if bar_model:
            pb, pf = float(pr["kind"][i][K_BAR]), float(pr["kind"][i][0])
            p = pb / max(pb + pf, 1e-12)
            out.append((o["x"], p >= 0.5, max(p, 1 - p)))
        else:
            out.append((o["x"], True, 1.0))
    return out


def _voice_groups(objs, pr, mem, vce, pc):
    """the events of a bar with two voices.  mem: its kept candidates [(i, kind, conf)]; vce: the
    voice class per candidate.  Per voice class 0 (both voices: a chord on one stem), 1, 2 the
    chords among its heads (pairs linked with p > 0.5, as in a one-voice bar); a shared head
    (VCE_SHARED) is a head of the upper and of the lower voice; a rest is an event of its voice.
    -> [(x, members, voice)]; pc collects the pair confidences per candidate."""
    evs = []
    for v in (0, 1, 2):
        hs = [(i, k, c) for i, k, c in mem
              if k != "rest" and (int(vce[i]) == v or (v and int(vce[i]) == VCE_SHARED))]
        par = {i: i for i, _k, _c in hs}

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for a_ in range(len(hs)):
            for b_ in range(a_ + 1, len(hs)):
                i, j = hs[a_][0], hs[b_][0]
                if abs(objs[i]["x"] - objs[j]["x"]) > XSPAN * SP:
                    continue
                p = float(pr["pair"][i, j])
                if p > 0.5:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        par[max(ri, rj)] = min(ri, rj)
                for x in (i, j):
                    pc[x] = pc.get(x, 1.0) * max(p, 1 - p)
        groups = {}
        for i, k, c in hs:
            groups.setdefault(find(i), []).append((i, k, c))
        for g in groups.values():
            evs.append((float(np.mean([objs[i]["x"] for i, _k, _c in g])), g, v))
    for i, k, c in mem:
        if k == "rest":
            v = int(vce[i])
            evs.append((float(objs[i]["x"]), [(i, k, c)], v if v in (1, 2) else 0))
    return evs


def voice_order(bev, xs):
    """the events of a two-voice bar in x order (dicts with value, dots, tup, voice 0 / 1 / 2) and
    their x -> (the order the token format writes them in: by onset, the upper voice first;
    reasons why the bar cannot be written).  Onsets run per voice; an event of both voices
    (voice 0) must find the two voices at one onset ("voice_sync").  The onsets must agree with
    the print: a later onset is not left of an earlier one, one onset of the two voices stands
    in one column ("voice_order")."""
    on = {1: Fraction(0), 2: Fraction(0)}
    ons, why = [], []
    for e in bev:
        du = T.quarters(e["value"], e["dots"], e["tup"])
        v = e.get("voice", 0)
        if v:
            o = on[v]
            on[v] = o + du
        else:
            if on[1] != on[2] and "voice_sync" not in why:
                why.append("voice_sync")
            o = max(on[1], on[2])
            on[1] = on[2] = o + du
        ons.append(o)
    n = len(bev)
    order = sorted(range(n), key=lambda k: (ons[k], bev[k].get("voice", 0), xs[k]))
    bad = False
    for a in range(n):
        for b in range(n):
            if ons[a] < ons[b] and xs[a] > xs[b] + ORDER_TOL * SP:
                bad = True
            if a < b and ons[a] == ons[b] and abs(xs[a] - xs[b]) > XSPAN_COL * SP:
                bad = True
    if bad:
        why.append("voice_order")
    return order, why


def assemble(objs, cuts, pr, bar_q=None, conf_min=0.0, tie_rule=True, rest_rule=True, ties="auto",
             bars="auto", voices="auto"):
    """per-candidate probabilities (dict of numpy arrays [N, classes] + pair [N, N]; round 2 also
    tiep [N, 2 + NXT_M] over (no tie, staff end, the next heads nxt [N, NXT_M])) -> per bar
    {"toks": [...], "conf": float, "open": reason or None, "notes": [(x, conf)]}.

    bars: "model" = the bars run between the barline candidates the model calls bar boundaries
    (kind "bar" against "false"; each decision's probability goes into the confidence of the bars
    it bounds or splits), "all" = between every candidate (round 1), "auto" = model when the model
    has the class.  ties: "pair" = from the tie partner head (round 2), "flag" = the per-head tie
    flag (round 1), "flagpair" = whether a tie starts from the flag, where it goes from the
    partner head (p = p_flag * p(partner at the same position in the next event | a partner)),
    "auto" = pair when the model has it.
    tie_rule: pair: a tie is the probability of a partner head at the same staff position in the
    next event (after the staff's last event: of the staff's end), off = 1 - p(no tie);
    flag: round 1's rule (a tie whose next event is a rest or a note without the tied position
    is dropped, the staff's last note keeps its tie).  rest_rule: a bar of one whole rest is the
    full-bar rest r d1.  Bars: len(accepted cuts) + 1.

    Round 4, voices ("auto" = when the model has the voice class, "off" = never): a bar in which
    a kept candidate has a voice class other than 0 is a bar of two voices: chords per voice
    (_voice_groups), each event carries its voice mark, the tokens run in the order of the onsets
    (voice_order), a tie goes to the next event of the same voice.  Such a bar is open when the
    two voices do not have the same length ("voice_fill"), when an event of both voices does not
    find them at one onset ("voice_sync"), when the onsets contradict the x order
    ("voice_order"), or on the one-voice reasons.  A bar without such a candidate is built as
    before, by the same code."""
    tie_pair = "tiep" in pr and ties != "flag"
    tie_fp = tie_pair and ties == "flagpair"
    bdec = bar_decisions(objs, pr, bars)
    ucuts = [x for x, ok, _c in bdec if ok]
    nb = len(ucuts) + 1
    out = [{"ev": [], "conf": 1.0, "why": []} for _ in range(nb)]
    for x, ok, c in bdec:
        if ok:
            k = ucuts.index(x)
            out[k]["conf"] *= c
            out[k + 1]["conf"] *= c
        else:
            out[bar_index(x, ucuts)]["conf"] *= c
    kind = pr["kind"][:, :K_BAR].argmax(1)
    kp = pr["kind"][:, :K_BAR].max(1)
    notes = []
    for i, o in enumerate(objs):
        if o["typ"] == TYP_BAR:
            continue
        b = bar_index(o["x"], ucuts)
        k = KINDS[kind[i]]
        c = float(kp[i])
        if k in ("false", "grace"):
            out[b]["conf"] *= c
            continue
        if o["typ"] == TYP_REST and k != "rest" or o["typ"] == TYP_HEAD and k == "rest":
            out[b]["conf"] *= c
            continue
        notes.append((i, b, k, c))
    use_v = "vce" in pr and voices != "off"
    vce = pr["vce"].argmax(1) if use_v else None
    vbars = {b for i, b, _k, _c in notes if int(vce[i]) != 0} if use_v else set()
    # chords: pairs of note candidates of one bar linked with p > 0.5 (union-find)
    par = {i: i for i, _b, k, _c in notes if k != "rest"}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    pc = {}
    nn = [(i, b) for i, b, k, _c in notes if k != "rest" and b not in vbars]
    for a_ in range(len(nn)):
        for b_ in range(a_ + 1, len(nn)):
            i, bi = nn[a_]
            j, bj = nn[b_]
            if bi != bj or abs(objs[i]["x"] - objs[j]["x"]) > XSPAN * SP:
                continue
            p = float(pr["pair"][i, j])
            if p > 0.5:
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[max(ri, rj)] = min(ri, rj)
            for x in (i, j):
                pc[x] = pc.get(x, 1.0) * max(p, 1 - p)
    groups = {}
    for i, b, k, c in notes:
        if b in vbars:
            continue
        g = find(i) if k != "rest" else ("r", i)
        groups.setdefault((b, g), []).append((i, k, c))
    for (b, _g), mem in groups.items():
        xs = [objs[i]["x"] for i, _k, _c in mem]
        out[b]["ev"].append((float(np.mean(xs)), mem, 0))
    for b in sorted(vbars):
        out[b]["ev"] += _voice_groups(objs, pr, [(i, k, c) for i, bb, k, c in notes if bb == b],
                                      vce, pc)

    def norm_p(lv, k):
        return float(np.exp(lv[k] - np.logaddexp.reduce(lv)))
    built = []
    for b in range(nb):
        evs = sorted(out[b]["ev"], key=lambda t: t[0])
        bev, nconf = [], []
        conf = out[b]["conf"]
        for x, mem, voice in evs:
            ii = [i for i, _k, _c in mem]
            c = float(np.prod([cc for _i, _k, cc in mem]))
            if b in vbars:
                c *= float(np.prod([pr["vce"][i].max() for i in ii]))
            lv = np.log(pr["val"][ii] + 1e-9).sum(0)
            ld = np.log(pr["dots"][ii] + 1e-9).sum(0)
            lt = np.log(pr["tup"][ii] + 1e-9).sum(0)
            v, dt, tu = int(lv.argmax()), int(ld.argmax()), int(lt.argmax())
            c *= norm_p(lv, v) * norm_p(ld, dt) * norm_p(lt, tu)
            e = {"value": VAL_LIST[v], "dots": dt, "tup": tu}
            if voice:
                e["voice"] = voice
            if mem[0][1] == "rest":
                e["kind"] = "rest"
            else:
                heads, cand = [], []
                for i, k, _c in mem:
                    p0 = int(round(pos_of_y(objs[i]["y"]))) + int(pr["dpos"][i].argmax()) - DPOS
                    acc = ACC_LIST[int(pr["acc"][i].argmax())]
                    if b in vbars and voice == 2 and int(vce[i]) == VCE_SHARED:
                        # a shared head's accidental is written once, with the upper voice's event
                        # (the labels' convention: it holds for the position in both voices, and a
                        # lower voice tied into this head keeps its pitch)
                        acc = None
                    c *= float(pr["dpos"][i].max()) * float(pr["acc"][i].max()) * pc.get(i, 1.0)
                    heads.append((p0, acc))
                    cand.append((i, {p0, p0 + 1} if k == "note2" else {p0}))
                    if k == "note2":
                        heads.append((p0 + 1, None))
                # (an accidental is None or an int: sort by position, then no accidental first;
                # sorting the bare tuples crashed when two heads share a position, one without)
                heads = sorted(set(heads), key=lambda h: (h[0], h[1] is not None, h[1] or 0))
                if len({p for p, _a in heads}) != len(heads):
                    out[b]["why"].append("pos_clash")
                lti = np.log(pr["tie"][ii] + 1e-9).sum(0)
                lf = np.log(pr["ferm"][ii] + 1e-9).sum(0)
                e.update(kind="note", heads=heads, pos=heads[0][0], acc=heads[0][1],
                         tie=bool(lti.argmax()), ferm=bool(lf.argmax()), _c=cand)
                if tie_pair:
                    # round 2: the fermata decision's probability counts too (the tie's below)
                    c *= norm_p(lf, int(lf.argmax()))
            bev.append(e)
            nconf.append([round(x, 1), c])
            conf *= c
        if b in vbars:
            order, vwhy = voice_order(bev, [xc[0] for xc in nconf])
            bev, nconf = [bev[k] for k in order], [nconf[k] for k in order]
            out[b]["why"] += vwhy
        built.append([bev, nconf, conf])
    flat = [(b, k) for b in range(nb) for k in range(len(built[b][0]))]
    chains = {b: chain_next(built[b][0]) for b in vbars}

    def tie_next(n_):
        """the events a tie of flat event n_ can go to: the next event of its voice, in its bar
        or else the voice's first in the next bar that has events; None = the staff ends.  A bar
        of one voice: the next event, as before round 4."""
        b, k = flat[n_]
        if b in vbars and chains[b][0][k]:
            return [built[b][0][k2] for k2 in chains[b][0][k]]
        if b not in vbars and k + 1 < len(built[b][0]):
            return [built[b][0][k + 1]]
        b2 = next((bb for bb, _k in flat[n_ + 1:] if bb > b), None)
        if b2 is None:
            return None
        if b2 not in vbars:
            return [built[b2][0][0]]
        v = built[b][0][k].get("voice", 0)
        first = chains[b2][1]
        return [built[b2][0][k2] for k2 in sorted({first[x] for x in ((v,) if v else (1, 2))
                                                   if x in first})]
    if tie_pair:
        for n_, (b, k) in enumerate(flat):
            e = built[b][0][k]
            if e["kind"] != "note":
                continue
            nxl = tie_next(n_)
            pt = 0.0
            for i, ps in e["_c"]:
                P, J = pr["tiep"][i], pr["nxt"][i]
                if not tie_rule:
                    q = float(pr["tie"][i][1]) if tie_fp else 1.0 - float(P[0])
                    pt = max(pt, q)
                    continue
                if nxl is None:
                    q = float(P[1])
                elif not any(nx["kind"] == "note" for nx in nxl):
                    q = 0.0
                else:
                    tgt = {j for nx in nxl if nx["kind"] == "note" for j, qs in nx["_c"] if qs & ps}
                    q = float(sum(P[2 + s] for s, j in enumerate(J) if j >= 0 and int(j) in tgt))
                if tie_fp:
                    # flagpair: whether a tie starts here from the tie flag, where it goes from the
                    # partner head (its distribution over the partners, without "no tie")
                    q = float(pr["tie"][i][1]) * q / max(1e-9, 1.0 - float(P[0]))
                pt = max(pt, q)
            e["tie"] = pt > 0.5
            c = max(pt, 1.0 - pt)
            built[b][1][k][1] *= c
            built[b][2] *= c
    elif tie_rule:
        # round 1: a tie joins two notes of one pitch: a tie whose next event (in this bar or the
        # first of the next one) is a rest or a note without the tied staff position is a slur
        # read as a tie, and is dropped; the staff's last note keeps its tie (next system)
        fl = [built[b][0][k] for b, k in flat]
        for k, e in enumerate(fl):
            if e["kind"] != "note" or not e.get("tie") or k + 1 >= len(fl):
                continue
            nx = fl[k + 1]
            if nx["kind"] != "note" or not {p for p, _a in e["heads"]} & {p for p, _a in nx["heads"]}:
                e["tie"] = False
                e["tie_dropped"] = True
    for b in range(nb):
        bev, nconf, conf = built[b]
        if rest_rule and len(bev) == 1 and bev[0]["kind"] == "rest" and bev[0]["value"] == 1:
            # a bar of one whole rest is the full-bar rest, written r d1 whatever the metre (the
            # labels' rest_canon convention; a dot read beside it in a 3/2 or 6/4 bar is not one)
            bev[0]["dots"], bev[0]["tup"] = 0, 0
        toks = []
        for e in bev:
            e.pop("_c", None)
            toks += T.event_tokens(e)
        toks.append("|")
        evs_p = T.parse(["<bos>"] + toks)[3]
        bar = evs_p[0] if evs_p else []
        why = list(out[b]["why"])
        if not bar:
            why.append("empty")
        elif b in vbars and T.bar_fill(bar) is not None and T.bar_fill(bar) < 0:
            why.append("voice_fill")
        elif bar_q is not None:
            fill = T.bar_fill(bar)
            if fill is not None and fill != bar_q:
                why.append("fill")
        if conf < conf_min:
            why.append("conf")
        out[b] = {"toks": toks, "conf": round(conf, 5), "open": ",".join(why) or None,
                  "notes": [(x, round(c, 4)) for x, c in nconf]}
    return out


def next_staff(rows):
    """{(src, id, j): (src, id, j) of the next system's staff of the same part} where the label
    rows know it: NBA rows (voice, mvt, bar numbers) by the next bar number; Haydn part books
    (rows with a unit) the next staff of the page, or the first staff of the next page."""
    out = {}
    by = {}
    for r in rows:
        k = (r.get("src"), r["id"], r["j"])
        if r.get("unit"):
            by.setdefault(("u", r.get("src")), []).append(k)
        elif r.get("bars"):
            by.setdefault(("b", r.get("src"), r.get("mvt"), r.get("voice")), {})[r["bars"][0]["bar"]] = (k, r)
    for g, v in by.items():
        if g[0] == "u":
            ks = set(v)
            for src, pid, j in v:
                n = (src, pid, j + 1)
                pi = page_index(pid)
                if n not in ks and pi is not None:
                    n = (src, pid[:len(pid) - len(pid.rsplit("-", 1)[-1])] + "%03d" % (pi + 1), 0)
                if n in ks:
                    out[(src, pid, j)] = n
        else:
            for _b, (k, r) in v.items():
                nb = r["bars"][-1]["bar"] + 1
                if nb in v:
                    out[k] = v[nb][0]
    return out


def carry_ties(new, nxt, clefs):
    """a tie on a staff's last note leaves the staff: it is carried to the next system's first
    note where that staff is read (nxt, the head reader's reading in new) and its clef known
    (clefs: {key: clef}, e.g. from M9's reading): kept when that first event is a note with a head
    on the tied pitch step, dropped (a slur) when it is a rest or has none.  new: {key: staves
    record with "rd"}, changed in place.  -> Counter of what was done."""
    st = Counter()
    for k, x in new.items():
        toks = x["rd"]
        bars = [i for i, t in enumerate(toks) if t == "|"]
        if not bars or bars[-1] < 1 or toks[bars[-1] - 1] != "~":
            continue
        st["end_ties"] += 1
        n = nxt.get(k)
        if n is None or n not in new or clefs.get(k) not in T.CLEF_BOTTOM or \
                clefs.get(n) not in T.CLEF_BOTTOM:
            st["unknown"] += 1
            continue
        lo = bars[-2] + 1 if len(bars) > 1 else 0
        ev = (T.parse(["<bos>"] + [t for t in toks[lo:bars[-1] + 1] if t not in ("<bos>",)])[3] or [[]])[0]
        nb = (T.parse(["<bos>"] + [t for t in new[n]["rd"] if t not in ("<bos>", "<eos>")])[3] or [[]])
        if not ev or not nb or not nb[0]:
            st["unknown"] += 1
            continue
        steps = {T.CLEF_BOTTOM[clefs[k]] + p for p, _a in (ev[-1].get("heads") or [(ev[-1]["pos"], None)])}
        f = nb[0][0]
        nsteps = set() if f["kind"] == "rest" else \
            {T.CLEF_BOTTOM[clefs[n]] + p for p, _a in (f.get("heads") or [(f["pos"], None)])}
        if steps & nsteps:
            st["kept"] += 1
        else:
            x["rd"] = toks[:bars[-1] - 1] + toks[bars[-1]:]
            st["dropped"] += 1
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard", default="0/1")
    b.add_argument("--exclude-mvts", default="")
    b.add_argument("--pages-mod", default="")
    b.add_argument("--bwv-text", default="",
                   help="the checked BWV 248 text dir: the label bars' ties replaced by the text's "
                   "(NBA / BWV rows; headread_text)")
    b.set_defaults(fn=cmd_build)
    b = sub.add_parser("build-synth")
    b.add_argument("--synth", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard", default="0/1")
    b.add_argument("--max-pages", type=int, default=0)
    b.add_argument("--page-out", default="",
                   help="DIV:MOD:R[,R]: leave out the pages with (page // DIV) %% MOD in R (a test slice)")
    b.set_defaults(fn=cmd_build_synth)
    b = sub.add_parser("stats")
    b.add_argument("files", nargs="+")
    b.set_defaults(fn=cmd_stats)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
