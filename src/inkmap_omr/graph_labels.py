#!/usr/bin/env python3
"""Learned notation graph, part 2: graph LABELS from bar token labels, and the training set.

Real label sets give bar token sequences per staff strip (reader_real / reader_orchlabels /
reader_n9 rows), synthetic sets the exact tokens of every staff (reader_data gen/maps:
labels-*.jsonl + strips p<page>-<v>.npz, only pages whose staves were all found).  Neither
carries primitive positions.  A bar gets graph labels only where its tokens can be matched to
the detected primitives without ambiguity:

  bar count   the staff's barline cut (graph_nodes.bars) gives the label's number of bars
  heads       the label's heads (grace heads included, each event's heads bottom up) equal the
              detected heads ordered by x column (heads within 0.6 spaces), then position,
              position for position; one detected head too many is allowed when removing
              exactly one head makes them equal (that head: "not a head")
  rests       as many rest nodes as rests (one extra allowed as above: "not a rest")
  order       the events ordered by x are the label's events in order
  no v1/v2, no "?" flags, no small (cue) notes in the bar

Then every relation of the bar is labelled from the truth by geometry: the stem nearest the
head's side is its stem when its value has one (else every candidate stem is negative), the
beam (or else flag) the stem's far end touches carries the stem's number of beams, the nearest
accidental of the printed kind, the nearest dot right of the head, the arc starting at the
head when the event is tied (single heads; tied chords leave their arcs unlabelled), heads of
one event are one chord, the largest script over a fermata event is a fermata.  A pair whose
truth cannot be told this way (two stems equally near, a stem touching two beams, no candidate
of the printed kind) is left out; it is counted, as is every bar left out and why.

Usage:
  graph_labels.py build --real DIR[:SRC[:split]] ... --syn DIR ... --out DIR [--shard K/N]
       [--keep-neg F] [--max-staves N]
  graph_labels.py stat --out DIR
Splits: "train" (default; NBA/BWV rows of held-out movements 1/5/12/23 and the tune-sharing
9/17/64 are refused), "hparts-train" (Haydn parts: rows whose page number % 4 is 0 or 2; round 1
trained on % 4 != 1, round 2 also keeps out the fresh gate % 4 == 3).

Round 2: every head-arc pair is labelled twice, as head_tie (crop at the arc's start) and as
tie_end (crop at its end), with the same target.  --hay-text DIR (the Peters text on the parts
line, one <part>.jsonl per part): a Haydn label tie on a bar's last note is left out (counted,
pairs_left_head_tie_text) when the text's next bar is "agreed" (Peters = Breitkopf parts) and
starts with no note of the tied note's pitch: the text forbids it (the Haydn tie labels come
from reader v4's constrained decoding, which may write a tie wherever the next bar has no
target; the text itself has no tie marks, so a missing tie cannot be told from it).
--bwv-text DIR (the checked BWV 248 text: <mvt>/voices/<part>.json, <mvt>/orch/orch.json): the
NBA / BWV label ties are replaced by the text's (text_ties): the labels come from reader v4's
constrained decoding, which leaves out most ties over a barline (training rows nbaorch4-rv:
the text ties 2,136 bar-final notes, the labels 830 of them; NBA heldout4: 388 / 165).
"""
import argparse
import glob
import json
import os
import sys
import zlib
from collections import Counter

import numpy as np

from . import reader_tokens as T
from . import graph_nodes as G

HELDOUT = {1, 5, 12, 23, 14, 21, 28, 46}    # round 4 (23 Dec 2026): + the bench movements 14 / 21 / 28 / 46
TUNE_SHARED = {9, 17, 64}
COL = 0.6 * G.PX_SP
ACC_SUB = {1: "#", -1: "b", 0: "n", 2: "x"}
BEAMS = {8: 1, 16: 2, 32: 3, 64: 4}


def split_bar_tokens(toks):
    bars, cur = [], []
    for t in toks:
        if t in ("<bos>", "<pad>") or t.startswith(("ctx:", "clef:", "key:", "time:")):
            continue
        if t == "<eos>":
            break
        cur.append(t)
        if t == "|":
            bars.append(cur)
            cur = []
    return bars


def head_columns(heads):
    """detected heads -> ordered as the tokens order them: x columns (centres within COL
    of the column's last head), left to right, bottom up inside a column."""
    hs = sorted(heads, key=lambda d: (d["cx"], -d["cy"]))
    cols = []
    for h in hs:
        if cols and h["cx"] - cols[-1][-1]["cx"] <= COL:
            cols[-1].append(h)
        else:
            cols.append([h])
    out = []
    for c in cols:
        out += sorted(c, key=lambda d: (d["pos"], d["cx"]))
    return out


def label_heads(events):
    """[(event index, head index or -1 for a grace, pos, acc, is grace)] in token order."""
    out = []
    for ei, e in enumerate(events):
        for g in e.get("graces") or []:
            out.append((ei, -1, g["pos"], g.get("acc"), True))
        if e["kind"] == "note":
            for hi, (pos, acc) in enumerate(e["heads"]):
                out.append((ei, hi, pos, acc, False))
    return out


def _match_seq(lab_pos, det, key="pos"):
    """det nodes whose `key` sequence equals lab_pos -> (det list, spurious node or None) or
    None; one extra detected node allowed when exactly one removal fits."""
    dp = [d[key] for d in det]
    if dp == lab_pos:
        return det, None
    if len(det) == len(lab_pos) + 1:
        fits = [k for k in range(len(det)) if dp[:k] + dp[k + 1:] == lab_pos]
        if len(fits) == 1:
            k = fits[0]
            return det[:k] + det[k + 1:], det[k]
    return None


CV_SPAN = 3.0 * G.PX_SP          # the heads of one onset of a cv bar lie within this width


def match_bar_cv(events, nds_bar, cols):
    """a bar of a cv row (reader_cv: chords / two voices written from the text; cols = per onset
    the indices of its events): the detected heads in x order, taken onset by onset, must be
    exactly the onset's staff positions (no head left over, none missing; two heads of one
    onset on one staff position: no match).  Rests are not matched (the text has none).
    -> (assign, [], reason or None); assign[node]["col"] = the onset's index."""
    heads = sorted([d for d in nds_bar if d["kind"] == "head" and G._in_staff(d)],
                   key=lambda d: (d["cx"], -d["cy"], d["i"]))
    assign, k = {}, 0
    for ci, col in enumerate(cols):
        want = sorted((pos, ei, hi) for ei in col for hi, (pos, _a) in enumerate(events[ei]["heads"]))
        if len({w[0] for w in want}) != len(want):
            return None, None, "cv_unison"
        got = sorted(heads[k:k + len(want)], key=lambda d: (d["pos"], d["cx"], d["i"]))
        k += len(want)
        if len(got) != len(want) or [d["pos"] for d in got] != [w[0] for w in want] or \
                max(d["cx"] for d in got) - min(d["cx"] for d in got) > CV_SPAN:
            return None, None, "heads"
        for d, (_pos, ei, hi) in zip(got, want):
            assign[d["i"]] = {"ev": ei, "head": hi, "grace": False, "acc": None, "col": ci}
    if k != len(heads):
        return None, None, "heads"
    return assign, [], None


def match_bar(events, nds_bar):
    """-> (assign dict node index -> info, spurious node indices, reason or None)."""
    lh = label_heads(events)
    heads = [d for d in nds_bar if d["kind"] == "head" and G._in_staff(d)]
    det = head_columns(heads)
    m = _match_seq([x[2] for x in lh], det)
    if m is None:
        return None, None, "heads"
    det_h, sp_h = m
    rests_l = [ei for ei, e in enumerate(events) if e["kind"] == "rest"]
    rests_d = sorted([d for d in nds_bar if d["kind"] == "rest" and G._in_staff(d)],
                     key=lambda d: d["cx"])
    for d in rests_d:
        d["_one"] = 0
    mr = _match_seq([0] * len(rests_l), rests_d, key="_one")
    if mr is None:
        return None, None, "rests"
    det_r, sp_r = mr
    assign = {}
    ev_x = {}
    for (ei, hi, pos, acc, grace), d in zip(lh, det_h):
        assign[d["i"]] = {"ev": ei, "head": hi, "grace": grace, "acc": acc}
        if not grace:
            ev_x.setdefault(ei, []).append(d["cx"])
    for ei, d in zip(rests_l, det_r):
        assign[d["i"]] = {"ev": ei, "rest": True}
        ev_x[ei] = [d["cx"]]
    xs = [np.mean(ev_x[ei]) for ei in range(len(events)) if ei in ev_x]
    if len(xs) != len(events) or any(b < a - 0.5 * G.PX_SP for a, b in zip(xs, xs[1:])):
        return None, None, "order"
    spur = [d["i"] for d in (sp_h, sp_r) if d is not None]
    return assign, spur, None


def _near_side(h, s):
    return min(abs(s["cx"] - h["x0"]), abs(s["cx"] - h["x1"]))


def _touch(a, b, tol=1):
    dx, dy = G._box_gap(a, b)
    return dx <= tol and dy <= tol


TIE_RELS = ("head_tie", "tie_end")


def _stem_beam_samples(s, n, by_i, cb, st, out):
    """the samples of one stem with n beam lines / flags (bar_samples), appended to out."""
    out.append(("stem_nbeam", s, -1, n))
    sb = [by_i[b] for b in cb.get("stem_beam", {}).get(s, [])]
    sf = [by_i[b] for b in cb.get("stem_flag", {}).get(s, [])]
    if n == 0:
        out += [("stem_beam", s, b["i"], 0) for b in sb]
        out += [("stem_flag", s, f["i"], 0) for f in sf]
        return
    tb = [b for b in sb if _touch(by_i[s], b)]
    tf = [f for f in sf if _touch(by_i[s], f)]
    nl = {b["i"]: G.beam_lines(by_i[s], b) for b in tb}
    if len(tb) == 1:
        out += [("stem_beam", s, b["i"], n if b is tb[0] else 0) for b in sb]
        out += [("stem_flag", s, f["i"], 0) for f in sf if f not in tf]
    elif len(tb) > 1 and (len(tb) == n or sum(nl.values()) == n):
        per = {b["i"]: 1 for b in tb} if len(tb) == n else nl
        out += [("stem_beam", s, b["i"], per.get(b["i"], 0)) for b in sb]
        out += [("stem_flag", s, f["i"], 0) for f in sf if f not in tf]
    elif not tb and len(tf) == 1:
        out += [("stem_flag", s, f["i"], n if f is tf[0] else 0) for f in sf]
        out += [("stem_beam", s, b["i"], 0) for b in sb]
    else:
        st["pairs_left_stem_beam"] += 1


def bar_samples(events, nds, lo, hi, cands, st, tie_skip=None, tie_text=None, cv=None):
    """labelled samples [(rel, a, b, target)] of one matched bar, or None (bar left out; the
    reason is counted in st).  tie_skip: event indices whose tie pairs are left out; tie_text:
    {event index: tied} from the text, replacing the label's tie.  cv: the bar of a cv row
    (reader_cv), per onset the indices of its events: no accidental, tie, rest and fermata
    samples (the text does not give them), no dot samples for a head with another head of its
    onset a step away, and no chord sample for two heads of one onset whose events have the same
    length (one stem or two: not known)."""
    bar_nodes = [d for d in nds if lo <= d["cx"] <= hi]
    if cv is not None:
        if any(e["kind"] != "note" or e.get("graces") for e in events):
            st["bars_left_cv_form"] += 1
            return None
        assign, spur, why = match_bar_cv(events, bar_nodes, cv)
    else:
        assign, spur, why = match_bar(events, bar_nodes)
    if assign is None:
        st[f"bars_left_{why}"] += 1
        return None
    by_i = {d["i"]: d for d in nds}
    in_bar = {d["i"] for d in bar_nodes}
    out = []
    ev_of = {i: a["ev"] for i, a in assign.items() if not a.get("rest")}
    # candidate pairs of this bar, by relation and by first node
    cb = {}
    for rel, a, b in cands:
        if a in in_bar:
            cb.setdefault(rel, {}).setdefault(a, []).append(b)

    def value_of(i):
        a = assign[i]
        e = events[a["ev"]]
        if a.get("grace"):
            g = [g for g in e["graces"]]
            return g[0]["value"] if g else 8
        return e["value"]

    stem_of = {}
    for i, a in assign.items():
        if a.get("rest"):
            continue
        h = by_i[i]
        cs = [by_i[s] for s in cb.get("head_stem", {}).get(i, [])]
        v = value_of(i)
        if v in (0, 1):
            out += [("head_stem", i, s["i"], 0) for s in cs]
            continue
        if not cs:
            st["pairs_left_head_stem_none"] += 1
            continue
        cs = sorted(cs, key=lambda s: (_near_side(h, s), s["i"]))
        if len(cs) > 1 and _near_side(h, cs[1]) - _near_side(h, cs[0]) < 1.5:
            st["pairs_left_head_stem_tie"] += 1
            continue
        stem_of[i] = cs[0]["i"]
        out += [("head_stem", i, s["i"], int(s is cs[0])) for s in cs]
    # beams / flags per stem
    stem_val = {}
    for i, s in stem_of.items():
        stem_val.setdefault(s, set()).add(value_of(i))
    for s, vals in stem_val.items():
        if len(vals) != 1:
            st["pairs_left_stem_values"] += 1
            continue
        _stem_beam_samples(s, BEAMS.get(next(iter(vals)), 0), by_i, cb, st, out)
    # spurious stems inside the bar that no matched head took: no beams / flags of a note
    taken = set(stem_of.values())
    for s in [d for d in bar_nodes if d["kind"] == "stem" and d["i"] not in taken]:
        near_head = any(s["i"] in cb.get("head_stem", {}).get(i, []) for i in assign)
        if not near_head:
            out += [("stem_beam", s["i"], b, 0) for b in cb.get("stem_beam", {}).get(s["i"], [])]
            out += [("stem_flag", s["i"], b, 0) for b in cb.get("stem_flag", {}).get(s["i"], [])]
    # accidentals, dots, ties
    for i, a in assign.items():
        if a.get("rest"):
            continue
        h = by_i[i]
        e = events[a["ev"]]
        ca = [by_i[x] for x in cb.get("head_acc", {}).get(i, [])]
        if cv is not None:
            pass
        elif a["acc"] is None:
            out += [("head_acc", i, x["i"], 0) for x in ca]
        else:
            want = ACC_SUB.get(a["acc"])
            ok = sorted([x for x in ca if G.acc_kind(x) == want],
                        key=lambda x: (abs(x["cy"] - h["cy"]) + 0.5 * max(0, h["x0"] - x["x1"]), x["i"]))
            if not ok:
                st["pairs_left_head_acc_none"] += 1
            else:
                out += [("head_acc", i, x["i"], int(x is ok[0])) for x in ca]
        cd = [by_i[x] for x in cb.get("head_dot", {}).get(i, [])]
        dots = 0 if a.get("grace") else e.get("dots", 0)
        if cv is not None and any(j != i and b["col"] == a["col"] and
                                  abs(by_i[j]["pos"] - h["pos"]) <= 1 for j, b in assign.items()):
            st["pairs_left_head_dot_cv"] += 1
        elif not dots:
            out += [("head_dot", i, x["i"], 0) for x in cd]
        else:
            ok = sorted([x for x in cd if abs(x["cy"] - h["cy"]) <= 0.8 * G.PX_SP],
                        key=lambda x: (x["cx"], x["i"]))
            if not ok:
                st["pairs_left_head_dot_none"] += 1
            else:
                pos_ = set(x["i"] for x in ok[:dots])
                out += [("head_dot", i, x["i"], int(x["i"] in pos_)) for x in cd]
        ct = [by_i[x] for x in cb.get("head_tie", {}).get(i, [])]
        tied = e.get("tie") and not a.get("grace")
        if tie_text is not None and not a.get("grace") and a["head"] == 0:
            tt = tie_text.get(a["ev"])
            if tt is None:
                st["ties_text_unknown_ev"] += 1
            else:
                st[f"ties_text_{'same' if bool(tt) == bool(tied) else 'flip_to_tie' if tt else 'flip_to_none'}"] += 1
                tied = tt
        if cv is not None:
            pass
        elif tie_skip is not None and a["ev"] in tie_skip:
            st["pairs_left_head_tie_text"] += 1
        elif not tied:
            out += [(rel, i, x["i"], 0) for x in ct for rel in TIE_RELS]
        elif len(e["heads"]) > 1:
            st["pairs_left_head_tie_chord"] += 1
        else:
            ok = sorted([x for x in ct if abs(x["ly"] - h["cy"]) <= 1.3 * G.PX_SP
                         and x["lx"] - h["x1"] <= 1.5 * G.PX_SP],
                        key=lambda x: (abs(x["lx"] - h["x1"]) + abs(x["ly"] - h["cy"]), x["i"]))
            if not ok:
                st["pairs_left_head_tie_none"] += 1
            else:
                out += [(rel, i, x["i"], int(x is ok[0])) for x in ct for rel in TIE_RELS]
    # chords
    def same_len(i, j):
        a, b = events[ev_of[i]], events[ev_of[j]]
        return (a["value"], a["dots"], a["tup"]) == (b["value"], b["dots"], b["tup"])
    for i in ev_of:
        for j in cb.get("head_head", {}).get(i, []):
            if j in ev_of:
                if cv is not None and ev_of[i] != ev_of[j] and \
                        assign[i]["col"] == assign[j]["col"] and same_len(i, j):
                    st["pairs_left_head_head_cv"] += 1
                    continue
                out.append(("head_head", i, j, int(ev_of[i] == ev_of[j]
                                                     and not assign[i]["grace"]
                                                     and not assign[j]["grace"])))
    # rests
    for i, a in assign.items():
        if not a.get("rest"):
            continue
        e = events[a["ev"]]
        out.append(("rest_val", i, -1, G.REST_VALUES.index(e["value"])))
        r = by_i[i]
        cd = [by_i[x] for x in cb.get("rest_dot", {}).get(i, [])]
        if not e.get("dots"):
            out += [("rest_dot", i, x["i"], 0) for x in cd]
        else:
            ok = sorted(cd, key=lambda x: (abs(x["cy"] - r["cy"]) + abs(x["x0"] - r["x1"]), x["i"]))
            if ok:
                out += [("rest_dot", i, x["i"], int(x is ok[0])) for x in cd]
            else:
                st["pairs_left_rest_dot_none"] += 1
    for i in spur:
        d = by_i[i]
        out.append(("rest_val", i, -1, 0) if d["kind"] == "rest" else ("head_kind", i, -1, 2))
    # node attributes of heads
    for i, a in assign.items():
        if a.get("rest"):
            continue
        e = events[a["ev"]]
        out.append(("head_kind", i, -1, 1 if a["grace"] else 0))
        out.append(("head_t3", i, -1, int(bool(e.get("tup")) and not a["grace"])))
    # fermatas
    if cv is not None:
        return out
    scripts = [d for d in bar_nodes if d["kind"] == "script"]
    ferm = [ei for ei, e in enumerate(events) if e.get("ferm")]
    fpos = set()
    for ei in ferm:
        hx = [by_i[i] for i, a in assign.items() if a["ev"] == ei]
        if not hx:
            continue
        x0 = min(d["x0"] for d in hx) - G.PX_SP
        x1 = max(d["x1"] for d in hx) + G.PX_SP
        c = sorted([s for s in scripts if s["x1"] >= x0 and s["x0"] <= x1],
                   key=lambda s: (-s["area"], s["i"]))
        if c:
            fpos.add(c[0]["i"])
        else:
            st["pairs_left_fermata_none"] += 1
    if ferm and len(fpos) != len(ferm):
        out += [("script_ferm", s, -1, 1) for s in fpos]
    else:
        out += [("script_ferm", s["i"], -1, int(s["i"] in fpos)) for s in scripts]
    return out

# ---- round 5: two-voice bars from the generator's truth (reader_data.truth2) ----

def _fr(x):
    from fractions import Fraction
    return Fraction(x)


def tokens_truth2(events):
    """the truth2 form of a parsed two-voice bar of a generated staff whose label has none (the
    generator's usual two-voice staves: v1 = stems up, v2 = stems down, an event without a voice
    mark = both voices on one stem / a shared rest); onsets as reader_tokens.to_voices.  None for
    a bar with grace notes."""
    from fractions import Fraction
    on = {1: Fraction(0), 2: Fraction(0)}
    tb = {"notes": [], "rests": []}
    for e in events:
        if e.get("graces"):
            return None
        v = e.get("voice", 0)
        vs = (v,) if v else (1, 2)
        o = max(on[x] for x in vs)
        if e["kind"] == "rest":
            tb["rests"].append({"on": str(o), "v": v, "value": e["value"], "dots": e.get("dots", 0),
                                "full": e["value"] == 1 and not e.get("dots")})
        else:
            tb["notes"].append({"on": str(o), "v": v, "value": e["value"], "dots": e.get("dots", 0),
                                "tie": bool(e.get("tie")), "ferm": bool(e.get("ferm")), "tup": e.get("tup", 0),
                                "stem": {0: "auto", 1: "up", 2: "down"}[v],
                                "heads": [{"pos": p_, "acc": a_} for p_, a_ in e.get("heads") or [(e["pos"], e["acc"])]]})
        for x in vs:
            on[x] = o + T.quarters(e["value"], e.get("dots", 0), e.get("tup", 0))
    return tb


def match_bar_two(tb, nds_bar):
    """a two-voice bar of a generated staff against its truth (reader_data.truth2: notes {on, v,
    value, dots, tie, stem, heads [{pos, acc}]}, rests {on, v, value, dots, full}): the detected
    heads in x order, taken onset by onset, must be the onset's staff positions (span <= CV_SPAN,
    none left over, none missing).  Two notes of one onset on one staff position (a unison) are
    one head (merged) or two heads side by side: both forms are tried, the bar matches when
    exactly one assignment of the whole bar fits.  Rests: as many rest nodes as rests, in x order
    (two of one onset: the upper = the upper voice's).
    -> (heads [(node, [(note index, head index)])], rests [(node, rest index)], None) or
    (None, None, reason)."""
    notes, rests = tb["notes"], tb["rests"]
    heads = sorted([d for d in nds_bar if d["kind"] == "head" and G._in_staff(d)],
                   key=lambda d: (d["cx"], -d["cy"], d["i"]))
    ons = sorted({_fr(n["on"]) for n in notes})
    want = [sorted((h["pos"], ni, hi) for ni, n in enumerate(notes) if _fr(n["on"]) == o
                   for hi, h in enumerate(n["heads"])) for o in ons]
    sols = []

    def take(got, w, merged):
        """the heads `got` (one onset) -> [(node, owners)] or None."""
        got = sorted(got, key=lambda d: (d["pos"], d["cx"], d["i"]))
        if merged:
            byp = {}
            for pos, ni, hi in w:
                byp.setdefault(pos, []).append((ni, hi))
            if [d["pos"] for d in got] != sorted(byp):
                return None
            return [(d, byp[d["pos"]]) for d in got]
        if [d["pos"] for d in got] != [x[0] for x in w]:
            return None
        return [(d, [(ni, hi)]) for d, (_p, ni, hi) in zip(got, w)]

    def rec(oi, k, acc):
        if len(sols) > 1:
            return
        if oi == len(want):
            if k == len(heads):
                sols.append(acc)
            return
        w = want[oi]
        n_m = len({x[0] for x in w})
        for n, merged in ((len(w), False),) + (((n_m, True),) if n_m != len(w) else ()):
            got = heads[k:k + n]
            if len(got) != n or max(d["cx"] for d in got) - min(d["cx"] for d in got) > CV_SPAN:
                continue
            t = take(got, w, merged)
            if t is not None:
                rec(oi + 1, k + n, acc + t)
    rec(0, 0, [])
    if len(sols) != 1:
        return None, None, "heads" if not sols else "heads_ambiguous"
    rl = sorted(range(len(rests)), key=lambda i: (_fr(rests[i]["on"]), rests[i]["v"]))
    rd = sorted([d for d in nds_bar if d["kind"] == "rest" and G._in_staff(d)], key=lambda d: (d["cx"], d["i"]))
    if len(rl) != len(rd):
        return None, None, "rests"
    # two rests of one onset: the upper node is the upper voice's
    k = 0
    while k + 1 < len(rl):
        if _fr(rests[rl[k]]["on"]) == _fr(rests[rl[k + 1]]["on"]):
            a, b = sorted(rd[k:k + 2], key=lambda d: (d["cy"], d["i"]))
            rd[k], rd[k + 1] = a, b
            k += 2
        else:
            k += 1
    # order: a later onset does not stand left of an earlier one (full-bar rests are centred: not checked)
    xs = [(_fr(notes[own[0][0]]["on"]), d["cx"]) for d, own in sols[0]] + \
         [(_fr(rests[i]["on"]), d["cx"]) for i, d in zip(rl, rd) if not rests[i].get("full")]
    xs.sort()
    far, cur_o, cur_x = None, None, None            # the rightmost x of the earlier onsets
    for o, x in xs:
        if o != cur_o:
            if cur_x is not None:
                far = cur_x if far is None else max(far, cur_x)
            cur_o, cur_x = o, x
        cur_x = max(cur_x, x)
        if far is not None and x < far - CV_SPAN:
            return None, None, "order"
    return sols[0], list(zip(rd, rl)), None


def _stem_way(s, cy):
    """the stem's direction seen from a row: "up", "down" or None."""
    up, down = cy - s["y0"], s["y1"] - cy
    if up > down + 0.5 * G.PX_SP:
        return "up"
    if down > up + 0.5 * G.PX_SP:
        return "down"
    return None


def bar_samples_two(tb, nds, lo, hi, cands, st):
    """labelled samples of a two-voice bar from its truth (match_bar_two), or None.  As
    bar_samples, with the truth's voices: a head's stem is the candidate stem that leaves its
    note's heads in the note's direction (v 0: the nearest, as in one voice); a merged unison
    head has two stems, one per voice, each with its own voice's beams / flags; heads of two
    notes of one onset are no chord; left out (counted): the dot pairs of a head with another
    dotted head of its onset within two positions, the accidental pairs of a head with another
    head of its onset carrying the same kind within two positions, the tie pairs of chords, of
    merged unisons with a tie and of a head with another tied head of its onset within two
    positions."""
    bar_nodes = [d for d in nds if lo <= d["cx"] <= hi]
    hm, rm, why = match_bar_two(tb, bar_nodes)
    if hm is None:
        st[f"bars_left_two_{why}"] += 1
        return None
    notes, rests = tb["notes"], tb["rests"]
    by_i = {d["i"]: d for d in nds}
    in_bar = {d["i"] for d in bar_nodes}
    cb = {}
    for rel, a, b in cands:
        if a in in_bar:
            cb.setdefault(rel, {}).setdefault(a, []).append(b)
    out = []
    own = {d["i"]: o for d, o in hm}                  # head node -> [(note, head)]
    note_cy = {}
    for d, o in hm:
        for ni, _hi in o:
            note_cy.setdefault(ni, []).append(d["cy"])
    note_cy = {ni: float(np.mean(v)) for ni, v in note_cy.items()}
    col = {i: _fr(notes[o[0][0]]["on"]) for i, o in own.items()}
    # a unison printed as two heads side by side: which head is whose is told by the stems (the
    # stem of an up note stands at its head's right edge, of a down note at its left edge)
    for i in sorted(own):
        for j in sorted(own):
            if i < j and col[i] == col[j] and by_i[i]["pos"] == by_i[j]["pos"]:
                L, R = sorted((by_i[i], by_i[j]), key=lambda d: (d["cx"], d["i"]))
                votes = set()
                for ni in (own[i][0][0], own[j][0][0]):
                    way = notes[ni]["stem"]
                    if notes[ni]["value"] in (0, 1) or way == "auto":
                        continue
                    ss = [by_i[x] for x in set(cb.get("head_stem", {}).get(i, []) + cb.get("head_stem", {}).get(j, []))
                          if _stem_way(by_i[x], L["cy"]) == way]
                    if len(ss) != 1:
                        continue
                    e = "x1" if way == "up" else "x0"
                    dl, dr = abs(ss[0]["cx"] - L[e]), abs(ss[0]["cx"] - R[e])
                    if abs(dl - dr) >= 1.5:
                        votes.add((L["i"] if dl < dr else R["i"], ni))
                heads_of = {h for h, _n in votes}
                if not votes or len(heads_of) != len(votes) or len({n_ for _h, n_ in votes}) != len(votes):
                    st["bars_left_two_unison_side"] += 1
                    return None
                both = {own[i][0][0]: own[i][0], own[j][0][0]: own[j][0]}
                for h_, ni in votes:
                    other = j if h_ == i else i
                    on_ = next(n_ for n_ in both if n_ != ni)
                    own[h_], own[other] = [both[ni]], [both[on_]]
    # stems
    stem_val, taken = {}, set()
    for i, o in own.items():
        h = by_i[i]
        cs = [by_i[s] for s in cb.get("head_stem", {}).get(i, [])]
        need = [ni for ni, _hi in o if notes[ni]["value"] not in (0, 1)]
        if not need:
            out += [("head_stem", i, s["i"], 0) for s in cs]
            continue
        pos_s, ok = {}, True
        for ni in need:
            way = notes[ni]["stem"]
            c = [s for s in cs if way == "auto" or _stem_way(s, note_cy[ni]) == way]
            c.sort(key=lambda s: (_near_side(h, s), s["i"]))
            if not c:
                st["pairs_left_head_stem_none"] += 1
                ok = False
            elif len(c) > 1 and _near_side(h, c[1]) - _near_side(h, c[0]) < 1.5:
                st["pairs_left_head_stem_tie"] += 1
                ok = False
            else:
                pos_s[c[0]["i"]] = ni
        if not ok or len(pos_s) != len(need):
            continue
        out += [("head_stem", i, s["i"], int(s["i"] in pos_s)) for s in cs]
        for s, ni in pos_s.items():
            stem_val.setdefault(s, set()).add(notes[ni]["value"])
            taken.add(s)
    for s, vals in stem_val.items():
        if len(vals) != 1:
            st["pairs_left_stem_values"] += 1
            continue
        _stem_beam_samples(s, BEAMS.get(next(iter(vals)), 0), by_i, cb, st, out)
    for s in [d for d in bar_nodes if d["kind"] == "stem" and d["i"] not in taken]:
        if not any(s["i"] in cb.get("head_stem", {}).get(i, []) for i in own):
            out += [("stem_beam", s["i"], b, 0) for b in cb.get("stem_beam", {}).get(s["i"], [])]
            out += [("stem_flag", s["i"], b, 0) for b in cb.get("stem_flag", {}).get(s["i"], [])]
    # accidentals, dots, ties
    def near(i, f):
        """another head of i's onset within two positions for which f(owners) holds."""
        return any(j != i and col[j] == col[i] and abs(by_i[j]["pos"] - by_i[i]["pos"]) <= 2 and f(own[j])
                   for j in own)
    for i, o in own.items():
        h = by_i[i]
        accs = [notes[ni]["heads"][hi]["acc"] for ni, hi in o if notes[ni]["heads"][hi]["acc"] is not None]
        ca = [by_i[x] for x in cb.get("head_acc", {}).get(i, [])]
        if not accs:
            out += [("head_acc", i, x["i"], 0) for x in ca]
        elif near(i, lambda oo: any(notes[ni]["heads"][hi]["acc"] == accs[0] for ni, hi in oo)):
            st["pairs_left_head_acc_two"] += 1
        else:
            want = ACC_SUB.get(accs[0])
            ok = sorted([x for x in ca if G.acc_kind(x) == want],
                        key=lambda x: (abs(x["cy"] - h["cy"]) + 0.5 * max(0, h["x0"] - x["x1"]), x["i"]))
            if not ok:
                st["pairs_left_head_acc_none"] += 1
            else:
                out += [("head_acc", i, x["i"], int(x is ok[0])) for x in ca]
        cd = [by_i[x] for x in cb.get("head_dot", {}).get(i, [])]
        dots = max(notes[ni].get("dots", 0) for ni, _hi in o)
        if not dots:
            out += [("head_dot", i, x["i"], 0) for x in cd]
        elif near(i, lambda oo: any(notes[ni].get("dots", 0) for ni, _hi in oo)):
            st["pairs_left_head_dot_two"] += 1
        else:
            ok = sorted([x for x in cd if abs(x["cy"] - h["cy"]) <= 0.8 * G.PX_SP], key=lambda x: (x["cx"], x["i"]))
            if not ok:
                st["pairs_left_head_dot_none"] += 1
            else:
                pos_ = set(x["i"] for x in ok[:dots])
                out += [("head_dot", i, x["i"], int(x["i"] in pos_)) for x in cd]
        ct = [by_i[x] for x in cb.get("head_tie", {}).get(i, [])]
        tied = [bool(notes[ni]["tie"]) for ni, _hi in o]
        if not any(tied):
            out += [(rel, i, x["i"], 0) for x in ct for rel in TIE_RELS]
        elif len(o) > 1 or len(notes[o[0][0]]["heads"]) > 1:
            st["pairs_left_head_tie_chord"] += 1
        elif near(i, lambda oo: any(notes[ni]["tie"] for ni, _hi in oo)):
            st["pairs_left_head_tie_two"] += 1
        else:
            ok = sorted([x for x in ct if abs(x["ly"] - h["cy"]) <= 1.3 * G.PX_SP
                         and x["lx"] - h["x1"] <= 1.5 * G.PX_SP],
                        key=lambda x: (abs(x["lx"] - h["x1"]) + abs(x["ly"] - h["cy"]), x["i"]))
            if not ok:
                st["pairs_left_head_tie_none"] += 1
            else:
                out += [(rel, i, x["i"], int(x is ok[0])) for x in ct for rel in TIE_RELS]
    # chords: heads of one note
    for i in own:
        for j in cb.get("head_head", {}).get(i, []):
            if j in own:
                out.append(("head_head", i, j, int(bool({ni for ni, _h in own[i]} & {ni for ni, _h in own[j]}))))
    # rests
    for r, ri in rm:
        e = rests[ri]
        out.append(("rest_val", r["i"], -1, G.REST_VALUES.index(e["value"])))
        cd = [by_i[x] for x in cb.get("rest_dot", {}).get(r["i"], [])]
        if not e.get("dots"):
            out += [("rest_dot", r["i"], x["i"], 0) for x in cd]
        else:
            ok = sorted(cd, key=lambda x: (abs(x["cy"] - r["cy"]) + abs(x["x0"] - r["x1"]), x["i"]))
            if ok:
                out += [("rest_dot", r["i"], x["i"], int(x is ok[0])) for x in cd]
            else:
                st["pairs_left_rest_dot_none"] += 1
    for i, o in own.items():
        out.append(("head_kind", i, -1, 0))
        out.append(("head_t3", i, -1, int(any(notes[ni].get("tup") for ni, _hi in o))))
    # fermatas: the largest script over a fermata note, as in one voice
    scripts = [d for d in bar_nodes if d["kind"] == "script"]
    ferm = [ni for ni, n in enumerate(notes) if n.get("ferm")]
    fpos = set()
    for ni in ferm:
        hx = [by_i[i] for i, o in own.items() if any(n_ == ni for n_, _h in o)]
        x0 = min(d["x0"] for d in hx) - G.PX_SP
        x1 = max(d["x1"] for d in hx) + G.PX_SP
        c = sorted([s for s in scripts if s["x1"] >= x0 and s["x0"] <= x1], key=lambda s: (-s["area"], s["i"]))
        if c:
            fpos.add(c[0]["i"])
        else:
            st["pairs_left_fermata_none"] += 1
    if ferm:
        out += [("script_ferm", s, -1, 1) for s in sorted(fpos)]     # two voices: one sign each, not told apart
    else:
        out += [("script_ferm", s["i"], -1, 0) for s in scripts]
    return out


COMMON = {("head_stem", 1), ("stem_beam", 1), ("stem_flag", 1)}


def bar_cats(toks):
    """categories of a label bar (for the matched-bar bias): run4 (4+ equal notes in a row),
    b32 (32nds / 64ths), rest, chord, tie, dot, acc, t3, grace, voices_flags."""
    ev = (T.parse(toks)[3] or [[]])[0]
    from .ink_heads import run_length
    c = []
    if run_length(ev) >= 4:
        c.append("run4")
    if any(e["value"] in (32, 64) for e in ev):
        c.append("b32")
    for name, f in (("rest", lambda e: e["kind"] == "rest"),
                    ("chord", lambda e: len(e.get("heads") or []) > 1),
                    ("tie", lambda e: e.get("tie")), ("dot", lambda e: e.get("dots")),
                    ("acc", lambda e: any(a is not None for _p, a in e.get("heads") or [])),
                    ("t3", lambda e: e.get("tup")), ("grace", lambda e: e.get("graces"))):
        if any(f(e) for e in ev):
            c.append(name)
    if bar_ok(toks):
        c.append("voices_flags")
    return c + ["all"]


def bar_ok(toks, cv=False):
    """bars the graph labels can hold: no voices, flags or small notes (cv: the bar of a cv
    row, reader_cv, may have two voices)."""
    if any((t in ("v1", "v2") and not cv) or t == "sm" or t.startswith("?") for t in toks):
        return "voices_flags"
    return None


def staff_samples(maps, grey, bar_toks, use, st, key, keep_neg=1.0, keep_node=1.0, keep_common=1.0,
                  tie_skip=None, tie_text=None, cols=None, truth2=None):
    """one staff -> list of samples (img, geo, rel id, target).  tie_skip: per bar a set of
    event indices whose tie pairs are left out (or None).  cols: a cv row (reader_cv), per bar
    the events of each onset."""
    nds = G.nodes(maps)
    segs = G.bars(maps, nds)
    st["staves"] += 1
    st["bars_label"] += sum(use)
    if len(segs) != len(bar_toks):
        st["staves_left_bar_count"] += 1
        st["bars_left_bar_count"] += sum(use)
        return []
    cands = G.candidates(nds)
    stack = G.channel_stack(maps, grey)
    by_i = {d["i"]: d for d in nds}
    out = []
    for b, ((lo, hi, _k), toks, u) in enumerate(zip(segs, bar_toks, use)):
        if not u:
            continue
        cats = bar_cats(toks)
        if cols is not None:
            cats = [c for c in cats if c != "voices_flags"] + \
                ["cv", "cv_voices" if "v1" in toks or "v2" in toks else "cv_chord" if "+" in toks
                 else "cv_plain"]
        for c in cats:
            st[f"cat_{c}_all"] += 1
        # round 5: a two-voice bar of a generated staff with its truth (reader_data.truth2)
        two = truth2 is not None and ("v1" in toks or "v2" in toks) and \
            not any(t == "sm" or t.startswith("?") for t in toks)
        why = None if two else bar_ok(toks, cv=cols is not None)
        if why:
            st[f"bars_left_{why}"] += 1
            continue
        events = (T.parse(toks)[3] or [[]])[0]
        if not events:
            st["bars_left_empty"] += 1
            continue
        if two:
            st["bars_two"] += 1
            tb = truth2[b] if truth2 and b < len(truth2) else tokens_truth2(events)
            if tb is None:
                st["bars_left_two_form"] += 1
                continue
            smp = bar_samples_two(tb, nds, lo, hi, cands, st)
        else:
            smp = bar_samples(events, nds, lo, hi, cands, st,
                              tie_skip=tie_skip[b] if tie_skip is not None else None,
                              tie_text=tie_text[b] if tie_text is not None else None,
                              cv=cols[b] if cols is not None else None)
        if smp is None:
            continue
        st["bars_matched"] += 1
        if two:
            st["bars_two_matched"] += 1
        for c in cats:
            st[f"cat_{c}_matched"] += 1
        for kind in ("rest", "note"):
            if any(e["kind"] == kind for e in events):
                st[f"bars_matched_with_{kind}"] += 1
        for rel, a, bb, tgt in smp:
            keep = keep_neg if G.REL[rel][1] is not None else keep_node
            if (rel, tgt) in COMMON:
                keep, tgt0 = keep_common, True
            else:
                tgt0 = tgt == 0
            if tgt0 and keep < 1.0 and rel not in ("rest_val", "script_ferm"):
                h = zlib.crc32(f"{key}/{b}/{rel}/{a}/{bb}".encode()) / 2 ** 32
                if h >= keep:
                    continue
            img, g = G.crop(stack, rel, by_i[a], by_i[bb] if bb >= 0 else None, nds)
            out.append((img, g, G.REL_ID[rel], tgt))
            st[f"pairs_{rel}_{tgt}"] += 1
    return out


def real_rows(spec):
    """DIR[:SRC[:split]] -> rows with '_dir', '_src' (label rows of a real set)."""
    parts = spec.split(":")
    d, src = parts[0], (parts[1] if len(parts) > 1 else os.path.basename(parts[0].rstrip("/")))
    split = parts[2] if len(parts) > 2 else "train"
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "labels-*of*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            r["_dir"], r["_src"] = d, src
            rows.append(r)
    rows.sort(key=lambda r: (str(r.get("src")), r["id"], r["j"]))
    out = []
    for r in rows:
        if split == "train":
            if str(r.get("src", "")).startswith(("nba", "bga", "sibley", "bwv")) or \
                    src.startswith(("nba", "bwv")):
                if int(r.get("mvt") or 0) in HELDOUT | TUNE_SHARED:
                    continue
        elif split == "hparts-train":
            if hparts_test(r) or hparts_fresh(r):
                continue
        out.append(r)
    return out


def hparts_test(r):
    """Haydn parts test split: the rows carry no Schoepfung number (only the bar index of the
    part's whole line), so whole pages: page number (p-NNN) % 4 == 1."""
    return int(r["id"].split("-")[-1]) % 4 == 1


def hparts_fresh(r):
    """Haydn parts fresh gate (round 2): page number % 4 == 3."""
    return int(r["id"].split("-")[-1]) % 4 == 3


def load_hay_text(d):
    """the Peters text on the Breitkopf parts line: {(part, line bar): row}."""
    text = {}
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for line in open(f):
            x = json.loads(line)
            text[(x["part"], x["bar"])] = x
    return text


def hay_tie_skip(r, bars, use, text, st):
    """per bar the event indices whose tie the text forbids: the bar's last event is a tied
    note, the text's next bar is agreed and has no onset-0 note of the pitch the text's bar ends
    with (see the module text)."""
    from fractions import Fraction
    out = []
    for b, (toks, u) in enumerate(zip(bars, use)):
        skip = set()
        tb = r["bars"][b].get("bar") if b < len(r["bars"]) else None
        ev = (T.parse(toks)[3] or [[]])[0] if u else []
        if ev and tb is not None and ev[-1]["kind"] == "note" and ev[-1].get("tie"):
            cur, nxt = text.get((r.get("voice"), tb - 1)), text.get((r.get("voice"), tb))
            if cur and cur["notes"] and nxt is not None and nxt.get("status") == "agreed":
                m_last = max(cur["notes"], key=lambda n: Fraction(n[0]))[1]
                if m_last not in [n[1] for n in nxt["notes"] if Fraction(n[0]) == 0]:
                    skip.add(len(ev) - 1)
                    st["ties_text_forbids"] += 1
                else:
                    st["ties_text_allows"] += 1
            else:
                st["ties_text_unknown"] += 1
        out.append(skip)
    return out


STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def name_midi(n):
    """"F#3" -> 54 (print_register.name_midi)."""
    import re
    m = re.fullmatch(r"([A-G])(#{1,2}|b{1,2}|-{1,2})?(-?\d+)", n)
    if not m:
        return None
    acc = m[2] or ""
    return 12 * (int(m[3]) + 1) + STEP[m[1]] + acc.count("#") - acc.count("b") - acc.count("-")


def truth_key(t):
    """a label row's truth string ("r/3 G3/1/2 F#3/1/2", bar numbers' sounding notes, ties
    joined) -> sorted ((onset, midi, quarters), ...) of its pitched notes, or None."""
    from fractions import Fraction as Fr
    if t is None:
        return None
    on, out = Fr(0), []
    for tok in t.split():
        if "/" not in tok:
            return None
        name, du = tok.split("/", 1)
        du = Fr(du)
        if name != "r" and name != "R":
            m = name_midi(name)
            if m is None:
                return None
            out.append((on, m, du))
        on += du
    return tuple(sorted(out))


def merged_key(bar):
    """raw text bar [(onset, midi or None, quarters, tie)] -> sorted ((onset, midi, quarters), ...)
    with same-pitch tied notes that touch joined (print_register.merge_ties)."""
    out, open_ = [], {}
    for o, m, d, tie in sorted(x for x in bar if x[1] is not None):
        i = open_.pop(m, None)
        if i is not None and out[i][0] + out[i][2] == o:
            out[i] = (out[i][0], m, out[i][2] + d)
            if tie:
                open_[m] = i
            continue
        out.append((o, m, d))
        if tie:
            open_[m] = len(out) - 1
    return tuple(sorted(out))


def plain_key(bar):
    """raw text bar -> sorted ((onset, midi, quarters), ...) of its pitched notes, tied notes kept apart
    (the orchestra rows' truth strings keep them apart; round 3: a first version compared joined notes only
    and left those rows' bars unmatched, so their inner ties stayed the label's)."""
    return tuple(sorted((o, m, d) for o, m, d, _t in bar if m is not None))


class BwvText:
    """the checked BWV 248 text with its tie flags.  bar(mvt, part, n, truth) -> the raw text
    bar [(onset, midi or None, quarters, tie to the next note)] that a label row's bar n (its
    "bar" field) was built from: the measure near n - 1 (+-3: the measure lists hold bars the
    registration's overrides delete) whose notes (joined or not) equal the row's truth string; None when
    none does (round 2b: a first version took measure n - 1 and mis-aligned rows whose part has
    deleted bars, e.g. mvt 21 B)."""

    def __init__(self, d):
        self.d, self.cache = d, {}

    def bars(self, mvt, part):
        """the part's measures with the printed score's ties (bwv_text.text_bars: orch.json, the marks
        layer's "tie" / "tie>", ties.txt; 21 Dec 2026: the marks-layer and ties.txt ties were missing)."""
        k = (mvt, part)
        if k not in self.cache:
            from .bwv_text import text_bars
            self.cache[k] = text_bars(self.d, mvt, part)
        return self.cache[k]

    def bar(self, mvt, part, n, truth=None):
        b = self.bars(mvt, part)
        if b is None or n is None:
            return None
        if truth is None:
            return b[n - 1] if 1 <= n <= len(b) else None
        want = truth_key(truth)
        if want is None:
            return None
        for off in (0, -1, 1, -2, 2, -3, 3):
            i = n - 1 + off
            if 0 <= i < len(b) and want in (merged_key(b[i]), plain_key(b[i])):
                return b[i]
        return None


def text_ties(events, tbar):
    """{event index: tied} of a label bar's single-head notes from the text bar (round 2): the
    text note sounding at the event's onset: tied when it lasts beyond the event (a printed
    piece of one text note) or ends with it and is tied to the next note; events the text does
    not settle (no single note there, the bar lengths differ, chords) are left out."""
    from fractions import Fraction as Fr
    if tbar is None:
        return {}
    notes = [n for n in tbar if n[1] is not None]
    on, out = Fr(0), {}
    for k, e in enumerate(events):
        d = T.quarters(e["value"], e.get("dots", 0), e.get("tup", 0))
        if e["kind"] == "note" and len(e.get("heads") or []) == 1:
            here = [n for n in notes if n[0] <= on < n[0] + n[2]]
            if len(here) == 1:
                o_n, _p, d_n, tie = here[0]
                end, ev_end = o_n + d_n, on + d
                if end > ev_end:
                    out[k] = True
                elif end == ev_end:
                    out[k] = tie
        on += d
    fill = max((n[0] + n[2] for n in tbar), default=None)
    if fill is not None and on != fill:
        return {}
    return out


def bwv_tie_text(r, bars, use, text):
    """per bar the text ties of an NBA / BWV label row (or None for bars the text cannot map)."""
    out = []
    for b, (toks, u) in enumerate(zip(bars, use)):
        tb = r["bars"][b].get("bar") if b < len(r["bars"]) else None
        if not u or tb is None:
            out.append(None)
            continue
        ev = (T.parse(toks)[3] or [[]])[0]
        out.append(text_ties(ev, text.bar(int(r.get("mvt") or 0), r.get("voice") or "", tb,
                                          r["bars"][b].get("truth"))))
    return out


def real_staff(r, strips_dir=None):
    from .reader_real import strip_file
    d = strips_dir or r["_dir"]
    z = np.load(strip_file(d, r["id"]))
    s = r["sets"]["truth"]
    lt = [T.VOCAB[t] for t in s["ids"]]
    bars = [lt[lo:hi + 1] for lo, hi in s["spans"]]
    fo = s.get("forced") or [True] * len(bars)
    use = [bool(f and b.get("truth") is not None) for f, b in zip(fo, r["bars"])]
    return z[f"m{r['j']}"], z[f"g{r['j']}"], bars, use


def syn_test_page(page, mod):
    """round 5: the pages of a generated set kept out of training as its test slice: (page // 2) % mod == 0
    (the two-voice sets hold the odd or the even pages of one render)."""
    return bool(mod) and (int(page) // 2) % mod == 0


def syn_staves(d, with_truth=False, pages=None):
    """synthetic set -> [(strip file, j, bar tokens, key)] for pages whose staves were all found;
    with_truth: + the staff's truth2 (or None).  pages: ("train" | "test", mod): only the pages
    outside / inside the test slice (syn_test_page)."""
    found = {}
    for f in sorted(glob.glob(os.path.join(d, "maps-*of*.jsonl"))):
        for line in open(f):
            m = json.loads(line)
            found[(m["page"], m.get("v", 0))] = m["found"] == m["want"]
    out = []
    for f in sorted(glob.glob(os.path.join(d, "labels-*of*.jsonl"))):
        for line in open(f):
            p = json.loads(line)
            for v in (0,):
                if not found.get((p["page"], v)):
                    continue
                sf = os.path.join(d, "strips", f"p{p['page']}-{v}.npz")
                if not os.path.exists(sf):
                    continue
                if pages and syn_test_page(p["page"], pages[1]) != (pages[0] == "test"):
                    continue
                for j, s in enumerate(p["staves"]):
                    it = (sf, j, split_bar_tokens(s["tokens"]), f"{p['page']}-{v}-{j}")
                    out.append(it + (s.get("truth2"),) if with_truth else it)
    out.sort(key=lambda t: t[3])
    return out


def cmd_build(a):
    import cv2
    cv2.setNumThreads(1)
    k, n = (int(x) for x in a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    jobs = []                       # (source name, kind, item)
    for spec in a.real or []:
        parts = spec.split(":")
        strips = parts[3] if len(parts) > 3 else None
        rows = real_rows(":".join(parts[:3]))
        src = parts[1] if len(parts) > 1 else os.path.basename(parts[0].rstrip("/"))
        if a.max_staves:
            rows = rows[:a.max_staves]
        jobs += [(src, "real", (r, strips)) for r in rows]
    for d in a.syn or []:
        items = syn_staves(d, with_truth=True, pages=("train", a.syn_test) if a.syn_test else None)
        if a.max_staves:
            items = items[:a.max_staves]
        src = os.path.basename(d.rstrip("/"))
        jobs += [(src, "syn", it) for it in items]
    st_all = {}
    hay_text = load_hay_text(a.hay_text) if a.hay_text else None
    bwv_text = BwvText(a.bwv_text) if a.bwv_text else None
    imgs, geos, rels, tgts, srcs = [], [], [], [], []
    src_names = sorted({j[0] for j in jobs})
    for idx, (src, kind, item) in enumerate(jobs):
        if idx % n != k:
            continue
        st = st_all.setdefault(src, Counter())
        try:
            if kind == "real":
                r, strips = item
                maps, grey, bars, use = real_staff(r, strips)
                key = f"{src}/{r.get('src')}/{r['id']}/{r['j']}"
            else:
                sf, j, bars, key, _t2 = item
                z = np.load(sf)
                if f"m{j}" not in z.files:
                    st["staves_missing"] += 1
                    continue
                maps, grey = z[f"m{j}"], z[f"g{j}"]
                use = [True] * len(bars)
        except (OSError, KeyError) as e:
            st["staves_error"] += 1
            print(f"{src} {kind}: {e}", file=sys.stderr)
            continue
        skip = hay_tie_skip(item[0], bars, use, hay_text, st) if kind == "real" and hay_text and \
            src == "hparts" else None
        ttx = bwv_tie_text(item[0], bars, use, bwv_text) if kind == "real" and bwv_text and \
            src in ("nba-orch", "bwv-vocal") else None
        smp = staff_samples(maps, grey, bars, use, st, key, keep_neg=a.keep_neg, keep_node=a.keep_node,
                            keep_common=a.keep_common, tie_skip=skip, tie_text=ttx,
                            cols=[b.get("cols") or [] for b in item[0]["bars"]]
                            if kind == "real" and item[0].get("cv") else None,
                            truth2=(item[4] or []) if kind == "syn" and not a.no_truth2 else None)
        for img, g, rel, tgt in smp:
            imgs.append(img)
            geos.append(g)
            rels.append(rel)
            tgts.append(tgt)
            srcs.append(src_names.index(src))
    out = os.path.join(a.out, f"part-{k}of{n}")
    np.savez(out + ".npz", img=np.array(imgs, np.uint8).reshape(-1, G.N_CH, G.CROP, G.CROP),
             geo=np.array(geos, np.float32).reshape(-1, G.N_GEO),
             rel=np.array(rels, np.uint8), tgt=np.array(tgts, np.uint8),
             src=np.array(srcs, np.uint8))
    json.dump({"sources": src_names, "stat": {s: dict(sorted(c.items())) for s, c in
                                              sorted(st_all.items())}},
              open(out + ".json", "w"), indent=1, sort_keys=True)
    print(json.dumps({s: {kk: v for kk, v in c.items() if kk.startswith(("bars", "staves"))}
                      for s, c in st_all.items()}, sort_keys=True))


def cmd_stat(a):
    tot = {}
    for f in sorted(glob.glob(os.path.join(a.out, "part-*.json"))):
        j = json.load(open(f))
        for s, c in j["stat"].items():
            tot.setdefault(s, Counter()).update(c)
    print(json.dumps({s: dict(sorted(c.items())) for s, c in sorted(tot.items())}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--real", nargs="*", help="DIR[:SRC[:split[:STRIPS]]]")
    b.add_argument("--syn", nargs="*")
    b.add_argument("--out", required=True)
    b.add_argument("--shard", default="0/1")
    b.add_argument("--keep-neg", type=float, default=1.0,
                   help="share of negative pair samples kept (crc32 of the pair: deterministic)")
    b.add_argument("--keep-node", type=float, default=1.0,
                   help="share of class-0 head_kind / head_t3 node samples kept")
    b.add_argument("--keep-common", type=float, default=1.0,
                   help="share kept of the most frequent positives (head_stem 1, stem_beam 1, stem_flag 1)")
    b.add_argument("--max-staves", type=int, default=0)
    b.add_argument("--syn-test", type=int, default=0,
                   help="round 5: leave the --syn pages with (page // 2) %% N == 0 out (the test slice)")
    b.add_argument("--no-truth2", action="store_true",
                   help="two-voice bars of generated staves are left out as before round 5")
    b.add_argument("--hay-text", default=None,
                   help="Peters text on the parts line (<part>.jsonl): Haydn bar-final ties it forbids are left out")
    b.add_argument("--bwv-text", default=None,
                   help="checked BWV 248 text (<mvt>/voices, <mvt>/orch): NBA / BWV label ties replaced by the text's")
    s = sub.add_parser("stat")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"build": cmd_build, "stat": cmd_stat}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
