#!/usr/bin/env python3
"""Learned notation graph, part 4: the deterministic DECODER and the reader.

strip -> nodes (graph_nodes) -> every candidate pair scored by the pair classifier
(graph_model) -> graph -> music in the reader's bar token format (reader_tokens), one note per
head node, with a confidence per note and per bar and a reason where a bar is left open:

  heads       head_kind: "not a head" dropped, grace heads left out (not scored marks-agnostic)
  stem        the candidate stem with the highest link probability > 0.5, else none
  chord       heads on one stem are one event; stemless heads join by head_head > 0.5
  value       hollow + no stem = whole, hollow + stem = half, filled + stem = quarter halved
              once per beam line (stem_beam multiplicities) and flag (stem_flag); filled without
              a stem: open ("stemless")
  dots        each dot node goes to the head (or rest) it links to most strongly (> 0.5)
  accidental  each accidental node to the head it links to most strongly; its kind = its class
  tie         the link probability (round 2: the mean of the head_tie and tie_end logits, the
              arc seen at its start and at its end) > 0.5 and the arc's right end lands on a head
              of the same position, or no head is near its end and the staff's next head has the
              same position (an arc drawn short or split at a barline), or the head is the
              staff's last; else it is a slur
  triplet     the event's heads' mean head_t3 > 0.5; fermata: script_ferm > 0.5, nearest event
  rests       rest_val argmax (0 = not a rest: dropped), dots as above
  bars        graph_nodes.bars; events in x order
  two voices  (round 2; the sweep is round 5) events of one bar overlap in x: the events are
              taken column by column (a column = events overlapping in x = one onset); a
              column sounds where the earlier voice stands.  Both voices free: a single event
              is shared (both parts on one stem, a shared rest: no voice mark, it moves both
              voices), two events go one to each voice by their stems (up = v1, down = v2; a
              rest by its height; an event without a sign takes the other voice; two without
              a sign: the upper is v1).  One voice free: the column's one event is its next.
              A head with a second, otherwise headless stem of the other direction (a unison)
              is written in both voices.  Written with the tokens' v1 / v2 marks in onset
              order when both voices end together and fill the metre; the bar's reading is
              then the set of (onset, pitch, length) reader_tokens.to_voices gives; else the
              bar is open ("voices_col", "voices_dir", "voices_fill").  Before the sweep two
              events of one column with stems of one direction in one line, a head's height
              apart (a chord's stem cut at its inner head by the detector), are joined to one
              chord when their values agree, else the bar is open ("voices_stem").  When the
              sweep fails it is tried once more with notes of two voices a second or a unison
              apart (printed side by side, centres within 1.75 spaces) as one column
Open (the bar keeps its tokens, but has no answer): two voices that do not decode (above),
a stemless filled head, a hollow head with beams, the bar's length differs from the metre the
caller gives (bar_q), a clef / key / repeat inside the staff (written as ?clef ?key ?rep),
a bar without events (round 2: an empty stretch between barlines, "empty"),
or the bar confidence (product of the chosen outcomes' probabilities) below OPEN_CONF.

Usage:
  graph_read.py eval --labels DIR[,DIR] --model graph.pt --staves OUT.jsonl
        [--strips DIR] [--movements M.json] [--bar-q label|movement|staff|none]
        [--split all|hparts-test|hparts-fresh] [--shard K/N] [--threads 1]
  graph_read.py evalsyn --syn DIR --model graph.pt --out OUT.jsonl --skip N --n M [--shard K/N]
        [--test-mod N]
        synthetic staves not trained on (the set's staves after the first N, from the next page
        on): per bar the exact label and the reading; a summary per kind (two-voice bars, the
        rest) is printed by graph_eval --syn
"""
import argparse
import json
import os
import sys
from fractions import Fraction

import numpy as np

from . import graph_nodes as G
from . import reader_tokens as T

OPEN_CONF = 0.5
# round 5: the two-voice rule ("r5" = the column sweep, "r2" = round 2's, to compare on one code state)
VOICES = os.environ.get("INKMAP_GRAPH_VOICES", "r5")
DEBUG = bool(os.environ.get("INKMAP_GRAPH_DEBUG"))
# round 1 left the bars at a repeat barline open; round 2 answers them: on the Haydn train pages
# (% 4 in {0, 2}, g3) the 33 bars it left open for a repeat were all right (the labels hold no
# "?rep" tokens), and a repeat sign changes no pitch.  Clef / key changes stay open (7 + 7 bars
# there, 13 right; but a pitch reading after a mid-staff change needs the new clef / key).
REPEAT_OPEN = False
VALUES = {0: 4, 1: 8, 2: 16, 3: 32, 4: 64}
ACC = {"#": 1, "b": -1, "n": 0, "x": 2}


class GraphReader:
    def __init__(self, path, device="cpu"):
        from . import graph_model as M
        import torch
        self.torch = torch
        self.M = M
        self.model = M.load(path, device)
        self.device = device
        self.path = path

    def score(self, stack, nds, cands):
        by = {d["i"]: d for d in nds}
        P = {}
        known = set(self.model.rels)
        cands = [c for c in cands if c[0] in known]    # an older model: its relations only
        if not cands:
            return P
        imgs, geos, rels = [], [], []
        for rel, a, b in cands:
            img, g = G.crop(stack, rel, by[a], by[b] if b >= 0 else None, nds)
            imgs.append(img)
            geos.append(g)
            rels.append(G.REL_ID[rel])
        with self.torch.no_grad():
            for k in range(0, len(cands), 1024):
                x = self.M.to_input(np.stack(imgs[k:k + 1024]), np.stack(geos[k:k + 1024]),
                                    np.array(rels[k:k + 1024]), self.device)
                for c, p in zip(cands[k:k + 1024], self.M.probs(self.model, *x)):
                    P[c] = p
        return P

    def read(self, maps, grey, bar_q=None):
        nds = G.nodes(maps)
        segs = G.bars(maps, nds)
        cands = G.candidates(nds)
        stack = G.channel_stack(maps, grey)
        P = self.score(stack, nds, cands)
        return decode(nds, segs, cands, P, bar_q=bar_q)


def _best(P, rel, a, bs):
    """(b, p) of the candidate with the highest link probability (class 1 + of a binary link)."""
    best = (None, 0.0)
    for b in bs:
        p = P[(rel, a, b)]
        v = float(p[1:].sum())
        if v > best[1] or (v == best[1] and best[0] is not None and b < best[0]):
            best = (b, v)
    return best


def tie_p(P, h, arc):
    """the link probability of head h's arc: head_tie, averaged in the logit with tie_end
    (the same pair cropped at the arc's end) where the model has it."""
    p1 = min(max(float(P[("head_tie", h, arc)][1]), 1e-6), 1 - 1e-6)
    q = P.get(("tie_end", h, arc))
    if q is None:
        return p1
    p2 = min(max(float(q[1]), 1e-6), 1 - 1e-6)
    lg = (np.log(p1 / (1 - p1)) + np.log(p2 / (1 - p2))) / 2
    return float(1 / (1 + np.exp(-lg)))


def stem_dir(e, by):
    """voice of a note event from its stem: 1 up, 2 down, 0 none / unclear."""
    s = e.get("stem")
    if s is None:
        return 0
    st = by[s]
    hy = float(np.mean([h["cy"] for h in e["_heads"]]))
    up, down = hy - st["y0"], st["y1"] - hy
    if up > down + 0.5 * G.PX_SP:
        return 1
    if down > up + 0.5 * G.PX_SP:
        return 2
    return 0


def voices_r2(evs, by, bar_q, extra):
    """round 2's rule (INKMAP_GRAPH_VOICES=r2; kept to compare): every note's voice from its stem, the
    onsets per voice, then checked against the x order.  two voices on one staff: evs = the bar's events (x order), extra =
    unison duplicates [(event, voice)] -> (events with "voice" and "on", sorted in token order)
    or (None, reason)."""
    S = G.PX_SP
    vs = []
    for e in evs:
        if e["kind"] == "rest":
            v = 1 if e.get("cy", G.CENTRE) < G.CENTRE - 0.75 * S else \
                2 if e.get("cy", G.CENTRE) > G.CENTRE + 0.75 * S else 0
        else:
            v = stem_dir(e, by)
        vs.append(v)
    # stemless notes: the voice of the overlapping note they lie above / below
    for k, e in enumerate(evs):
        if e["kind"] != "note" or vs[k]:
            continue
        over = [(j, f) for j, f in enumerate(evs) if j != k and f["kind"] == "note" and vs[j]
                and f["x0"] <= e["x1"] + 0.3 * S and e["x0"] <= f["x1"] + 0.3 * S]
        if not over:
            return None, "voices"
        j, f = over[0]
        vs[k] = 1 if e["pos"] > f["pos"] else 2
        if vs[k] == vs[j]:
            return None, "voices"
    items = [(e, v) for e, v in zip(evs, vs)] + list(extra)
    items.sort(key=lambda t: (t[0]["x"], t[1]))
    on = {1: Fraction(0), 2: Fraction(0)}
    out = []
    for e, v in items:
        d = T.quarters(e["value"], e["dots"], e["tup"])
        if v == 0:
            o = max(on[1], on[2])
            on[1] = on[2] = o + d
        else:
            o = on[v]
            on[v] = o + d
        out.append(dict(e, voice=v, on=o))
    if not any(x["voice"] == 1 for x in out) or not any(x["voice"] == 2 for x in out):
        return None, "voices"
    if on[1] != on[2] or (bar_q is not None and on[1] != bar_q):
        return None, "voices_fill"
    # the onsets must fit the x order: same onset ~ same column, earlier onset not to the right
    for a in out:
        for b in out:
            if a["on"] < b["on"] and a["x"] > b["x"] + 0.6 * S:
                return None, "voices_order"
            if a["on"] == b["on"] and abs(a["x"] - b["x"]) > 1.5 * S:
                return None, "voices_order"
    out.sort(key=lambda x: (x["on"], x["voice"]))
    return out, None


def _same_col(a, b):
    """two events of one bar share a column (one onset): their heads' boxes overlap in x."""
    return b["x0"] <= a["x1"] - 0.3 * G.PX_SP or abs(b["x"] - a["x"]) < 0.6 * G.PX_SP


def _height(e):
    return e["cy"] if e["kind"] == "rest" else float(np.mean([h["cy"] for h in e["_heads"]]))


def _join_split_stems(items, by):
    """a chord whose stem the detector cut at an inner head (the stem pixels under a head are not
    stem: two stem nodes in one line, a head's height apart) decodes as two events of one column
    with stems of one direction.  They are one chord when their values agree -> (items, None);
    values that differ (one piece counts beams / flags the other does not): (None, "voices_stem")."""
    S = G.PX_SP
    items = list(items)
    again = True
    while again:
        again = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (a, va), (b, vb) = items[i], items[j]
                if a["kind"] != "note" or b["kind"] != "note" or not va or va != vb or \
                        a.get("stem") is None or b.get("stem") is None or a["stem"] == b["stem"] or \
                        abs(a["x"] - b["x"]) >= 0.6 * S:
                    continue
                sa, sb = by[a["stem"]], by[b["stem"]]
                if abs(sa["cx"] - sb["cx"]) > 0.3 * S or max(sa["y0"], sb["y0"]) - min(sa["y1"], sb["y1"]) > 1.25 * S:
                    continue
                if (a["value"], a["dots"], a["tup"]) != (b["value"], b["dots"], b["tup"]):
                    return None, "voices_stem"
                hs = sorted(a["_heads"] + b["_heads"], key=lambda d: (d["pos"], d["cx"]))
                ht = sorted(a["heads"] + b["heads"], key=lambda t: t[0])
                m = dict(a, heads=ht, pos=ht[0][0], acc=ht[0][1], _heads=hs, x=float(np.mean([h["cx"] for h in hs])),
                         x0=min(a["x0"], b["x0"]), x1=max(a["x1"], b["x1"]), conf=a["conf"] * b["conf"],
                         tie=a["tie"] or b["tie"], ferm=a["ferm"] or b["ferm"])
                items[i] = (m, va)
                del items[j]
                again = True
                break
            if again:
                break
    return items, None


def voices(evs, by, bar_q, extra):
    """two voices on one staff (see the module text; round 5): evs = the bar's events (x order),
    extra = unison duplicates [(event, voice)] -> (events with "voice" and "on", in token order)
    or (None, reason).  The events are swept column by column (a column = events whose heads
    overlap in x = one onset).  Each voice stands at the end of its last event; a column sounds
    where the earlier voice stands.  Both voices free there: one event is shared (a chord or
    rest on one stem: voice 0, moves both), two events go one to each voice: by the stems (up =
    v1, down = v2), a rest by its height, an event without either sign takes the other voice,
    two events without a sign the upper = v1.  One voice free (the other still sounds): one
    event, which must not carry the other voice's sign.  Reasons: "voices_col" (3+ events in a
    column), "voices_dir" (stems / heights contradict the sweep), "voices_fill" (two events
    where one voice still sounds; the voices do not end together or miss the metre),
    "voices_stem" (_join_split_stems)."""
    S = G.PX_SP
    items = []
    for e in evs:
        if e["kind"] == "rest":
            v = 1 if e.get("cy", G.CENTRE) < G.CENTRE - 0.75 * S else \
                2 if e.get("cy", G.CENTRE) > G.CENTRE + 0.75 * S else 0
        else:
            v = stem_dir(e, by)
        items.append((e, v))
    items, why = _join_split_stems(items, by)
    if items is None:
        return None, why
    items += list(extra)
    items.sort(key=lambda t: (t[0]["x"], t[1]))
    # columns by overlap first; when that sweep fails, with the heads of two voices a second (or a
    # unison) apart, which are printed side by side, taken as one column too
    c1, c2 = _columns(items, False), _columns(items, True)
    if bar_q is None and [len(c) for c in c1] != [len(c) for c in c2]:
        return None, "voices_fill"            # no metre to tell the two column readings apart
    first = None
    for cols in (c1, c2):
        out, why = _sweep(cols, bar_q)
        if out is not None:
            return out, None
        first = first or why
    return None, first


def _second_shift(a, va, b, vb):
    """two notes of two voices printed side by side: a second or a unison apart, stems not of one
    direction, centres within 1.75 spaces."""
    if a["kind"] != "note" or b["kind"] != "note" or (va and va == vb):
        return False
    return abs(a["x"] - b["x"]) <= 1.75 * G.PX_SP and \
        min(abs(p[0] - q[0]) for p in a["heads"] for q in b["heads"]) <= 1


def _columns(items, second):
    cols = []
    for e, v in items:
        if cols and any(_same_col(f, e) or (second and _second_shift(f, vf, e, v)) for f, vf in cols[-1]):
            cols[-1].append((e, v))
        else:
            cols.append([(e, v)])
    return cols


def _sweep(cols, bar_q):
    S = G.PX_SP
    end = {1: Fraction(0), 2: Fraction(0)}
    out = []
    for col in cols:
        t = min(end[1], end[2])
        free = [v for v in (1, 2) if end[v] == t]
        if len(col) > 2:
            return None, "voices_col"
        if len(col) == 1:
            e, v = col[0]
            d = T.quarters(e["value"], e["dots"], e["tup"])
            if len(free) == 2:
                out.append(dict(e, voice=0, on=t))
                end[1] = end[2] = t + d
            else:
                if v and v != free[0]:
                    return None, "voices_dir"
                out.append(dict(e, voice=free[0], on=t))
                end[free[0]] = t + d
            continue
        if len(free) < 2:
            return None, "voices_fill"
        (ea, va), (eb, vb) = col
        if va and vb:
            if va == vb:
                return None, "voices_dir"
        elif va or vb:
            va, vb = (va, 3 - va) if va else (3 - vb, vb)
        else:
            ya, yb = _height(ea), _height(eb)
            if abs(ya - yb) < 0.25 * S:
                return None, "voices_dir"
            va, vb = (1, 2) if ya < yb else (2, 1)
        for e, v in ((ea, va), (eb, vb)):
            out.append(dict(e, voice=v, on=t))
            end[v] = t + T.quarters(e["value"], e["dots"], e["tup"])
    if end[1] != end[2] or (bar_q is not None and end[1] != bar_q):
        return None, "voices_fill"
    out.sort(key=lambda x: (x["on"], x["voice"]))
    return out, None


def clef_key(nds, x_first):
    """clef_key_found with "treble" where no clef was found."""
    clef, key, conf = clef_key_found(nds, x_first)
    return clef or "treble", key, conf


def clef_key_found(nds, x_first):
    """clef (None: no clef found left of the first event) and key of the staff start.  The detector splits a
    C clef into pieces (its bars and curls) and calls bits of the system bracket clefs too:
    the clef is the union of the clef pieces around the largest piece that is at least a space
    wide; its kind is the majority of that union, a C clef's line the middle of the union."""
    pre = [d for d in nds if d["cx"] < x_first]
    # not the system bracket left of the staff (the strip starts 1.5 spaces before the staff's
    # left end; bracket pieces are classed C clef at times) nor a "C clef" taller than 5 spaces
    pieces = [d for d in pre if d["kind"] == "clef" and d["sub"] != "8"
              and abs(d["cy"] - G.CENTRE) <= 4 * G.PX_SP and d["x0"] >= 1.2 * G.PX_SP
              and not (d["sub"] == "c" and d["y1"] - d["y0"] + 1 > 5 * G.PX_SP)]
    wide = [d for d in pieces if d["x1"] - d["x0"] + 1 >= G.PX_SP]
    clef, conf = None, 1.0
    if wide:
        c0 = max(wide, key=lambda d: (d["area"], d["x1"]))
        grp = [d for d in pieces if d["x1"] >= c0["x0"] - 1.5 * G.PX_SP and d["x0"] <= c0["x1"] + 1.5 * G.PX_SP]
        area = {}
        for d in grp:
            area[d["sub"]] = area.get(d["sub"], 0) + d["area"]
        sub = max(area, key=lambda k: (area[k], k))
        conf = area[sub] / sum(area.values())
        if sub == "g":
            eight = any(d["kind"] == "clef" and d["sub"] == "8" and abs(d["cx"] - c0["cx"]) < 2 * G.PX_SP
                        for d in nds)
            clef = "treble_8" if eight else "treble"
        elif sub == "f":
            clef = "bass"
        else:
            g = [d for d in grp if d["sub"] == "c"]
            y0, y1 = min(d["y0"] for d in g), max(d["y1"] for d in g)
            p = G.pos_of((y0 + y1) / 2)
            line = min((0, 4, 6), key=lambda q: (abs(q - p), q))
            clef = {0: "soprano", 4: "alto", 6: "tenor"}[line]
            if abs(line - p) > 1:
                conf *= 0.5
    ks = [d for d in pre if d["kind"] == "key" and (not wide or d["cx"] > c0["x0"])]
    sh = sum(1 for d in ks if d["sub"] == "23")
    fl = sum(1 for d in ks if d["sub"] == "24")
    key = sh if sh >= fl else -fl
    return clef, max(-7, min(7, key)), conf


def decode(nds, segs, cands, P, bar_q=None):
    by = {d["i"]: d for d in nds}
    cb = {}
    for rel, a, b in cands:
        cb.setdefault(rel, {}).setdefault(a, []).append(b)
    lo_all = segs[0][0] if segs else 0
    heads, rests = [], []
    for d in nds:
        if d["kind"] not in ("head", "rest") or not G._in_staff(d) or d["cx"] < lo_all:
            continue
        if d["kind"] == "head":
            pk = P.get(("head_kind", d["i"], -1))
            k = int(np.argmax(pk)) if pk is not None else 0
            if k != 0:
                continue
            d["_conf"] = float(pk[0]) if pk is not None else 0.5
            heads.append(d)
        else:
            pv = P.get(("rest_val", d["i"], -1))
            k = int(np.argmax(pv)) if pv is not None else 0
            if k == 0:
                continue
            d["_val"], d["_conf"] = G.REST_VALUES[k], float(pv[k])
            rests.append(d)
    hid = {h["i"] for h in heads}
    # stems
    stem = {}
    for h in heads:
        s, p = _best(P, "head_stem", h["i"], cb.get("head_stem", {}).get(h["i"], []))
        if s is not None and p > 0.5:
            stem[h["i"]] = s
            h["_conf"] *= p
        else:
            h["_conf"] *= 1 - p
    # events: union-find over shared stems and chord links of stemless heads
    par = {h["i"]: h["i"] for h in heads}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    by_stem = {}
    for i, s in stem.items():
        by_stem.setdefault(s, []).append(i)
    for s, hs in by_stem.items():
        for i in hs[1:]:
            par[find(i)] = find(hs[0])
    for (rel, a, b), p in P.items():
        if rel != "head_head" or a not in hid or b not in hid or p[1] <= 0.5:
            continue
        sa, sb = stem.get(a), stem.get(b)
        if sa is not None and sb is not None and sa != sb:
            continue
        par[find(a)] = find(b)
    groups = {}
    for h in heads:
        groups.setdefault(find(h["i"]), []).append(h)
    # dots, accidentals: each node to its strongest partner
    dot_to, acc_to = {}, {}
    for rel, target in (("head_dot", dot_to), ("rest_dot", dot_to), ("head_acc", acc_to)):
        for a, bs in cb.get(rel, {}).items():
            for b in bs:
                p = float(P[(rel, a, b)][1])
                if p > 0.5 and p > target.get(b, (None, 0.0))[1]:
                    target[b] = (a, p)
    dots_of, acc_of = {}, {}
    for d, (a, p) in dot_to.items():
        dots_of.setdefault(a, []).append((d, p))
    for x, (a, p) in acc_to.items():
        if p > acc_of.get(a, (None, 0.0))[1]:
            acc_of[a] = (x, p)
    events = []
    for g, hs in groups.items():
        hs = sorted(hs, key=lambda d: (d["pos"], d["cx"]))
        conf = float(np.prod([h["_conf"] for h in hs]))
        why = None
        s = stem.get(hs[0]["i"])
        hollow = sum(1 for h in hs if h["sub"] == "hollow") * 2 > len(hs)
        if len({h["sub"] for h in hs}) > 1:
            conf *= 0.5
        n = 0
        if s is not None:
            # the value: the stem's beam-line + flag count; the per-component edges check it
            n_pairs, sure_pair, any_cand = 0, False, False
            for rel in ("stem_beam", "stem_flag"):
                for b in cb.get(rel, {}).get(s, []):
                    any_cand = True
                    p = P[(rel, s, b)]
                    k = int(np.argmax(p))
                    n_pairs += k
                    sure_pair |= k > 0 and float(p[k]) > 0.9
            pn = P.get(("stem_nbeam", s, -1))
            if pn is not None:
                n = int(np.argmax(pn))
                conf *= float(pn[n])
                if n > 0 and not any_cand:
                    conf *= 0.3                  # beams counted where no beam / flag is near
                elif n == 0 and sure_pair:
                    conf *= 0.5
            else:
                n = n_pairs
        if hollow:
            value = 2 if s is not None else 1
            if n:
                why = "hollow_beamed"
        elif s is None:
            value, why = 4, "stemless"
        else:
            value = VALUES.get(n)
            if value is None:
                value, why = 64, "beams"
        heads_t = []
        for h in hs:
            a = acc_of.get(h["i"])
            if a is not None:
                conf *= a[1]
                heads_t.append((h["pos"], ACC.get(G.acc_kind(by[a[0]]))))
            else:
                heads_t.append((h["pos"], None))
        nd = 0
        for h in hs:
            ds = dots_of.get(h["i"], [])
            nd = max(nd, min(2, len(ds)))
            for _d, p in ds:
                conf *= p
        t3p = [float(P[("head_t3", h["i"], -1)][1]) for h in hs if ("head_t3", h["i"], -1) in P]
        t3 = bool(t3p) and float(np.mean(t3p)) > 0.5
        if t3p:
            conf *= max(float(np.mean(t3p)), 1 - float(np.mean(t3p)))
        x = float(np.mean([h["cx"] for h in hs]))
        events.append({"kind": "note", "heads": heads_t, "pos": heads_t[0][0], "acc": heads_t[0][1],
                       "value": value, "dots": nd, "tup": 3 if t3 else 0, "tie": False, "ferm": False,
                       "x": x, "x0": min(h["x0"] for h in hs), "x1": max(h["x1"] for h in hs),
                       "conf": conf, "why": why, "_heads": hs, "stem": s})
    for r in rests:
        ds = dots_of.get(r["i"], [])
        conf = r["_conf"] * float(np.prod([p for _d, p in ds])) if ds else r["_conf"]
        events.append({"kind": "rest", "value": r["_val"], "dots": min(2, len(ds)), "tup": 0,
                       "x": r["cx"], "x0": r["x0"], "x1": r["x1"], "conf": conf, "why": None,
                       "tie": False, "ferm": False, "cy": r["cy"]})
    events.sort(key=lambda e: (e["x"], e["kind"]))
    # ties: arc from a head whose right end lands on a head of the same position
    all_heads = sorted(heads, key=lambda d: d["cx"])
    for e in events:
        if e["kind"] != "note":
            continue
        for h in e["_heads"]:
            arc, p = None, 0.0
            for c_ in cb.get("head_tie", {}).get(h["i"], []):
                v = tie_p(P, h["i"], c_)
                if v > p or (v == p and arc is not None and c_ < arc):
                    arc, p = c_, v
            if arc is None or p <= 0.5:
                if arc is not None:
                    e["conf"] *= 1 - p
                continue
            c = by[arc]
            tgt = [g for g in all_heads if g["cx"] > h["cx"] + G.PX_SP and abs(g["cx"] - c["rx"]) <= 2.5 * G.PX_SP
                   and abs(g["cy"] - c["ry"]) <= 2 * G.PX_SP]
            later = [g for g in all_heads if g["cx"] > h["cx"] + G.PX_SP]
            last = not later
            # the next head of the staff (an arc drawn short of it, or split at a barline, still
            # ties when the next note has the same position)
            nxt = min(later, key=lambda g: (g["cx"], g["cy"])) if later else None
            nxt_same = nxt is not None and nxt["pos"] == h["pos"] and abs(nxt["cy"] - h["cy"]) <= 0.6 * G.PX_SP
            if any(g["pos"] == h["pos"] for g in tgt) or (last and not tgt) or (not tgt and nxt_same):
                e["tie"] = True
                e["conf"] *= p
            else:
                e["conf"] *= 0.8
    # fermatas
    for (rel, a, _b), p in P.items():
        if rel != "script_ferm" or p[1] <= 0.5:
            continue
        s = by[a]
        near = [e for e in events if e["kind"] == "note" and e["x0"] - 1.5 * G.PX_SP <= s["cx"] <= e["x1"] + 1.5 * G.PX_SP]
        if near:
            # nearest in x; between events of one column (two voices) the one whose head is
            # nearest the script (above: the upper voice)
            e = min(near, key=lambda e: (abs(e["x"] - s["cx"]) + 0.1 * min(abs(h["cy"] - s["cy"]) for h in e["_heads"]),
                                         e["x"]))
            e["ferm"] = True
            e["conf"] *= float(p[1])
    # bars
    x_first = min([e["x0"] for e in events] + [segs[0][1] if segs else 0])
    clef, key, ck_conf = clef_key_found(nds, x_first)
    clef_found = clef is not None      # reader_job --checked-clef: "treble" by default is no reading
    clef = clef or "treble"
    toks = ["<bos>", "ctx:?", f"clef:{clef}", f"key:{key}"]
    tok_p = [1.0, 1.0, ck_conf, 1.0]
    bars_out = []
    mid_clefs = [d for d in nds if d["kind"] == "clef" and d["sub"] != "8" and d["cx"] > x_first]
    mid_keys = [d for d in nds if d["kind"] == "key" and d["cx"] > x_first + 2 * G.PX_SP
                and d["i"] not in acc_to]
    for bi, (lo, hi, kind) in enumerate(segs):
        evs = [e for e in events if lo <= e["x"] <= hi]
        why = next((e["why"] for e in evs if e["why"]), None)
        conf = float(np.prod([e["conf"] for e in evs])) if evs else 0.0
        bt = []
        # a clef / key / repeat inside the staff: the bar is left open (the "?" flags are not
        # written: the labels hold them rarely, a wrong one would make the bar wrong)
        if any(lo <= d["cx"] <= hi for d in mid_clefs):
            why = why or "clef_change"
        if any(lo <= d["cx"] <= hi for d in mid_keys):
            why = why or "key_change"
        two = any(_same_col(a_, b_) for a_, b_ in zip(evs, evs[1:]))
        vev = None
        if two:
            vev, vwhy = (voices_r2 if VOICES == "r2" else voices)(evs, by, bar_q, unison_extra(evs, by, cb, P, stem))
            if vev is None:
                why = why or vwhy
        for e in (vev or evs):
            bt += T.event_tokens(e)
        if vev is not None:
            total = bar_q if bar_q is not None else max(e["on"] + T.quarters(e["value"], e["dots"], e["tup"])
                                                         for e in vev)
            conf = float(np.prod([e["conf"] for e in vev]))
        else:
            total = sum((T.quarters(e["value"], e["dots"], e["tup"]) for e in evs), Fraction(0))
        full_rest = len(evs) == 1 and evs[0]["kind"] == "rest" and evs[0]["value"] == 1 and not evs[0]["dots"]
        if bar_q is not None and total != bar_q and not full_rest:
            why = why or "fill"
        if REPEAT_OPEN and (kind == "repeat" or (bi and segs[bi - 1][2] == "repeat")):
            why = why or "repeat"
        if not evs:
            why = why or "empty"
        if why is None and conf < OPEN_CONF:
            why = "low_conf"
        bt.append("|")
        toks += bt
        tok_p += [conf] * len(bt)
        bars_out.append({"conf": round(conf, 4), "open": why, "total": str(total), "x": [int(lo), int(hi)],
                         "notes": [round(e["conf"], 4) for e in evs]})
        if two:
            bars_out[-1]["two"] = True
            if DEBUG:
                bars_out[-1]["ev"] = [[int(e["x"]), int(e["x0"]), int(e["x1"]), e["kind"], e.get("pos"), e["value"], e["dots"],
                                       stem_dir(e, by) if e["kind"] == "note" else int(e.get("cy", 0)),
                                       len(e.get("heads") or []), round(e["conf"], 2),
                                       [e["stem"], float(by[e["stem"]]["cx"]), int(by[e["stem"]]["y0"]), int(by[e["stem"]]["y1"])]
                                       if e.get("stem") is not None else None,
                                       [int(h["cy"]) for h in e.get("_heads") or []]] for e in evs]
    toks.append("<eos>")
    tok_p.append(1.0)
    return {"tokens": toks, "ids": [T.TOK[t] for t in toks], "p": tok_p, "bars": bars_out,
            "clef": clef, "key": key, "clef_found": clef_found}


def unison_extra(evs, by, cb, P, stem):
    """heads shared by two voices: a stem of the bar that no head took, whose best head (link
    > 0.3) belongs to an event with a stem of the other direction -> [(duplicate event, voice)]."""
    taken = set(stem.values())
    heads = {h["i"]: e for e in evs if e["kind"] == "note" for h in e["_heads"]}
    out = []
    for e in evs:
        if e["kind"] != "note" or e.get("stem") is None:
            continue
        for h in e["_heads"]:
            for s in cb.get("head_stem", {}).get(h["i"], []):
                if s in taken or s == e["stem"] or float(P[("head_stem", h["i"], s)][1]) <= 0.3:
                    continue
                d = dict(e, stem=s, _heads=[h], heads=[next(x for x in e["heads"] if x[0] == h["pos"])],
                         conf=e["conf"] * float(P[("head_stem", h["i"], s)][1]))
                v0, v1 = stem_dir(e, by), stem_dir(d, by)
                if v0 and v1 and v0 != v1:
                    # the duplicate's value: the other stem's beam / flag count
                    pn = P.get(("stem_nbeam", s, -1))
                    n = int(np.argmax(pn)) if pn is not None else 0
                    d["value"] = (2 if h["sub"] == "hollow" else VALUES.get(n, 4))
                    d["x"] = h["cx"]
                    out.append((d, v1))
                    taken.add(s)
    del heads
    return out


def bar_q_of(r, mode, movements):
    if mode == "label":
        ct = next((T.VOCAB[t] for t in r["sets"]["truth"]["ids"]
                   if T.VOCAB[t].startswith("ctx:") and "/" in T.VOCAB[t]), None)
        if ct:
            num, den = (int(x) for x in ct[4:].split("/"))
            return Fraction(4 * num, den)
    if mode == "movement":
        t_ = (movements.get(str(r.get("mvt"))) or {}).get("time", "?")
        if "/" in str(t_):
            num, den = (int(x) for x in t_.split("/"))
            return Fraction(4 * num, den)
    return None


def cmd_eval(a):
    import torch
    from .graph_labels import hparts_test, hparts_fresh
    from .reader_markeval import load_rows
    from .reader_real import strip_file
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(a.threads)
    rd = GraphReader(a.model)
    movements = json.load(open(a.movements)) if a.movements else {}
    rows = load_rows(a.labels)
    k, n = (int(x) for x in a.shard.split("/"))
    out = open(a.staves, "w")
    for i, r in enumerate(rows):
        if i % n != k:
            continue
        if a.split == "hparts-test" and not hparts_test(r):
            continue
        if a.split == "hparts-fresh" and not hparts_fresh(r):
            continue
        z = np.load(strip_file(a.strips or r["_dir"], r["id"]))
        bq = bar_q_of(r, a.bar_q, movements)
        res = rd.read(z[f"m{r['j']}"], z[f"g{r['j']}"], bar_q=bq)
        s = r["sets"]["truth"]
        n_lab = len(s["spans"])
        n_rd = sum(1 for t in res["tokens"] if t == "|")
        out.write(json.dumps({"id": r["id"], "j": r["j"], "src": r.get("src"), "unit": r.get("unit"),
                              "mvt": r.get("mvt"), "voice": r.get("voice"),
                              "n_lab": n_lab, "n_rd": n_rd, "rd": res["tokens"], "bars": res["bars"],
                              "bar_q": str(bq) if bq is not None else None}, sort_keys=True) + "\n")
    out.close()


def cmd_evalsyn(a):
    import torch
    import cv2
    from .graph_labels import syn_staves, split_bar_tokens
    cv2.setNumThreads(1)
    torch.set_num_threads(a.threads)
    rd = GraphReader(a.model)
    items = syn_staves(a.syn, pages=("test", a.test_mod) if a.test_mod else None)
    # from the page after the training's last staff on
    first = a.skip
    if 0 < first < len(items):
        page = items[first - 1][3].rsplit("-", 1)[0]
        while first < len(items) and items[first][3].rsplit("-", 1)[0] == page:
            first += 1
    items = items[first:first + a.n]
    k, n = (int(x) for x in a.shard.split("/"))
    labs = {}
    import glob as _g
    for f in sorted(_g.glob(os.path.join(a.syn, "labels-*of*.jsonl"))):
        for line in open(f):
            p = json.loads(line)
            for j, s_ in enumerate(p["staves"]):
                labs[f"{p['page']}-0-{j}"] = s_["tokens"]
    out = open(a.out, "w")
    for i, (sf, j, bars, key) in enumerate(items):
        if i % n != k:
            continue
        z = np.load(sf)
        if f"m{j}" not in z.files:
            continue
        toks = labs.get(key) or []
        ct = next((t for t in toks if t.startswith(("ctx:", "time:")) and "/" in t), None)
        bq = None
        if ct:
            num, den = (int(x) for x in ct.split(":")[1].split("/"))
            bq = Fraction(4 * num, den)
        res = rd.read(z[f"m{j}"], z[f"g{j}"], bar_q=bq)
        out.write(json.dumps({"key": key, "n_lab": len(bars), "n_rd": sum(1 for t in res["tokens"] if t == "|"),
                              "lab": bars, "rd": res["tokens"], "bars": res["bars"], "lab_head": toks[:4],
                              "bar_q": str(bq) if bq is not None else None}, sort_keys=True) + "\n")
    out.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    y = sub.add_parser("evalsyn")
    y.add_argument("--syn", required=True)
    y.add_argument("--model", required=True)
    y.add_argument("--out", required=True)
    y.add_argument("--test-mod", type=int, default=0,
                   help="round 5: only the set's test slice, pages with (page // 2) %% N == 0 (use --skip 0)")
    y.add_argument("--skip", type=int, default=7000)
    y.add_argument("--n", type=int, default=1000)
    y.add_argument("--shard", default="0/1")
    y.add_argument("--threads", type=int, default=1)
    e = sub.add_parser("eval")
    e.add_argument("--labels", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--staves", required=True)
    e.add_argument("--strips", default=None)
    e.add_argument("--movements", default=None)
    e.add_argument("--bar-q", choices=("label", "movement", "staff", "none"), default="none")
    e.add_argument("--split", choices=("all", "hparts-test", "hparts-fresh"), default="all")
    e.add_argument("--shard", default="0/1")
    e.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    return {"eval": cmd_eval, "evalsyn": cmd_evalsyn}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
