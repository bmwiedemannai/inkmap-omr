#!/usr/bin/env python3
"""Tie labels from the checked BWV 248 text (round 2, 20 Dec 2026; ported from graphread 1b72ecf,
graph_labels.BwvText / text_ties and graph_eval.retie_tokens, agent C's finding).

The NBA and BWV label rows come from reader v4's constrained decoding to the text, which leaves
out most ties over a barline (NBA heldout4: 223 of 388 bar-final text ties missing; training rows
nbaorch4-rv 1,270 of 2,062, bwvm3-rv 233 of 408).  Here a label bar's single-head notes get the
text's tie flags: tied when the text note sounding at the event's onset lasts beyond it, or ends
with it and is tied on; events the text does not settle keep the label's tie.  The text bar is the
measure near the row's bar number whose joined notes equal the row's truth string.

The text: partitur BWV248 gemeinfrei/data (bmw1 ~/pr/graph/bwvtext, <mvt>/voices/<part>.json and
<mvt>/orch/orch.json).
"""
import json
import os

from . import reader_tokens as T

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
    """raw text bar -> sorted ((onset, midi, quarters), ...) of its pitched notes, tied notes kept
    apart: the orchestra rows' truth strings keep them apart (round 3, ported from graphread
    050bc73: the first version compared joined notes only and left those rows' bars unmatched, so
    their inner ties stayed the label's)."""
    return tuple(sorted((o, m, d) for o, m, d, _t in bar if m is not None))


class BwvText:
    """the checked BWV 248 text with its tie flags.  bar(mvt, part, n, truth) -> the raw text
    bar [(onset, midi or None, quarters, tie to the next note)] that a label row's bar n (its
    "bar" field) was built from: the measure near n - 1 (+-3: the measure lists hold bars the
    registration's overrides delete) whose joined notes equal the row's truth string; None when
    none does (round 2b: a first version took measure n - 1 and mis-aligned rows whose part has
    deleted bars, e.g. mvt 21 B)."""

    def __init__(self, d):
        self.d, self.cache = d, {}

    def bars(self, mvt, part):
        k = (mvt, part)
        if k not in self.cache:
            from fractions import Fraction as Fr
            out = None
            vf = os.path.join(self.d, f"{mvt:02d}", "voices", f"{part}.json")
            of = os.path.join(self.d, f"{mvt:02d}", "orch", "orch.json")
            if os.path.exists(vf):
                out = [[(Fr(e[0]), e[1], Fr(e[2]), bool(e[3])) for e in m] for m in json.load(open(vf))["measures"]]
            elif os.path.exists(of):
                ms = json.load(open(of))["measures"]
                p = part.split("/")[0]
                if any(p in m for m in ms):
                    out = [[(Fr(e[0]), name_midi(pn) if pn else None, Fr(e[2]), bool(e[3]))
                            for layer in m.get(p, []) for e in layer for pn in (e[1] or [None])]
                           for m in ms]
            self.cache[k] = out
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


def retie_tokens(toks, tt):
    """a bar's tokens with the ties of tt ({event index: tied}) set: "~" after the k-th event's
    value, dots and t3 inserted or removed (grace values skipped)."""
    out, k, i, grace = [], -1, 0, False
    while i < len(toks):
        t = toks[i]
        out.append(t)
        i += 1
        if t == "g":
            grace = True
            continue
        if t[0] == "d" and t[1:].isdigit():
            if grace:
                grace = False
                continue
            k += 1
            while i < len(toks) and toks[i] in (".", "..", "t3"):
                out.append(toks[i])
                i += 1
            has = i < len(toks) and toks[i] == "~"
            want = tt.get(k, has)
            if has:
                i += 1
            if want:
                out.append("~")
    return out


def retie_row_bars(r, bars, text, only=None):
    """label bar token lists of an NBA / BWV row with the text's ties (bars without a truth, or
    whose text bar is not found, unchanged).  only: per bar whether to touch it.
    -> (new bars, number of bars changed)."""
    out, n = [], 0
    for b, lb in enumerate(bars):
        tb = r["bars"][b].get("bar") if b < len(r["bars"]) else None
        tr = r["bars"][b].get("truth") if b < len(r["bars"]) else None
        if tb is None or tr is None or (only is not None and not only[b]):
            out.append(lb)
            continue
        tt = text_ties((T.parse(list(lb))[3] or [[]])[0], text.bar(int(r.get("mvt") or 0), r.get("voice") or "", tb, tr))
        nb = retie_tokens(list(lb), tt) if tt else list(lb)
        n += nb != list(lb)
        out.append(nb)
    return out, n
