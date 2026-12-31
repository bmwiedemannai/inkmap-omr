#!/usr/bin/env python3
"""Repair of a double dot homr read as one dot (31 Dec 2026; work/ddot/REPORT-repair.md).

+ddot (reader_job.dot_hole) finds such a bar by the hole behind the short note and leaves it open.  Here the hole
is filled: the dotted value D becomes 7/6 D and all that follows moves by D/6.  The repaired bar is offered when it has
one voice, then has the usual length of its part or of the system (measured after all such repairs of the job), and
the vote accepts it: a reader counts as a witness when its word is homr's bar with none, some or all of the holes
filled, and at least one reader reads a double dot there itself.  Every other check of the rule stays; lifts and +mpick are not used.
The bar itself stays open; "repair" carries the repaired notes, for consumers that know the field.
Pure functions, no clock, no model."""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations

from . import vote_lifts as L

HOLES = 4            # more holes than this in a bar: not repaired


def timed(notes):
    from .reader_job import _timed
    return _timed(notes)[0]


def fill(events):
    """events of one voice [(onset, dur, ...)] -> (events, [(onset, dur) of each hole's dotted value, onsets as read])"""
    from .reader_job import dot_hole
    out, holes, moved = [tuple(e) for e in events], [], Fraction(0)
    while len(holes) <= HOLES:
        hole = dot_hole([{"onset": str(e[0]), "dur": str(e[1]), "rest": e[2] is None, "voice": "1"} for e in out])
        if hole is None:
            return out, holes
        on, d = Fraction(hole[0]), Fraction(hole[1])
        out = [stretch(e, on, d) for e in out]
        holes.append((on - moved, d))         # holes are found from left to right
        moved += d / 6
    return None, holes


def stretch(e, on, d):
    """an event after the value d at `on` has become 7/6 d"""
    o, v = e[0], e[1]
    if o == on and v == d:
        return (o, v + d / 6, *e[2:])
    return (o + d / 6 if o >= on + d else o, v, *e[2:])


def words(events, holes):
    """{number of filled holes: [word]} for homr's events with every subset of the holes filled; a word: sorted
    (onset, midi, dur, tied) of the notes"""
    out = defaultdict(list)
    for n in range(len(holes) + 1):
        for some in combinations(holes, n):
            ev, moved = list(events), Fraction(0)
            for on, d in sorted(some):
                ev = [stretch(e, on + moved, d) for e in ev]
                moved += d / 6
            out[n].append(sorted({(o, p, d, t) for o, d, p, t in ev if p is not None}))
    return out


def midi(n):
    from .reader_job import STEP
    return None if n.get("rest") or not n.get("step") else 12 * (n["octave"] + 1) + STEP[n["step"]] + (n.get("alter") or 0)


def repaired(notes):
    """a manifest bar -> {"notes": the notes with new "onset" and "dur", "holes", "events"} or None: no hole, more
    than one voice, too many holes"""
    from .reader_job import dot_hole
    if dot_hole(notes) is None or len({n.get("voice") or "1" for n in notes}) != 1:
        return None
    events = [(on, Fraction(n["dur"]), midi(n), bool(n.get("tie"))) for on, n in timed(notes)]
    new, holes = fill(events)
    if new is None:
        return None
    return {"notes": [dict(n, onset=str(e[0]), dur=str(e[1])) for n, e in zip(notes, new)], "holes": holes, "events": events}


def reader_seen(op, homr_words):
    """a reader's opinion against homr's bar with some holes filled -> (agrees, ties agree, holes it fills) or None"""
    if op.get("reading") is None or op["reading"] == "R":
        return None
    word = sorted({(o, p, d) for o, p, d, _t in L.parse_word(op["reading"])})
    for n in sorted(homr_words):
        for w in homr_words[n]:
            if word == sorted({(o, p, d) for o, p, d, _t in w}):
                ties = None if op.get("reading_t") is None else sorted(set(L.parse_word(op["reading_t"]))) == w
                return True, ties, n
    return None


def judge(rule, bar, rep, full):
    """the vote on the repaired bar: ({reader: holes it fills}, confidence) or the reason it is refused"""
    from .reader_vote import decide_bar
    if not full:
        return "length"
    homr_words, ops, seen = words(rep["events"], rep["holes"]), {"homr": {}}, {}
    for name, op in bar["readers"].items():
        op = {k: v for k, v in op.items() if k not in ("mpick", "clefw", "homr_tc")}
        s = reader_seen(op, homr_words)
        if s:
            seen[name] = s[2]
            op.update(homr=True, homr_t=s[1] if op.get("homr_t") is not None or s[2] else None)
            if "fill_ok" in op:
                op["fill_ok"] = True
            if op.get("open") == "fill":       # the reader's own bar was short by the same hole
                op["open"] = None
        elif op.get("homr"):
            op["homr"] = False
        ops[name] = op
    checks = dict(bar.get("checks") or {}, homr_fill="ok", sys_fill="ok", ddot=True)
    if "m9" in seen:
        checks["fill"] = True
    d = decide_bar(dict(rule, mpick=False, lifts=[]), ops, checks, bar)
    return (seen, d.get("conf")) if d["accepted"] else d["reason"]


def repairs(man, bars, rule):
    """{bar id: {"kind": "ddot", "notes", "holes", "readers": {name: holes it fills}, "conf",
    "refused": why or None}}
    for the open bars of a job; bars: the vote's bars (reader_job output)"""
    from .reader_job import homr_bar, other_lengths, part_lengths, system_length
    new, pages = {}, []
    for page in man["pages"]:
        line = []
        for b in page["bars"]:
            rep = repaired(b["notes"])
            if rep:
                new[b["id"]] = rep
            line.append(dict(b, notes=rep["notes"]) if rep else b)
        pages.append(dict(page, bars=line))
    if not new:
        return {}
    man2 = dict(man, pages=pages)
    usual = {p: Counter(c).most_common(1)[0][0] for p, c in part_lengths(man2).items()}
    others, out = other_lengths(man2), {}
    for k, rep in new.items():
        bar = bars.get(k)
        if not bar or bar["agrees"]:
            continue
        q = homr_bar(rep["notes"])[1]
        full = q in (usual.get(k.split("/")[0]), system_length(*others[k]))
        got = judge(rule, bar, rep, full)
        ok = isinstance(got, tuple)
        seen, conf = got if ok else ({}, None)
        sure = any(seen.values())
        out[k] = {"kind": "ddot", "holes": [[str(o), str(d)] for o, d in rep["holes"]], "notes": rep["notes"],
                  "readers": seen, "conf": conf if sure else None, "refused": None if sure else "no reader sees two dots" if ok else got}
    return out


def record(rep):
    """what a bar's "repair" field says: onset and value per note of the manifest bar, in its order"""
    return dict(rep, notes=[[n["onset"], n["dur"]] for n in rep["notes"]])
