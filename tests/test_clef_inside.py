#!/usr/bin/env python3
"""Tests of reader_job --checked-clef on a line whose clef changes inside the line.

The sample is the Bassi staff of both systems of Mozart, Requiem, AMA p. 64, cut from homr's
layout (--line-starts) and from the page job's manifest (tests/data/*-req-ama-p-064.json):
system 1 starts in bass clef and changes to tenor clef before its fourth bar, system 2 starts
in tenor clef and changes back to bass clef in its first bar.  Until 26 Dec 2026 every reader
read such a line in homr's clef of its first bar as a whole.

Usage: python -I test_clef_inside.py      (plain asserts, prints "ok"), or pytest
"""
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_job as J  # noqa: E402

LAYOUT = os.path.join(HERE, "data", "layout-req-ama-p-064.json")
MANIFEST = os.path.join(HERE, "data", "manifest-req-ama-p-064.json")
SID = (0, 0)


def sample():
    """the sample's lines: [{bar number: manifest bar}] per layout staff (a bar belongs to the
    staff nearest to its notes, as reader_job places it), and the layout's line starts."""
    staffs, why = J.layout_starts(LAYOUT)
    assert why is None and len(staffs) == 2
    with open(MANIFEST, encoding="utf-8") as f:
        bars = json.load(f)["bars"]
    lines = [{} for _ in staffs]
    for b in bars:
        pts = [(n["x"], n["y"]) for n in b["notes"] if n["x"] is not None]
        d = [abs(float(np.mean([y - np.interp(x, xs, ys) for x, y in pts])))
             for xs, ys, _start, _space in staffs]
        lines[int(np.argmin(d))][int(b["id"].rsplit("/b", 1)[1])] = b
    return lines, [st[2] for st in staffs]


def witnesses(clef):
    """every witness read this clef at the line's start (read_steps' first yield)"""
    line = {SID: clef}
    part = Counter([clef] if clef else [])
    return J.clef_witnesses({r: {"part": {"P12": part}, "line": line} for r in ("m9", "v4", "head", "graph")})


def read(bars, own="bass", seen="start", starts=True, start=None, checked=True, told=None):
    """the reader's clef flow for one line, as read_steps' second step calls it: -> {bar: (the
    clef the bar is read in, source, why not homr's checked clef)}; the witnesses read homr's
    clef at the line's start unless `seen` says another."""
    homr = J.CLEF.get(bars[min(bars)]["clef"])
    if seen == "start":
        seen = witnesses(homr)
    passes = J.clef_passes(told, start, own, homr, "own", checked, starts, seen, SID, bars)
    out = {}
    for clef, src, clef0, _conf, why, only in passes:
        if start is None and told is None:
            assert clef0 == ((own or homr) if checked else None)     # the clef without the option
        for n in sorted(bars):
            if only is None or n in only:
                assert n not in out                                  # every bar in one pass
                out[n] = (clef, src, why)
    assert sorted(out) == sorted(bars) and (len(passes) == 1) == (passes[0][5] is None)
    return out


def test_the_sample_is_what_homr_wrote():
    lines, starts = sample()
    assert [sorted(ln) for ln in lines] == [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert [[ln[n]["clef"] for n in sorted(ln)] for ln in lines] == \
        [["F4", "F4", "F4", "C4"], ["C4", "F4", "F4", "F4"]]
    # the layout names the changes, not their places; both line starts are sure
    assert [(s["state"], s["clef"], s["clefs_inside"], s["read"]["clef_p"]) for s in starts] == \
        [("printed", "F4", ["C4"], 1.0), ("printed", "C4", ["F4"], 1.0)]
    assert J.line_starts(LAYOUT) is True


def test_clefs_inside():
    lines, _ = sample()
    assert J.clefs_inside(lines[0]) == {1: "bass", 2: "bass", 3: "bass", 4: "tenor"}
    assert J.clefs_inside(lines[1]) == {5: "tenor", 6: "bass", 7: "bass", 8: "bass"}
    # one clef: no change; an octave clef counts as its clef; a clef the reader cannot write
    # beside one it can is a change
    assert J.clefs_inside({n: lines[0][n] for n in (1, 2, 3)}) is None
    assert J.clefs_inside({1: {"clef": "G2"}, 2: {"clef": "G2-8"}}) is None
    assert J.clefs_inside({1: {"clef": "G2"}, 2: {"clef": "percussion"}}) == {1: "treble", 2: None}
    assert J.clefs_inside({1: {"clef": "percussion"}, 2: {"clef": "percussion"}}) is None
    assert J.clefs_inside({}) is None


HOMR, OWN = ("homr", None), ("own", "clefs_inside")


def test_a_line_with_a_clef_change_inside_is_not_read_in_its_start_clef():
    """the defect: system 2 (tenor clef, bass clef from the second bar on) was read in tenor
    clef as a whole, its three bass bars a fifth up.  Now the bars before the first change
    keep homr's checked clef of the line's start, the bars from the change on are read as
    without the option (the reader's own clef of the part: bass) and say why."""
    lines, _ = sample()
    assert read(lines[1]) == {5: ("tenor",) + HOMR, 6: ("bass",) + OWN, 7: ("bass",) + OWN,
                              8: ("bass",) + OWN}
    # system 1: bass clef, tenor clef from the fourth bar on; a reader whose own clef is not the
    # line's start clef: three bars on homr's checked clef, the fourth as without the option
    assert read(lines[0], own="alto") == {1: ("bass",) + HOMR, 2: ("bass",) + HOMR,
                                          3: ("bass",) + HOMR, 4: ("alto",) + OWN}
    for ln in lines:
        got, off = read(ln), read(ln, checked=False)
        assert all(v == ("bass", "own", None) for v in off.values())
        # no bar from the change on is read in another clef than with --checked-clef off
        assert all(got[n][0] == off[n][0] for n in ln if got[n][1] != "homr")
    # a reader that read no clef on the part takes the reading's first clef there, as without
    # the option, and says it is not the checked one
    assert read(lines[1], own=None)[6] == ("tenor", "reading", "clefs_inside")
    # the same bars without the change (the three bass bars alone): homr's checked clef, as before
    tail = {n: lines[1][n] for n in (6, 7, 8)}
    assert set(read(tail, own="tenor").values()) == {("bass",) + HOMR}
    head = {n: lines[0][n] for n in (1, 2, 3)}
    assert set(read(head, own="tenor").values()) == {("bass",) + HOMR}


def test_where_the_change_is_and_how_many():
    lines, _ = sample()
    bars = {**lines[0], **lines[1]}

    def with_clefs(clefs):
        return {n: dict(bars[n], clef=c) for n, c in zip(sorted(bars), clefs)}

    def sources(clefs, own="alto"):
        return [v[1] for _n, v in sorted(read(with_clefs(clefs), own=own).items())]
    # two changes in one line (bass, tenor, bass again), and three: homr's clef up to the FIRST
    # change only; a later bar on the start clef again is not taken back (the changes between
    # are homr's unchecked reading)
    got = read(with_clefs(["F4", "F4", "C4", "C4", "F4", "F4", "F4", "F4"]), own="alto")
    assert [got[n] for n in sorted(got)] == [("bass",) + HOMR] * 2 + [("alto",) + OWN] * 6
    assert sources(["F4", "C4", "F4", "C4", "C4", "C4", "C4", "C4"]) == ["homr"] + ["own"] * 7
    # a change in the first bar, after its first note: the manifest has the new clef from the
    # second bar on (the sample's system 2): only the first bar is on the start clef
    assert sources(["C4"] + ["F4"] * 7) == ["homr"] + ["own"] * 7
    # a second clef before the first note (homr: start clef C4, clefs_inside [F4]): every bar of
    # the manifest stands on the clef that holds, the line has no change and takes that clef
    line = with_clefs(["F4"] * 8)
    assert J.clefs_inside(line) is None
    assert set(read(line, own="tenor").values()) == {("bass",) + HOMR}
    # a change in the last bar after its first note, or a clef for the next line at the line's
    # end, does not show in the bars: the line is read with its start clef as before (the last
    # bar then differs from homr's after the change and stays open)
    assert set(read(with_clefs(["C4"] * 8), own="bass").values()) == {("tenor",) + HOMR}
    # a clef the reader cannot write from the second bar on (All mein Gedanken, bass clef with
    # an 8 below): the first bar on homr's clef, the others as without the option
    assert sources(["G2"] + ["F4-8"] * 7, own="bass") == ["homr"] + ["own"] * 7
    # an octave clef is no change
    assert sources(["G2", "G2-8"] * 4) == ["homr"] * 8


def test_the_other_reasons_come_first_and_a_sure_start_does_not_help():
    """the line start's confidence (clef_p 1.0, state printed, every witness on homr's clef) says
    nothing about a change inside: homr's layout has no confidence and no place for it, so the
    bars after it never take homr's clef, however sure the start is.  A line that is not read
    with homr's clef for another reason keeps that reason on every bar (its bytes are unchanged)."""
    lines, starts = sample()
    ln = lines[1]
    assert starts[1]["read"]["clef_p"] == 1.0 and starts[1]["state"] == "printed"
    assert [v[1:] for v in read(ln).values()] == [HOMR, OWN, OWN, OWN]
    # no layout / a layout without line starts
    assert set(read(ln, starts=None).values()) == {("bass", "own", "no_layout")}
    assert set(read(ln, starts=False).values()) == {("bass", "own", "no_line_starts")}
    # a marked line
    assert set(read(ln, start={"state": "doubt"}).values()) == {("bass", "own", "mark:doubt")}
    # the witnesses do not confirm homr's start clef
    assert set(read(ln, seen=witnesses("bass")).values()) == {("bass", "own", "unconfirmed")}
    # --checked-clef on (no witnesses asked): the same split
    assert [v[1:] for v in read(ln, seen=None).values()] == [HOMR, OWN, OWN, OWN]
    # --checked-clef off: one pass, nothing said
    assert set(read(ln, checked=False).values()) == {("bass", "own", None)}
    # a carried or told clef is not homr's start clef: nothing changes there
    carried = {"state": "carried", "clef": "F4", "key": -2, "conf": 1.0}
    assert set(read(ln, start=carried).values()) == {("bass", "carried", None)}
    assert set(read(ln, told="tenor").values()) == {("tenor", "told", None)}
    # without the line's bars (the old call): one pass with checked_ctx's result
    one = J.checked_ctx(None, None, "bass", "tenor", "own", True, True, witnesses("tenor"), SID)
    assert one[:2] == ("tenor", "homr")
    assert J.clef_passes(None, None, "bass", "tenor", "own", True, True, witnesses("tenor"), SID) \
        == [one + (None,)]


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
