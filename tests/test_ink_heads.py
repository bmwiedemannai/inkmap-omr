#!/usr/bin/env python3
"""Tests of ink_heads.py on maps drawn by hand.

Usage: python -I test_ink_heads.py      (plain asserts, prints "ok")
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import ink_heads as H  # noqa: E402


def strip(heads_x, bars_x, width=600):
    """maps (32, 128, width): paper; filled heads (class 2, 1 x 0.8 sp) on the middle line at
    heads_x; barlines (class 26) through the staff at bars_x."""
    m = np.zeros((32, 128, width), np.uint8)
    m[0] = 255
    for x in heads_x:
        m[0, 61:67, x:x + 8] = 0
        m[2, 61:67, x:x + 8] = 255
    for x in bars_x:
        m[0, 40:88, x:x + 2] = 0
        m[26, 40:88, x:x + 2] = 255
    return m


RUN7 = ["ctx:2/4", "clef:treble", "key:0"] + ["p4", "d16"] * 7 + ["|"]


def test_head_counts():
    m = strip([40 + 30 * i for i in range(8)], [500])
    assert H.head_counts(m, 2) == [8, 0]


def test_repair_adds_the_missing_run_note():
    m = strip([40 + 30 * i for i in range(8)], [])
    out, edits = H.repair_runs(RUN7, m)
    assert out == ["ctx:2/4", "clef:treble", "key:0"] + ["p4", "d16"] * 8 + ["|"]
    assert len(edits) == 1


def test_no_repair_without_ink_evidence():
    m = strip([40 + 30 * i for i in range(7)], [])
    assert H.repair_runs(RUN7, m) == (RUN7, [])


def test_no_repair_when_bar_is_full():
    full = ["ctx:2/4", "clef:treble", "key:0"] + ["p4", "d16"] * 8 + ["|"]
    m = strip([40 + 30 * i for i in range(9)], [])
    assert H.repair_runs(full, m) == (full, [])


def test_repair_32nds():
    head = ["ctx:2/4", "clef:treble", "key:0"]
    # a quarter, then eight 32nds read as 16ths: one quarter too long -> the 16ths become 32nds
    bar = head + ["p4", "d4"] + ["p5", "d16"] * 8 + ["|"]
    out, edits = H.repair_32nds(bar)
    assert out == head + ["p4", "d4"] + ["p5", "d32"] * 8 + ["|"] and len(edits) == 1
    # a full bar is left alone
    full = head + ["p4", "d8"] + ["p5", "d16"] * 6 + ["|"]
    assert H.repair_32nds(full) == (full, [])
    # two runs that would each fit: ambiguous, left alone
    amb = head + ["p4", "d16"] * 4 + ["p4", "d8"] + ["p5", "d16"] * 4 + ["|"]
    assert H.repair_32nds(amb)[1] == []


def test_metre_per_bar():
    from fractions import Fraction as F
    head = ["clef:treble", "key:0"]
    b44 = ["p4", "d4"] + ["p5", "d16"] * 8 + ["p4", "d4", "|"]      # a full 4/4 bar
    b34 = ["time:3/4", "p4", "d2", ".", "|"]
    t = ["ctx:4/4"] + head + b44 + ["p3", "d1", "|"] + b34 + ["p4", "d2", ".", "|"]
    assert H.bar_metres(t) == [F(4), F(4), F(3), F(3)]
    # the 4/4 bars before the change to 3/4 are not measured by 3/4 (their 16ths stay)
    assert H.repair_32nds(t) == (t, [])
    # no metre known before the time signature: those bars are left alone, the ones after not
    long34 = ["p4", "d4"] + ["p5", "d16"] * 8 + ["p4", "d4", "|"]   # a quarter too long in 3/4
    t = ["ctx:?"] + head + long34 + b34 + long34
    assert H.bar_metres(t) == [None, F(3), F(3)]
    out, edits = H.repair_32nds(t)
    assert [e[0] for e in edits] == [2] and out[:len(t) - len(long34)] == t[:len(t) - len(long34)]


def test_no_repair_without_a_metre():
    m = strip([40 + 30 * i for i in range(8)], [])
    t = ["ctx:?"] + RUN7[1:]
    assert H.repair_runs(t, m) == (t, [])
    assert H.repair_32nds(t) == (t, [])


def test_bar_q_when_no_metre_is_read():
    # read gives the reader ctx:?: with the part's usual bar length the repairs act
    from fractions import Fraction as F
    m = strip([40 + 30 * i for i in range(8)], [])
    t = ["ctx:?"] + RUN7[1:]
    out, edits = H.repair_runs(t, m, bar_q=F(2))
    assert out == ["ctx:?"] + RUN7[1:-1] + ["p4", "d16", "|"] and len(edits) == 1
    head = ["ctx:?", "clef:treble", "key:0"]
    bar = head + ["p4", "d4"] + ["p5", "d16"] * 8 + ["|"]
    assert H.repair_32nds(bar, bar_q=F(2))[0] == head + ["p4", "d4"] + ["p5", "d32"] * 8 + ["|"]
    # a printed time signature wins over bar_q from its bar on; the bar carrying it is skipped
    long34 = ["p4", "d4"] + ["p5", "d16"] * 8 + ["p4", "d4", "|"]   # a quarter too long in 3/4
    t = head + long34 + ["time:3/4", "p4", "d2", ".", "|"] + long34
    assert H.bar_metres(t, F(4)) == [F(4), F(3), F(3)]
    assert [e[0] for e in H.repair_32nds(t, bar_q=F(4))[1]] == [2]


def test_bar_places():
    # a bar without an event (a multi-bar rest flag) keeps its place among the detector's bars
    t = ["ctx:?", "clef:treble", "key:0", "p4", "d1", "|", "?mr", "|", "p4", "d2", "p5", "d2", "|"]
    assert H.bar_places(t) == ([0, 2], 3)
    m = strip([40, 400, 460], [200, 300])
    assert H.head_counts(m, 3) == [1, 0, 2]
    assert H.bar_places(t[:6] + ["p4", "d4"]) == ([0, 1], 2)        # no closing barline


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ok")
