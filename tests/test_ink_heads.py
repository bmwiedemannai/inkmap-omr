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


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ok")
