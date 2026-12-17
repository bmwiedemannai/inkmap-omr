import numpy as np

from inkmap_omr import ink_heads as H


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
