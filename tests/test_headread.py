#!/usr/bin/env python3
"""Tests of headread.py (candidates, label alignment, assembly) on maps drawn by hand.

Usage: python -I test_headread.py      (plain asserts, prints "ok"), or pytest
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import headread as H  # noqa: E402


def row_of(pos):
    """strip row of the centre of a head at staff position pos."""
    return int(round(H.Y0 - 4 * pos))


def strip(heads=(), rests=(), bars=(), width=600, hollow=()):
    """maps (32, 128, width): filled heads (class 2, 10 x 9 px) at (x, pos), hollow ones
    (class 16) at hollow, rests (class 5, 6 x 14 px) at x on the middle line, barlines
    (class 26) through the staff."""
    m = np.zeros((32, 128, width), np.uint8)
    m[0] = 255
    for (x, p), k in [(h, 2) for h in heads] + [(h, 16) for h in hollow]:
        y = row_of(p)
        m[0, y - 4:y + 5, x - 5:x + 5] = 0
        m[k, y - 4:y + 5, x - 5:x + 5] = 255
    for x in rests:
        m[0, 57:71, x - 3:x + 3] = 0
        m[5, 57:71, x - 3:x + 3] = 255
    for x in bars:
        m[0, 47:81, x:x + 2] = 0
        m[26, 47:81, x:x + 2] = 255
    return m


def test_propose_heads_rests_bars():
    m = strip(heads=[(60, 2), (100, 4)], rests=[140], bars=[300])
    objs, cuts = H.propose(m)
    assert cuts == [301]                  # the centre of the barline's 2 columns
    kinds = [(o["typ"], round(o["x"])) for o in objs]
    assert kinds == [(0, 60), (0, 100), (1, 140), (2, 301)], kinds
    assert abs(H.pos_of_y(objs[0]["y"]) - 2) < 0.3


def test_touching_heads_are_two_candidates():
    # a third stacked on one stem: two heads touching vertically
    m = strip(heads=[(80, 2), (80, 4)])
    objs, _cuts = H.propose(m)
    hs = sorted(H.pos_of_y(o["y"]) for o in objs if o["typ"] == 0)
    assert len(hs) == 2 and abs(hs[0] - 2) < 0.6 and abs(hs[1] - 4) < 0.6, hs


def test_hollow_head_is_one_candidate():
    m = strip(hollow=[(80, 3)])
    m[16, row_of(3) - 1:row_of(3) + 2, 77:83] = 0           # the hole
    objs, _cuts = H.propose(m)
    assert sum(o["typ"] == 0 for o in objs) == 1


def test_align_bar_with_a_false_detection():
    m = strip(heads=[(60, 2), (100, 4), (140, 4), (180, 13)], bars=[300])
    toks = [["p2", "d8", "p4", "d8", "p4", "d4", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    assert st["bars_aligned"] == 1, st
    got = [(round(o["x"]), H.KINDS[t["kind"]]) for o, t in zip(objs, tg) if t is not None]
    assert got == [(60, "note"), (100, "note"), (140, "note"), (180, "false")], got
    vals = [H.VAL_LIST[t["val"]] for t in tg if t is not None and t["val"] >= 0]
    assert vals == [8, 8, 4]


def test_run_with_one_head_missing_is_left_out():
    m = strip(heads=[(60, 4), (100, 4), (140, 4)], bars=[300])
    toks = [["p4", "d8", "p4", "d8", "p4", "d8", "p4", "d8", "|"]]
    _o, _c, tg, st = H.label_staff(m, toks, [True])
    assert st["bars_out_noalign"] == 1 and all(t is None for t in tg)


def test_ambiguous_duplicate_is_left_out():
    # two candidates fit the one label head equally well
    m = strip(heads=[(60, 4), (90, 4)], bars=[300])
    toks = [["p4", "d2", "|"]]
    _o, _c, tg, st = H.label_staff(m, toks, [True])
    assert st["bars_out_ambiguous"] == 1, st


def test_double_bar_is_one_cut_and_empty_start_is_no_bar():
    m = strip(heads=[(160, 4)], bars=[100, 300, 306])
    objs, cuts = H.propose(m)
    # 100: a start barline after an empty segment (no bar); 300 + 306: one double bar
    assert cuts == [304], cuts           # mean of the two line centres 301 and 307
    assert [o["typ"] for o in objs] == [0, 2]


def test_bar_count_must_fit():
    m = strip(heads=[(60, 4)], bars=[200, 400])
    _o, _c, _tg, st = H.label_staff(m, [["p4", "d1", "|"]], [True])
    assert st["staves_barcount"] == 1


def onehot(n, k):
    v = np.full(n, 0.001)
    v[k] = 1.0
    return v / v.sum()


def test_assemble_tokens_and_open():
    from fractions import Fraction
    m = strip(heads=[(60, 2), (100, 4), (140, 6)], rests=[180], bars=[300])
    objs, cuts = H.propose(m)
    n = len(objs)
    pr = {"kind": np.stack([onehot(5, 1)] * 3 + [onehot(5, 3)] + [onehot(5, 0)] * (n - 4)),
          "dpos": np.stack([onehot(5, 2)] * n),
          "acc": np.stack([onehot(6, 1)] + [onehot(6, 0)] * (n - 1)),
          "val": np.stack([onehot(8, 3)] * n),
          "dots": np.stack([onehot(3, 0)] * n), "tup": np.stack([onehot(2, 0)] * n),
          "tie": np.stack([onehot(2, 0)] * n), "ferm": np.stack([onehot(2, 0)] * n),
          "pair": np.zeros((n, n))}
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(2))
    assert bars[0]["toks"] == ["acc:#", "p2", "d8", "p4", "d8", "p6", "d8", "r", "d8", "|"], bars[0]
    assert bars[0]["open"] is None and bars[0]["conf"] > 0.9
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(3))
    assert bars[0]["open"] == "fill"
    # a chord: two heads on one stem linked by the pair score
    m = strip(heads=[(60, 2), (78, 6), (140, 4)], bars=[300])
    objs, cuts = H.propose(m)
    n = len(objs)
    pr["kind"] = np.stack([onehot(5, 1)] * 3 + [onehot(5, 0)] * (n - 3))
    for k in ("dpos", "acc", "val", "dots", "tup", "tie", "ferm"):
        pr[k] = pr[k][:n]
    pr["pair"] = np.zeros((n, n))
    pr["pair"][0, 1] = pr["pair"][1, 0] = 0.99
    bars = H.assemble(objs, cuts, pr)
    assert bars[0]["toks"] == ["acc:#", "p2", "+", "p6", "d8", "p4", "d8", "|"], bars[0]


def test_one_whole_rest_is_the_full_bar_rest():
    m = strip(rests=[150], bars=[300])
    objs, cuts = H.propose(m)
    n = len(objs)
    pr = {"kind": np.stack([onehot(5, 3)] + [onehot(5, 0)] * (n - 1)),
          "dpos": np.stack([onehot(5, 2)] * n), "acc": np.stack([onehot(6, 0)] * n),
          "val": np.stack([onehot(8, 0)] * n), "dots": np.stack([onehot(3, 1)] * n),
          "tup": np.stack([onehot(2, 0)] * n), "ferm": np.stack([onehot(2, 0)] * n),
          "tie": np.stack([onehot(2, 0)] * n), "pair": np.zeros((n, n))}
    bars = H.assemble(objs, cuts, pr)
    assert bars[0]["toks"] == ["r", "d1", "|"], bars[0]


def test_tie_to_another_position_is_dropped():
    from fractions import Fraction
    m = strip(heads=[(60, 2), (100, 4), (140, 4), (180, 6)], bars=[300])
    objs, cuts = H.propose(m)
    n = len(objs)
    pr = {"kind": np.stack([onehot(5, 1)] * 4 + [onehot(5, 0)] * (n - 4)),
          "dpos": np.stack([onehot(5, 2)] * n), "acc": np.stack([onehot(6, 0)] * n),
          "val": np.stack([onehot(8, 3)] * n), "dots": np.stack([onehot(3, 0)] * n),
          "tup": np.stack([onehot(2, 0)] * n), "ferm": np.stack([onehot(2, 0)] * n),
          "tie": np.stack([onehot(2, 1)] * n),            # every note tied
          "pair": np.zeros((n, n))}
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(2))
    # p2 -> p4: slur, dropped; p4 -> p4: tie, kept; p4 -> p6: dropped; p6 is the staff's last note: kept
    assert bars[0]["toks"] == ["p2", "d8", "p4", "d8", "~", "p4", "d8", "p6", "d8", "~", "|"], bars[0]
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(2), tie_rule=False)
    assert bars[0]["toks"].count("~") == 4


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
