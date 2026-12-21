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
    assert got == [(60, "note"), (100, "note"), (140, "note"), (180, "false"), (301, "bar")], got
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
    # too few barline candidates: the staff is left out
    m = strip(heads=[(60, 4), (260, 4), (460, 4)], bars=[200])
    _o, _c, _tg, st = H.label_staff(m, [["p4", "d1", "|"]] * 3, [True] * 3)
    assert st["staves_barcount"] == 1


def test_extra_barline_candidate_is_chosen_out():
    # bar A (two heads) | bar B (two heads); a spurious barline candidate inside bar A
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6)], bars=[100, 200], width=480)
    toks = [["p2", "d2", "p4", "d2", "|"], ["p4", "d2", "p6", "d2", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True, True])
    assert st["staves_cuts_dp"] == 1 and st["bars_aligned"] == 2, st
    bars = {round(o["x"]): H.KINDS[t["kind"]] for o, t in zip(objs, tg) if o["typ"] == H.TYP_BAR}
    assert bars == {cuts[0]: "false", cuts[1]: "bar"}, (bars, cuts)
    assert [t["bar"] for o, t in zip(objs, tg) if o["typ"] == H.TYP_HEAD] == [0, 0, 1, 1]


def test_final_barline_and_false_candidate_in_the_last_bar():
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6)], bars=[200, 300, 420], width=480)
    toks = [["p2", "d2", "p4", "d2", "|"], ["p4", "d2", "p6", "d2", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True, True])
    bars = [H.KINDS[t["kind"]] for o, t in zip(objs, tg) if o["typ"] == H.TYP_BAR]
    assert bars == ["bar", "false", "bar"], (bars, st)


def test_repeat_sign_pair_is_one_boundary_its_last_line():
    # A | B :|| C | : the repeat sign's two lines are 2.5 spaces apart (two candidates, nothing
    # between them): one boundary, its last line; with a final barline the choice runs by clusters
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6), (460, 2), (540, 8)], bars=[200, 400, 420, 600],
              width=680)
    toks = [["p2", "d2", "p4", "d2", "|"], ["p4", "d2", "p6", "d2", "|"], ["p2", "d2", "p8", "d2", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True] * 3)
    assert st["staves_cuts_dp_clusters"] == 1 and st["bars_aligned"] == 3, st
    bars = [H.KINDS[t["kind"]] for o, t in zip(objs, tg) if o["typ"] == H.TYP_BAR]
    assert bars == ["bar", "false", "bar", "bar"], bars
    # without the final barline the natural choice (round 1)
    m2 = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6), (460, 2), (540, 8)], bars=[200, 400, 420], width=680)
    objs, cuts, tg, st = H.label_staff(m2, toks, [True] * 3)
    assert st["staves_cuts_natural"] == 1 and st["bars_aligned"] == 3, st
    bars = [H.KINDS[t["kind"]] for o, t in zip(objs, tg) if o["typ"] == H.TYP_BAR]
    assert bars == ["bar", "bar", "false"], bars
    # the r2s0/r2s1 labels (clusters first): the cluster's last line, also in the natural choice
    H.CLUSTER_FIRST = True
    try:
        _o, _c, tg1, st = H.label_staff(m, toks, [True] * 3)
        assert st["staves_cuts_dp"] == 1
        _o, _c, tg2, st = H.label_staff(m2, toks, [True] * 3)
        assert [H.KINDS[t["kind"]] for o, t in zip(_o, tg2) if o["typ"] == H.TYP_BAR] == ["bar", "false", "bar"]
    finally:
        H.CLUSTER_FIRST = False


def test_empty_bar_keeps_both_barlines():
    # A | (an empty bar: its whole rest not detected) | C, with a final barline: both barlines of
    # the empty bar are bar boundaries (the r2s0/r2s1 labels called the first one false)
    m = strip(heads=[(60, 2), (140, 4), (360, 2), (440, 8)], bars=[200, 240, 520], width=600)
    toks = [["p2", "d2", "p4", "d2", "|"], ["r", "d1", "|"], ["p2", "d2", "p8", "d2", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True] * 3)
    bars = [H.KINDS[t["kind"]] if t else None for o, t in zip(objs, tg) if o["typ"] == H.TYP_BAR]
    assert bars == ["bar", "bar", "bar"], (bars, st)


def test_tie_partner_targets():
    # p4 tied over the barline to p4; the last note tied out of the staff; a slur-like p2 -> p6
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6)], bars=[200], width=480)
    toks = [["p2", "d2", "p4", "d2", "~", "|"], ["p4", "d2", "p6", "d2", "~", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True, True])
    hs = [(i, round(o["x"])) for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD]
    tj = {x: tg[i]["tiej"] for i, x in hs}
    i260 = [i for i, x in hs if x == 260][0]
    assert tj == {60: H.TIE_NONE, 140: i260, 260: H.TIE_NONE, 340: H.TIE_END}, tj
    assert st["tie_partner_nextbar"] == 1 and st["tie_end"] == 1
    nx = H.next_heads(objs)
    ix = {x: i for i, x in hs}
    assert list(nx[ix[260]][:2]) == [ix[340], -1] and list(nx[ix[140]][:3]) == [ix[260], ix[340], -1]
    assert list(nx[ix[60]][:4]) == [ix[140], ix[260], ix[340], -1]
    assert list(H.next_heads(objs, M=2)[ix[60]]) == [ix[140], ix[260]]      # NXT_M slots at most


def test_tie_partner_slot_in_a_training_crop(tmp_path):
    from inkmap_omr import headread_model as HM
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6)], bars=[200], width=480)
    toks = [["p2", "d2", "p4", "d2", "~", "|"], ["p4", "d2", "p6", "d2", "~", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True, True])
    np.savez(tmp_path / "s.npz", m0=m, g0=np.full((128, 480), 255, np.uint8))
    rec = H.staff_record(["t", "", "s", 0], objs, cuts, tg, 480, {"strip": "s.npz", "set": "t"})
    import random
    _inp, _ox, _oy, _og, t, nxt = HM.make_item(rec, str(tmp_path), random.Random(0), train=False)
    slots = [int(x) for x in t[[i for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD], 10]]
    assert slots == [0, 2, 0, 1], slots          # none, the first next head, none, the staff's end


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


def probs(objs, kinds, ncls=5):
    """one-hot probabilities: kinds per candidate (index into H.KINDS), all else plain"""
    n = len(objs)
    return {"kind": np.stack([onehot(ncls, k) for k in kinds]),
            "dpos": np.stack([onehot(5, 2)] * n), "acc": np.stack([onehot(6, 0)] * n),
            "val": np.stack([onehot(8, 3)] * n), "dots": np.stack([onehot(3, 0)] * n),
            "tup": np.stack([onehot(2, 0)] * n), "ferm": np.stack([onehot(2, 0)] * n),
            "tie": np.stack([onehot(2, 0)] * n), "pair": np.zeros((n, n))}


def test_barline_decision_of_the_model():
    from fractions import Fraction
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6)], bars=[100, 200], width=480)
    objs, cuts = H.propose(m)
    kinds = [H.K_BAR if o["typ"] == H.TYP_BAR else 1 for o in objs]
    kinds[[i for i, o in enumerate(objs) if o["typ"] == H.TYP_BAR][0]] = 0     # not a barline
    pr = probs(objs, kinds, ncls=6)
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(1))
    assert [b["toks"] for b in bars] == [["p2", "d8", "p4", "d8", "|"], ["p4", "d8", "p6", "d8", "|"]]
    assert all(b["open"] is None for b in bars)
    bars = H.assemble(objs, cuts, pr, bars="all")
    assert len(bars) == 3


def test_tie_from_the_partner_head():
    from fractions import Fraction
    m = strip(heads=[(60, 2), (140, 4), (260, 4), (340, 6)], bars=[200], width=480)
    objs, cuts = H.propose(m)
    pr = probs(objs, [1 if o["typ"] == H.TYP_HEAD else 0 for o in objs])
    nxt = H.next_heads(objs)
    n = len(objs)
    tp = np.zeros((n, 2 + H.NXT_M))
    tp[:, 0] = 1.0                                     # no tie ...
    hs = [i for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD]
    tp[hs[0]] = 0
    tp[hs[0], 2 + 0] = 0.9                             # p2 -> p4 (another position: a slur)
    tp[hs[0], 0] = 0.1
    tp[hs[1]] = 0
    tp[hs[1], 2 + 0] = 0.8                             # p4 -> p4 over the barline: a tie
    tp[hs[1], 0] = 0.2
    tp[hs[3]] = 0
    tp[hs[3], 1] = 0.7                                 # the last note: out of the staff
    tp[hs[3], 0] = 0.3
    pr.update(tiep=tp, nxt=nxt)
    bars = H.assemble(objs, cuts, pr)
    assert [b["toks"] for b in bars] == [["p2", "d8", "p4", "d8", "~", "|"],
                                         ["p4", "d8", "p6", "d8", "~", "|"]], bars
    assert 0.75 < bars[0]["notes"][1][1] < 0.8          # the tie decision's probability counts
    bars = H.assemble(objs, cuts, pr, tie_rule=False)
    assert bars[0]["toks"].count("~") == 2              # p2 -> p4 kept without the rule
    bars = H.assemble(objs, cuts, pr, ties="flag")
    assert sum(b["toks"].count("~") for b in bars) == 0  # the flag says no tie anywhere
    pr["tie"] = np.stack([onehot(2, 1)] * n)            # the flag: a tie starts at every note
    tp[hs[1], 2 + 0], tp[hs[1], 0] = 0.3, 0.7          # partner p4 -> p4 weak, but the only partner
    bars = H.assemble(objs, cuts, pr, ties="flagpair")
    assert [b["toks"].count("~") for b in bars] == [1, 1], bars  # p4 over the barline, the end


def test_carry_tie_to_the_next_system():
    rows = [{"src": "bkp-fl", "id": "p-001", "j": 0, "unit": "u"}, {"src": "bkp-fl", "id": "p-001", "j": 1, "unit": "u"},
            {"src": "bkp-fl", "id": "p-002", "j": 0, "unit": "u"},
            {"src": "nba", "id": "n-1", "j": 3, "mvt": 1, "voice": "Ob1", "bars": [{"bar": 1}, {"bar": 2}]},
            {"src": "nba", "id": "n-2", "j": 3, "mvt": 1, "voice": "Ob1", "bars": [{"bar": 3}]}]
    nx = H.next_staff(rows)
    assert nx == {("bkp-fl", "p-001", 0): ("bkp-fl", "p-001", 1), ("bkp-fl", "p-001", 1): ("bkp-fl", "p-002", 0),
                  ("nba", "n-1", 3): ("nba", "n-2", 3)}, nx
    new = {("bkp-fl", "p-001", 0): {"rd": ["<bos>", "p4", "d2", "|", "p4", "d2", "~", "|", "<eos>"]},
           ("bkp-fl", "p-001", 1): {"rd": ["<bos>", "p4", "d2", "|", "p2", "d2", "~", "|", "<eos>"]},
           ("bkp-fl", "p-002", 0): {"rd": ["<bos>", "r", "d2", "|", "<eos>"]}}
    clefs = {k: "treble" for k in new}
    st = H.carry_ties(new, nx, clefs)
    assert st == {"end_ties": 2, "kept": 1, "dropped": 1}, st
    assert new[("bkp-fl", "p-001", 0)]["rd"].count("~") == 1          # p4 -> p4: a tie
    assert new[("bkp-fl", "p-001", 1)]["rd"].count("~") == 0          # p2 -> a rest: a slur


def test_two_heads_on_one_position_with_and_without_accidental():
    # a chord whose two heads land on one staff position, one with a sharp: assemble sorted the
    # (position, accidental) tuples and crashed comparing None with 1; now the bar is open (pos_clash)
    m = strip(heads=[(60, 4), (64, 4)], bars=[300])
    objs, cuts = H.propose(m)
    hs = [i for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD]
    if len(hs) < 2:                                     # touching heads merged by the detector maps
        objs = [dict(objs[hs[0]]), dict(objs[hs[0]], x=objs[hs[0]]["x"] + 1)] + \
            [o for o in objs if o["typ"] != H.TYP_HEAD]
        objs.sort(key=lambda o: (o["x"], -o["y"], o["typ"]))
        hs = [i for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD]
    n = len(objs)
    pr = probs(objs, [1 if o["typ"] == H.TYP_HEAD else 0 for o in objs])
    pr["acc"][hs[0]] = onehot(6, 1)                    # one head with a sharp, the other without
    pr["acc"][hs[1]] = onehot(6, 0)
    pr["pair"] = np.zeros((n, n))
    pr["pair"][hs[0], hs[1]] = pr["pair"][hs[1], hs[0]] = 0.99
    bars = H.assemble(objs, cuts, pr)
    assert bars[0]["open"] == "pos_clash", bars[0]


def test_text_ties_and_retie():
    """the BWV 248 text's ties (headread_text, ported from graphread 1b72ecf)"""
    from fractions import Fraction as F_
    from inkmap_omr import headread_text as X
    from inkmap_omr import reader_tokens as T
    toks = ["p4", "d4", "~", "p4", "d8", "p2", "d8", "p3", "d2", "|"]
    ev = T.parse(toks)[3][0]
    tbar = [(F_(0), 64, F_(3, 2), False), (F_(3, 2), 64, F_(1, 2), False), (F_(2), 62, F_(2), True)]
    assert X.text_ties(ev, tbar) == {0: True, 1: False, 2: False, 3: True}
    assert X.text_ties(ev, tbar[:2]) == {}
    assert X.retie_tokens(toks, X.text_ties(ev, tbar)) == ["p4", "d4", "~", "p4", "d8", "p2", "d8", "p3", "d2", "~", "|"]
    bt = X.BwvText("/nonexistent")
    bt.cache[(21, "B")] = [[(F_(0), None, F_(4), False)], [(F_(0), 55, F_(2), True), (F_(2), 55, F_(1), False),
                                                           (F_(3), 57, F_(1), False)]]
    assert bt.bar(21, "B", 3, "G3/3 A3/1") is bt.cache[(21, "B")][1]
    # tied notes kept apart (orchestra truth; graphread 050bc73): the bar is found and its inner tie set
    assert bt.bar(21, "B", 3, "G3/2 G3/1 A3/1") is bt.cache[(21, "B")][1]
    r2 = {"mvt": 21, "voice": "B", "bars": [{"bar": 3, "truth": "G3/2 G3/1 A3/1"}]}
    assert X.retie_row_bars(r2, [["p2", "d2", "p2", "d4", "p3", "d4", "|"]], bt)[0] == \
        [["p2", "d2", "~", "p2", "d4", "p3", "d4", "|"]]
    r = {"mvt": 21, "voice": "B", "bars": [{"bar": 3, "truth": "G3/3 A3/1"}]}
    nb, n = X.retie_row_bars(r, [["p2", "d2", "p2", "d4", "p3", "d4", "|"]], bt)
    assert nb == [["p2", "d2", "~", "p2", "d4", "p3", "d4", "|"]] and n == 1


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
