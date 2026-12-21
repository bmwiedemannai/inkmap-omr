#!/usr/bin/env python3
"""Tests of the learned notation graph (graph_nodes, graph_labels, graph_read decode).

Usage: PYTHONPATH=<pytest dir> python -m pytest tests/test_graph.py
"""
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import graph_nodes as G  # noqa: E402
from inkmap_omr import graph_labels as L  # noqa: E402
from inkmap_omr import graph_read as R  # noqa: E402
from inkmap_omr import reader_tokens as T  # noqa: E402


def ellipse(m, cls, cx, cy, rx=5.5, ry=4.0):
    yy, xx = np.mgrid[:m.shape[1], :m.shape[2]]
    m[cls][((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1] = 255


def strip(width=240):
    m = np.zeros((32, 128, width), np.uint8)
    m[0] = 255
    for k in range(5):
        m[1, 48 + 8 * k, :] = 255
    return m


def test_pos_rows():
    assert G.pos_of(80) == 0 and G.pos_of(64) == 4 and G.pos_of(48) == 8 and G.pos_of(88) == -2


def test_nodes_split_and_positions():
    m = strip()
    ellipse(m, 2, 40, 80)                 # p0 single
    ellipse(m, 2, 100, 80)                # a third: p0 + p2 touching
    ellipse(m, 2, 100, 72)
    m[3, 50:78, 45] = 255                 # stem of the first head
    nds = G.nodes(m)
    heads = [d for d in nds if d["kind"] == "head"]
    assert sorted(d["pos"] for d in heads) == [0, 0, 2]
    assert any(d["kind"] == "stem" for d in nds)
    assert [d["i"] for d in nds] == list(range(len(nds)))
    # deterministic
    assert [(d["kind"], d["cx"], d["cy"]) for d in G.nodes(m)] == [(d["kind"], d["cx"], d["cy"]) for d in nds]


def test_bars_cut_at_barlines():
    m = strip()
    ellipse(m, 2, 40, 80)
    ellipse(m, 2, 160, 72)
    m[26, 48:81, 120:122] = 255
    nds = G.nodes(m)
    segs = G.bars(m, nds)
    assert len(segs) == 2
    assert segs[0][1] < 120 < segs[1][0]


def test_head_columns_order_bottom_up():
    hs = [{"cx": 10.0, "cy": 70.0, "pos": 2}, {"cx": 10.5, "cy": 80.0, "pos": 0},
          {"cx": 30.0, "cy": 60.0, "pos": 5}]
    assert [h["pos"] for h in L.head_columns(hs)] == [0, 2, 5]


def test_match_bar_one_spurious_head():
    toks = ["p0", "d4", "p2", "d4", "|"]
    ev = T.parse(toks)[3][0]
    nds = [{"i": 0, "kind": "head", "cx": 20.0, "cy": 80.0, "pos": 0},
           {"i": 1, "kind": "head", "cx": 40.0, "cy": 60.0, "pos": 5},
           {"i": 2, "kind": "head", "cx": 60.0, "cy": 72.0, "pos": 2}]
    assign, spur, why = L.match_bar(ev, nds)
    assert why is None and spur == [1] and assign[0]["ev"] == 0 and assign[2]["ev"] == 1


def _n(i, kind, x0, y0, x1, y1, sub=None, **kw):
    d = {"i": i, "kind": kind, "sub": sub, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
         "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "area": (x1 - x0 + 1) * (y1 - y0 + 1), "conf": 1.0}
    d.update(kw)
    return d


def test_decode_beamed_16ths_and_rest():
    nds = [_n(0, "head", 15, 76, 25, 84, "filled", pos=0),
           _n(1, "stem", 25, 50, 25, 80),
           _n(2, "head", 35, 68, 45, 76, "filled", pos=2),
           _n(3, "stem", 45, 44, 45, 72),
           _n(4, "beam", 25, 44, 45, 52),
           _n(5, "rest", 60, 60, 66, 70)]
    segs = [(0, 80, None)]
    P = {("head_kind", 0, -1): np.array([0.99, 0.0, 0.01]), ("head_kind", 2, -1): np.array([0.99, 0.0, 0.01]),
         ("head_stem", 0, 1): np.array([0.02, 0.98]), ("head_stem", 2, 3): np.array([0.02, 0.98]),
         ("stem_beam", 1, 4): np.array([0.0, 0.03, 0.97, 0, 0]),
         ("stem_beam", 3, 4): np.array([0.0, 0.03, 0.97, 0, 0]),
         ("rest_val", 5, -1): np.array([0.01, 0, 0, 0.98, 0.01, 0, 0, 0, 0]),
         ("head_t3", 0, -1): np.array([0.99, 0.01]), ("head_t3", 2, -1): np.array([0.99, 0.01])}
    cands = sorted(P)
    out = R.decode(nds, segs, cands, P, bar_q=Fraction(1))
    bar = out["tokens"][4:-1]
    assert bar == ["p0", "d16", "p2", "d16", "r", "d2", "|"]
    assert out["bars"][0]["open"] == "fill"          # 1/2 + half rest != a quarter bar
    out = R.decode(nds, segs, cands, P, bar_q=Fraction(5, 2))
    assert out["bars"][0]["open"] is None and 0.8 < out["bars"][0]["conf"] < 1


def test_decode_two_voices_open():
    nds = [_n(0, "head", 15, 76, 25, 84, "hollow", pos=0),
           _n(1, "head", 16, 52, 26, 60, "hollow", pos=6)]
    P = {("head_kind", 0, -1): np.array([1.0, 0, 0]), ("head_kind", 1, -1): np.array([1.0, 0, 0]),
         ("head_head", 0, 1): np.array([0.9, 0.1])}
    out = R.decode(nds, [(0, 60, None)], sorted(P), P)
    assert out["bars"][0]["open"] == "voices"


def test_bars_keep_empty_stretch():
    """round 2: an empty stretch between two barlines (a whole-bar rest the detector missed) is a
    bar; a narrow one (< EMPTY_MIN spaces) is not; empty stretches split by a repeat-kind
    barline are one bar."""
    m = strip(400)
    ellipse(m, 2, 40, 80)
    m[26, 48:81, 80:82] = 255                  # barline
    m[26, 48:81, 140:142] = 255                # barline: 80..140 is empty, 7 spaces
    ellipse(m, 2, 170, 72)
    m[26, 48:81, 200:202] = 255
    m[26, 48:81, 215:217] = 255                # 200..215: < 3 spaces, empty
    ellipse(m, 2, 250, 72)
    m[26, 48:81, 280:282] = 255
    nds = G.nodes(m)
    segs = G.bars(m, nds)
    assert len(segs) == 4, segs
    assert segs[1][0] > 80 and segs[1][1] < 140
    assert len(G.bars(m, nds, empty=False)) == 3


def test_tie_p_logit_mean():
    P = {("head_tie", 0, 1): np.array([0.6, 0.4]), ("tie_end", 0, 1): np.array([0.1, 0.9])}
    p = R.tie_p(P, 0, 1)
    lg = (np.log(0.4 / 0.6) + np.log(0.9 / 0.1)) / 2
    assert abs(p - 1 / (1 + np.exp(-lg))) < 1e-9 and p > 0.5
    assert abs(R.tie_p({("head_tie", 0, 1): np.array([0.3, 0.7])}, 0, 1) - 0.7) < 1e-9


def test_decode_two_voices_stems():
    """two half notes on one beat: the upper with its stem up (v1), the lower with its stem down
    (v2); 2/4 bar -> v1 p6 d2 v2 p0 d2."""
    nds = [_n(0, "head", 15, 52, 25, 60, "hollow", pos=6),
           _n(1, "stem", 25, 28, 25, 56),
           _n(2, "head", 16, 76, 26, 84, "hollow", pos=0),
           _n(3, "stem", 16, 80, 16, 108)]
    P = {("head_kind", 0, -1): np.array([1.0, 0, 0]), ("head_kind", 2, -1): np.array([1.0, 0, 0]),
         ("head_stem", 0, 1): np.array([0.01, 0.99]), ("head_stem", 2, 3): np.array([0.01, 0.99]),
         ("head_head", 0, 2): np.array([0.9, 0.1]),
         ("stem_nbeam", 1, -1): np.array([1.0, 0, 0, 0, 0]), ("stem_nbeam", 3, -1): np.array([1.0, 0, 0, 0, 0])}
    out = R.decode(nds, [(0, 60, None)], sorted(P), P, bar_q=Fraction(2))
    assert out["bars"][0]["open"] is None, out["bars"]
    assert out["tokens"][4:-1] == ["v1", "p6", "d2", "v2", "p0", "d2", "|"]
    out = R.decode(nds, [(0, 60, None)], sorted(P), P, bar_q=Fraction(4))
    assert out["bars"][0]["open"] == "voices_fill"


def test_hay_tie_skip():
    text = {("fl", 4): {"notes": [["0", 72, "4"]], "status": "agreed"},
            ("fl", 5): {"notes": [["0", 74, "4"]], "status": "agreed"},
            ("fl", 6): {"notes": [["0", 74, "4"]], "status": "agreed"}}
    r = {"voice": "fl", "bars": [{"bar": 5}, {"bar": 6}]}
    st = __import__("collections").Counter()
    bars = [["p3", "d1", "~", "|"], ["p4", "d1", "~", "|"]]
    assert L.hay_tie_skip(r, bars, [True, True], text, st) == [{0}, set()]
    assert st["ties_text_forbids"] == 1 and st["ties_text_allows"] == 1


def test_text_ties():
    """text tie targets: a bar-final note tied in the text; a printed piece of one longer text
    note (quarter ~ eighth for a dotted quarter); an untied note."""
    F_ = Fraction
    toks = ["p4", "d4", "~", "p4", "d8", "p2", "d8", "p3", "d2", "|"]
    ev = T.parse(toks)[3][0]
    tbar = [(F_(0), 64, F_(3, 2), False), (F_(3, 2), 64, F_(1, 2), False), (F_(2), 62, F_(2), True)]
    assert L.text_ties(ev, tbar) == {0: True, 1: False, 2: False, 3: True}
    assert L.text_ties(ev, tbar[:2]) == {}                       # the bar lengths differ


def test_bwv_text_bar_by_truth():
    F_ = Fraction
    bt = L.BwvText("/nonexistent")
    bt.cache[(21, "B")] = [[(F_(0), None, F_(4), False)], [(F_(0), 55, F_(2), True), (F_(2), 55, F_(1), False), (F_(3), 57, F_(1), False)],
                           [(F_(0), 52, F_(4), False)]]
    assert L.truth_key("G3/3 A3/1") == ((F_(0), 55, F_(3)), (F_(3), 57, F_(1)))
    assert bt.bar(21, "B", 3, "G3/3 A3/1") is bt.cache[(21, "B")][1]      # found one measure earlier
    assert bt.bar(21, "B", 3, "C4/4") is None
    assert bt.bar(21, "B", 3, "G3/2 G3/1 A3/1") is bt.cache[(21, "B")][1]  # tied notes kept apart (orchestra truth)


def test_retie_tokens():
    from inkmap_omr import graph_eval as E
    toks = ["g", "p3", "d8", "p4", "d4", ".", "~", "p4", "d8", "t3", "a:st", "|"]
    assert E.retie_tokens(toks, {0: False, 1: True}) == ["g", "p3", "d8", "p4", "d4", ".", "p4", "d8", "t3", "~", "a:st", "|"]
    assert E.retie_tokens(toks, {}) == toks


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
