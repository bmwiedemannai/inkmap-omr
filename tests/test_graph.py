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


def test_decode_two_voices_whole_notes():
    """round 5: two stemless hollow heads of one column that are no chord are two whole notes, the
    upper in v1, the lower in v2 (the same reading as a chord); the metre decides."""
    nds = [_n(0, "head", 15, 76, 25, 84, "hollow", pos=0),
           _n(1, "head", 16, 52, 26, 60, "hollow", pos=6)]
    P = {("head_kind", 0, -1): np.array([1.0, 0, 0]), ("head_kind", 1, -1): np.array([1.0, 0, 0]),
         ("head_head", 0, 1): np.array([0.9, 0.1])}
    out = R.decode(nds, [(0, 60, None)], sorted(P), P, bar_q=Fraction(4))
    assert out["bars"][0]["open"] is None and out["bars"][0]["two"]
    assert out["tokens"][4:-1] == ["v1", "p6", "d1", "v2", "p0", "d1", "|"]
    out = R.decode(nds, [(0, 60, None)], sorted(P), P, bar_q=Fraction(3))
    assert out["bars"][0]["open"] == "voices_fill"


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


def test_clef_default_is_not_a_reading():
    """clef_key writes "treble" where no clef stands left of the first event; clef_key_found
    says None there (reader_job --checked-clef: a default is no witness of homr's clef)."""
    assert R.clef_key_found([], 100) == (None, 0, 1.0) and R.clef_key([], 100) == ("treble", 0, 1.0)
    sp = G.PX_SP

    def piece(sub, x0=2 * sp, w=2 * sp):
        return {"kind": "clef", "sub": sub, "cx": x0 + w / 2, "cy": G.CENTRE, "x0": x0, "x1": x0 + w - 1,
                "y0": G.CENTRE - 2 * sp, "y1": G.CENTRE + 2 * sp, "area": 4 * sp * w}
    assert R.clef_key_found([piece("f")], 20 * sp)[0] == "bass" == R.clef_key([piece("f")], 20 * sp)[0]
    assert R.clef_key_found([piece("g")], 20 * sp)[0] == "treble"
    # a clef right of the first event, or a sliver narrower than a space: none found
    assert R.clef_key_found([piece("f", x0=30 * sp)], 20 * sp)[0] is None
    assert R.clef_key_found([piece("f", w=sp // 2)], 20 * sp)[0] is None
    assert R.clef_key([piece("f", w=sp // 2)], 20 * sp)[0] == "treble"


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")


def _two_voice_nodes():
    """2/2 bar: beat 1 a half note up (pos 6) over two quarters down (pos 0, pos 1); beat 2 both
    parts on one stem (a chord pos 2 + pos 5, half)."""
    nds = [_n(0, "head", 15, 52, 25, 60, "hollow", pos=6), _n(1, "stem", 25, 28, 25, 56),
           _n(2, "head", 16, 76, 26, 84, "filled", pos=0), _n(3, "stem", 16, 80, 16, 108),
           _n(4, "head", 50, 72, 60, 80, "filled", pos=1), _n(5, "stem", 50, 76, 50, 104),
           _n(6, "head", 90, 68, 100, 76, "hollow", pos=2), _n(7, "head", 90, 56, 100, 64, "hollow", pos=5),
           _n(8, "stem", 100, 30, 100, 72)]
    P = {("head_stem", 0, 1): np.array([0.01, 0.99]), ("head_stem", 2, 3): np.array([0.01, 0.99]),
         ("head_stem", 4, 5): np.array([0.01, 0.99]), ("head_stem", 6, 8): np.array([0.01, 0.99]),
         ("head_stem", 7, 8): np.array([0.01, 0.99]), ("head_head", 0, 2): np.array([0.9, 0.1])}
    for h in (0, 2, 4, 6, 7):
        P[("head_kind", h, -1)] = np.array([1.0, 0, 0])
    for s in (1, 3, 5, 8):
        P[("stem_nbeam", s, -1)] = np.array([1.0, 0, 0, 0, 0])
    return nds, P


def test_decode_two_voices_sweep_shared_stem():
    """round 5: a voice holds while the other moves, then both parts share a stem: the chord is
    written without a voice mark and moves both voices; each voice fills the metre."""
    nds, P = _two_voice_nodes()
    out = R.decode(nds, [(0, 120, None)], sorted(P), P, bar_q=Fraction(4))
    assert out["bars"][0]["open"] is None, out["bars"]
    bar = out["tokens"][4:-1]
    assert bar == ["v1", "p6", "d2", "v2", "p0", "d4", "v2", "p1", "d4", "p2", "+", "p5", "d2", "|"], bar
    ev = T.parse(out["tokens"])[3]
    notes = sorted((m[0], m[1], m[2]) for m in T.to_voices(ev, "treble", 0)[0][0])
    assert [n[0] for n in notes] == ["0", "0", "1", "2", "2"] and [n[2] for n in notes] == ["1", "2", "1", "2", "2"]
    assert R.decode(nds, [(0, 120, None)], sorted(P), P, bar_q=Fraction(3))["bars"][0]["open"] == "voices_fill"


def test_decode_two_voices_stem_against_the_sweep():
    """the second quarter under the held half note has its stem up: the stems contradict the
    voices' onsets, the bar is open with the reason."""
    nds, P = _two_voice_nodes()
    nds[5] = _n(5, "stem", 60, 48, 60, 76)
    out = R.decode(nds, [(0, 120, None)], sorted(P), P, bar_q=Fraction(4))
    assert out["bars"][0]["open"] == "voices_dir"


def test_decode_one_voice_bar_has_no_two_flag():
    nds = [_n(0, "head", 15, 76, 25, 84, "filled", pos=0), _n(1, "stem", 25, 50, 25, 80),
           _n(2, "head", 55, 68, 65, 76, "filled", pos=2), _n(3, "stem", 65, 44, 65, 72)]
    P = {("head_kind", 0, -1): np.array([1.0, 0, 0]), ("head_kind", 2, -1): np.array([1.0, 0, 0]),
         ("head_stem", 0, 1): np.array([0.02, 0.98]), ("head_stem", 2, 3): np.array([0.02, 0.98]),
         ("stem_nbeam", 1, -1): np.array([1.0, 0, 0, 0, 0]), ("stem_nbeam", 3, -1): np.array([1.0, 0, 0, 0, 0])}
    out = R.decode(nds, [(0, 80, None)], sorted(P), P, bar_q=Fraction(2))
    assert out["tokens"][4:-1] == ["p0", "d4", "p2", "d4", "|"] and "two" not in out["bars"][0]
    assert out["bars"][0]["open"] is None


def _truth_note(on, v, value, pos, **kw):
    d = {"on": on, "v": v, "value": value, "dots": 0, "tie": False, "cont": False, "ferm": False,
         "stem": {0: "auto", 1: "up", 2: "down"}[v], "heads": [{"pos": p, "midi": 60 + p, "acc": None} for p in pos]}
    d.update(kw)
    return d


def test_match_bar_two_merged_and_side_by_side_unison():
    """round 5: the two-voice truth against detected heads: a unison is one head (both voices own
    it) or two heads side by side; a wrong head count does not match."""
    tb = {"notes": [_truth_note("0", 1, 4, [4]), _truth_note("0", 2, 4, [4]),
                    _truth_note("1", 1, 4, [6]), _truth_note("1", 2, 4, [1])],
          "rests": []}
    h = lambda i, x, pos: _n(i, "head", x - 5, 80 - 4 * pos - 4, x + 5, 80 - 4 * pos + 4, "filled", pos=pos)  # noqa: E731
    merged = [h(0, 20, 4), h(1, 60, 1), h(2, 61, 6)]
    hm, rm, why = L.match_bar_two(tb, merged)
    assert why is None and rm == []
    assert {d["i"]: own for d, own in hm} == {0: [(0, 0), (1, 0)], 1: [(3, 0)], 2: [(2, 0)]}
    side = [h(0, 20, 4), h(3, 31, 4), h(1, 60, 1), h(2, 61, 6)]
    hm, rm, why = L.match_bar_two(tb, side)
    assert why is None and sorted(len(own) for _d, own in hm) == [1, 1, 1, 1]
    assert L.match_bar_two(tb, merged[:2])[2] == "heads"


def test_bar_samples_two_shared_head_has_two_stems():
    """a merged unison (quarter up + eighth down on one head): both stems are the head's, each
    carries its own voice's number of flags; the heads of two voices are no chord."""
    from collections import Counter
    tb = {"notes": [_truth_note("0", 1, 4, [4]), _truth_note("0", 2, 8, [4]),
                    _truth_note("1/2", 2, 8, [1])],
          "rests": [{"on": "1", "v": 0, "value": 4, "dots": 0, "full": False}]}
    nds = [_n(0, "head", 15, 60, 25, 68, "filled", pos=4), _n(1, "stem", 25, 36, 25, 64),
           _n(2, "stem", 15, 64, 15, 92), _n(3, "flag", 15, 84, 20, 92),
           _n(4, "head", 45, 72, 55, 80, "filled", pos=1), _n(5, "stem", 45, 76, 45, 104),
           _n(6, "flag", 45, 96, 50, 104), _n(7, "rest", 80, 56, 86, 72)]
    cands = G.candidates(nds)
    st = Counter()
    smp = L.bar_samples_two(tb, nds, 0, 120, cands, st)
    assert smp is not None, st
    got = {(rel, a, b): t for rel, a, b, t in smp}
    assert got[("head_stem", 0, 1)] == 1 and got[("head_stem", 0, 2)] == 1 and got[("head_stem", 4, 5)] == 1
    assert got[("stem_nbeam", 1, -1)] == 0 and got[("stem_nbeam", 2, -1)] == 1 and got[("stem_nbeam", 5, -1)] == 1
    assert got[("stem_flag", 2, 3)] == 1 and got[("rest_val", 7, -1)] == G.REST_VALUES.index(4)
    assert all(t == 0 for (rel, _a, _b), t in got.items() if rel == "head_head")


def test_staff_sets_voice_marks_or_shared_events_same_reading():
    """the reading is the set of (onset, pitch, length): two voices written apart and the same
    notes written as a chord of both voices are one reading; the class is by the voices' rhythms."""
    from inkmap_omr import graph_eval as E
    head = ["<bos>", "ctx:?", "clef:treble", "key:0"]
    a = E.staff_sets(head + ["v1", "p6", "d2", "v2", "p0", "d2", "|", "v1", "p6", "d2", "v2", "p0", "d4", "v2", "p1", "d4", "|"])
    b = E.staff_sets(head + ["p0", "+", "p6", "d2", "|", "p4", "d2", "|"])
    assert a[0][0] == b[0][0] and a[0][2] == "same" and b[0][2] == "one"
    assert a[1][2] == "own" and len(a[1][0]) == 3 and a[1][0] != b[1][0]


def test_tokens_truth2_onsets_per_voice():
    """a generated two-voice bar without truth2: the tokens give the same form (onsets per voice,
    an unmarked event on both voices' time, stems by voice)."""
    ev = T.parse(["<bos>", "ctx:?", "clef:treble", "key:0", "v1", "p6", "d2", "v2", "p0", "d4", "v2", "acc:#", "p1", "d4",
                  "p2", "+", "p5", "d2", "r", "d1", "|", "<eos>"])[3][0]
    tb = L.tokens_truth2(ev)
    assert [(n["on"], n["v"], n["stem"], [h["pos"] for h in n["heads"]]) for n in tb["notes"]] == \
        [("0", 1, "up", [6]), ("0", 2, "down", [0]), ("1", 2, "down", [1]), ("2", 0, "auto", [2, 5])]
    assert tb["notes"][2]["heads"][0]["acc"] == 1 and tb["rests"] == [{"on": "4", "v": 0, "value": 1, "dots": 0, "full": True}]


def test_decode_chord_on_a_split_stem():
    """round 5: the detector cuts a chord's stem at the inner head: two stems in one line, each head
    takes the piece next to it.  Equal values: one chord (no voice marks); values that differ: open."""
    def nodes():
        return [_n(0, "head", 15, 76, 25, 84, "filled", pos=0), _n(1, "stem", 25, 62, 25, 78),
                _n(2, "head", 15, 52, 25, 60, "filled", pos=6), _n(3, "stem", 25, 28, 25, 54),
                _n(4, "head", 55, 68, 65, 76, "filled", pos=2), _n(5, "stem", 65, 44, 65, 72)]
    P = {("head_stem", 0, 1): np.array([0.02, 0.98]), ("head_stem", 2, 3): np.array([0.02, 0.98]),
         ("head_stem", 4, 5): np.array([0.02, 0.98]), ("head_head", 0, 2): np.array([0.9, 0.1])}
    for h in (0, 2, 4):
        P[("head_kind", h, -1)] = np.array([1.0, 0, 0])
    for s_ in (1, 3, 5):
        P[("stem_nbeam", s_, -1)] = np.array([1.0, 0, 0, 0, 0])
    out = R.decode(nodes(), [(0, 80, None)], sorted(P), P, bar_q=Fraction(2))
    assert out["bars"][0]["open"] is None, out["bars"]
    assert out["tokens"][4:-1] == ["p0", "+", "p6", "d4", "p2", "d4", "|"]
    P[("stem_nbeam", 3, -1)] = np.array([0.0, 1.0, 0, 0, 0])      # the outer piece counts a flag, the inner none
    out = R.decode(nodes(), [(0, 80, None)], sorted(P), P, bar_q=Fraction(2))
    assert out["bars"][0]["open"] == "voices_stem"
    import os
    old = R.VOICES
    R.VOICES = "r2"
    try:
        P[("stem_nbeam", 3, -1)] = np.array([1.0, 0, 0, 0, 0])
        assert R.decode(nodes(), [(0, 80, None)], sorted(P), P, bar_q=Fraction(2))["bars"][0]["open"] == "voices"
    finally:
        R.VOICES = old


def test_decode_two_voices_a_second_apart_side_by_side():
    """round 5: two voices a second apart are printed side by side (no overlap in x): the sweep by
    overlap misses the metre, the second pass takes them as one column."""
    nds = [_n(0, "head", 15, 64, 25, 72, "filled", pos=3), _n(1, "stem", 25, 40, 25, 68),
           _n(2, "head", 26, 68, 36, 76, "filled", pos=2), _n(3, "stem", 26, 72, 26, 100),
           _n(4, "head", 60, 56, 70, 64, "filled", pos=5), _n(5, "stem", 70, 32, 70, 60),
           _n(6, "head", 61, 76, 71, 84, "filled", pos=0), _n(7, "stem", 61, 80, 61, 108)]
    P = {("head_stem", 0, 1): np.array([0.01, 0.99]), ("head_stem", 2, 3): np.array([0.01, 0.99]),
         ("head_stem", 4, 5): np.array([0.01, 0.99]), ("head_stem", 6, 7): np.array([0.01, 0.99])}
    for h in (0, 2, 4, 6):
        P[("head_kind", h, -1)] = np.array([1.0, 0, 0])
    for s_ in (1, 3, 5, 7):
        P[("stem_nbeam", s_, -1)] = np.array([1.0, 0, 0, 0, 0])
    out = R.decode(nds, [(0, 90, None)], sorted(P), P, bar_q=Fraction(2))
    assert out["bars"][0]["open"] is None, out["bars"]
    assert out["tokens"][4:-1] == ["v1", "p3", "d4", "v2", "p2", "d4", "v1", "p5", "d4", "v2", "p0", "d4", "|"]
    # the metre decides between the two column readings: in a 3-beat bar the same heads are two
    # notes after each other (both parts on each) and one column; without a metre the bar is open
    out = R.decode(nds, [(0, 90, None)], sorted(P), P, bar_q=Fraction(3))
    assert out["tokens"][4:-1] == ["p3", "d4", "p2", "d4", "v1", "p5", "d4", "v2", "p0", "d4", "|"]
    assert R.decode(nds, [(0, 90, None)], sorted(P), P)["bars"][0]["open"] == "voices_fill"
