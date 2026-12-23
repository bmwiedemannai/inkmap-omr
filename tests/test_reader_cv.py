#!/usr/bin/env python3
"""Tests of reader_cv.py (label rows with chords / two voices written from the text) and of the
head and graph label builders on such rows, on maps drawn by hand.

Usage: python -I test_reader_cv.py      (plain asserts, prints "ok"), or pytest
"""
import os
import sys
from collections import Counter
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from inkmap_omr import graph_labels as GL  # noqa: E402
from inkmap_omr import headread as H  # noqa: E402
from inkmap_omr import reader_cv as C  # noqa: E402
from inkmap_omr import reader_tokens as T  # noqa: E402
from test_headread import strip  # noqa: E402


def test_values():
    assert C.dur_value(Fr(1)) == (4, 0, 0) and C.dur_value(Fr(3, 2)) == (4, 1, 0)
    assert C.dur_value(Fr(1, 3)) == (8, 0, 3) and C.dur_value(Fr(5, 4)) is None


def test_chords_and_voices_from_one_line():
    # one onset, one length: a chord of the single voice
    ev, why = C.split_voices([("0", 60, "1", None), ("0", 64, "1", None), ("1", 62, "1", None)])
    assert why is None and ev == [(Fr(0), 0, [60, 64], Fr(1), None), (Fr(1), 0, [62], Fr(1), None)]
    # a held note over a moving line: two voices, the higher note voice 1
    ev, why = C.split_voices([("0", 72, "2", None), ("0", 60, "1", None), ("1", 62, "1", None)])
    assert why is None and [(o, v, m) for o, v, m, _d, _t in ev] == \
        [(Fr(0), 1, [72]), (Fr(0), 2, [60]), (Fr(1), 2, [62])]
    # three notes sounding at once in an overlapping bar: no target
    assert C.split_voices([("0", 72, "2", None), ("0", 60, "1", None), ("0", 64, "1", None),
                           ("1", 62, "1", None)])[1] == "three_notes"
    # two given voices: each one line
    ev, why = C.staff_events([[("0", 72, "1", None)], [("0", 60, "2", None)]])
    assert why is None and [(v, m) for _o, v, m, _d, _t in ev] == [(1, [72]), (2, [60])]
    assert C.staff_events([[("0", 72, "2", None), ("1", 71, "1", None)], []])[1] == "voice_overlaps"


def test_spelling_by_head_and_key():
    # treble: C5 = pos 5; in two sharps C#5 (73) stands at pos 5, D flat would stand at pos 6
    assert C.key_alter(2, 0) == 1 and C.key_alter(2, 3) == 1 and C.key_alter(2, 1) == 0
    assert C.key_alter(-1, 6) == -1 and C.key_alter(0, 6) == 0
    assert C.spell(73, "treble", 0, 2, [5.1]) == (5, None)
    assert C.spell(73, "treble", 0, 2, [6.0]) == (6, None)            # the only head: D flat
    assert C.spell(73, "treble", 0, 2, [5.0, 6.0]) == (5, None)       # both: the key's spelling
    assert C.spell(73, "treble", 0, 0, [5.0, 6.0]) == (None, "spelling")
    assert C.spell(73, "treble", 0, 0, [2.0]) == (None, "no_head")


def cv_row(m, bars_in, clef="treble", key=0):
    st = Counter()
    row = C.staff_row({"src": "t", "id": "p-001", "part": "ob", "clef": clef, "shift": 0, "key": key,
                       "bars": bars_in}, m, 0, "t-cv", st)
    return row, st


def test_row_tokens_and_refusals():
    # bar 1: chord C5+E5 (quarter) then D5; bar 2: G5 half over E5 D5 (two voices)
    m = strip(heads=[(60, 5), (60, 7), (120, 6), (360, 7), (420, 6)], hollow=[(362, 9)], bars=[300, 580])
    bars_in = [{"bar": 0, "voices": [[("0", 72, "1", None), ("0", 76, "1", None), ("1", 74, "1", None)]]},
               {"bar": 1, "voices": [[("0", 79, "2", None), ("0", 76, "1", None), ("1", 74, "1", None)]]}]
    row, st = cv_row(m, bars_in)
    assert row is not None and st["bars_chord"] == 1 and st["bars_voices"] == 1, st
    s = row["sets"]["truth"]
    toks = [T.VOCAB[i] for i in s["ids"]]
    bars = [toks[lo:hi + 1] for lo, hi in s["spans"]]
    assert bars[0] == ["p5", "+", "p7", "d4", "p6", "d4", "|"], bars
    assert bars[1] == ["v1", "p9", "d2", "v2", "p7", "d4", "v2", "p6", "d4", "|"], bars
    assert s["forced"] == [True, True] and row["cv"]["unknown"] == ["acc", "ferm", "pair", "rest", "tie"]
    assert row["bars"][0]["cols"] == [[0], [1]] and row["bars"][1]["cols"] == [[0, 1], [2]]
    # a head the text does not have: no target for that bar
    m2 = strip(heads=[(60, 5), (60, 7), (120, 6), (200, 2), (360, 7), (420, 6)], hollow=[(362, 9)],
               bars=[300, 580])
    row, st = cv_row(m2, bars_in)
    assert row["sets"]["truth"]["forced"] == [False, True] and st["bars_out_head_count"] == 1
    # a text note without a head: no target
    m3 = strip(heads=[(60, 5), (120, 6), (360, 7), (420, 6)], hollow=[(362, 9)], bars=[300, 580])
    row, st = cv_row(m3, bars_in)
    assert row["sets"]["truth"]["forced"] == [False, True] and st["bars_out_no_head"] == 1


def test_clef_fit():
    m = strip(heads=[(60, 5), (120, 6), (180, 7), (240, 8)], bars=[300])
    ev = [[(Fr(k), 0, [p], Fr(1), None) for k, p in enumerate((72, 74, 76, 77))]]
    heads, cuts = C.heads_of(m)
    f = C.fit_clef(ev, [(0.0, 300.0)], heads)
    assert f[0] == "treble" and f[1] == 0 and f[2] == 1.0 and f[3] < 0.9, f


def head_targets(m, bars_in):
    row, _st = cv_row(m, bars_in)
    s = row["sets"]["truth"]
    toks = [T.VOCAB[i] for i in s["ids"]]
    bars = [toks[lo:hi + 1] for lo, hi in s["spans"]]
    cols = [b["cols"] for b in row["bars"]]
    return H.label_staff(m, bars, s["forced"], cols=cols), bars, cols, row


def test_head_builder_on_a_cv_row():
    # as above, with a rest candidate in bar 2 (the text has no rests: it gets no target)
    m = strip(heads=[(60, 5), (60, 7), (120, 6), (360, 7), (420, 6)], hollow=[(362, 9)], rests=[500],
              bars=[300, 580])
    bars_in = [{"bar": 0, "voices": [[("0", 72, "1", None), ("0", 76, "1", None), ("1", 74, "1", None)]]},
               {"bar": 1, "voices": [[("0", 79, "2", None), ("0", 76, "1", None), ("1", 74, "1", None)]]}]
    (objs, cuts, tg, st), _bars, _cols, _row = head_targets(m, bars_in)
    assert st["bars_aligned"] == 2 and st["cv_bars_chord"] == 1 and st["cv_bars_voices"] == 1, st
    by_x = {(round(o["x"]), round(H.pos_of_y(o["y"]))): t for o, t in zip(objs, tg)}
    rest = [t for o, t in zip(objs, tg) if o["typ"] == H.TYP_REST]
    assert rest == [None]
    a, b = by_x[(60, 5)], by_x[(60, 7)]
    assert H.KINDS[a["kind"]] == "note" and a["ev"] == b["ev"] >= 0          # one chord
    assert a["acc"] == a["tie"] == a["ferm"] == a["tiej"] == -1              # the text does not say
    assert H.VAL_LIST[a["val"]] == 4 and a["dots"] == 0
    hi = next(t for (x, p), t in by_x.items() if p == 9)
    lo = next(t for (x, p), t in by_x.items() if p == 7 and x > 300)
    assert H.VAL_LIST[hi["val"]] == 2 and H.VAL_LIST[lo["val"]] == 4
    assert hi["ev"] >= 0 and lo["ev"] >= 0 and hi["ev"] != lo["ev"]          # two lengths: two stems
    # two voices, one length at one onset: the pair is not known (second head: no event id)
    m2 = strip(heads=[(60, 5), (60, 9), (120, 6), (120, 8)], bars=[300])
    b2 = [{"bar": 0, "voices": [[("0", 79, "1", None), ("1", 77, "1", None)],
                                [("0", 72, "1", None), ("1", 74, "1", None)]]}]
    (objs, cuts, tg, st), bars, _cols, _row = head_targets(m2, b2)
    assert bars[0] == ["v1", "p9", "d4", "v2", "p5", "d4", "v1", "p8", "d4", "v2", "p6", "d4", "|"], bars
    assert st["bars_aligned"] == 1, st
    evs = sorted(t["ev"] for o, t in zip(objs, tg) if o["typ"] == H.TYP_HEAD)
    assert evs.count(-1) == 2 and all(t["val"] >= 0 for o, t in zip(objs, tg) if o["typ"] == H.TYP_HEAD)


def test_sequence_trainer_leaves_cv_rows_out():
    import inspect
    from inkmap_omr import reader_finetune as F
    assert 'r.get("cv")' in inspect.getsource(F.real_items)


def node(i, cx, pos):
    return {"i": i, "kind": "head", "cx": float(cx), "cy": 64.0 - 4 * pos, "pos": pos,
            "x0": cx - 5.0, "x1": cx + 5.0, "y0": 60.0 - 4 * pos, "y1": 68.0 - 4 * pos}


def test_graph_matching_of_a_cv_bar():
    toks = ["v1", "p9", "d2", "v2", "p7", "d4", "v2", "p6", "d4", "|"]
    events = T.parse(toks)[3][0]
    cols = [[0, 1], [2]]
    nds = [node(0, 60, 7), node(1, 64, 9), node(2, 120, 6)]
    assign, spur, why = GL.match_bar_cv(events, nds, cols)
    assert why is None and spur == []
    assert {i: (a["ev"], a["col"]) for i, a in assign.items()} == {0: (1, 0), 1: (0, 0), 2: (2, 1)}
    # a head too many, a head on another position: no match
    assert GL.match_bar_cv(events, nds + [node(3, 180, 4)], cols)[2] == "heads"
    assert GL.match_bar_cv(events, [node(0, 60, 7), node(1, 64, 8), node(2, 120, 6)], cols)[2] == "heads"
    assert GL.bar_ok(toks) == "voices_flags" and GL.bar_ok(toks, cv=True) is None


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
