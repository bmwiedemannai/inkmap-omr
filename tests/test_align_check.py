#!/usr/bin/env python3
"""Tests of reader_job --align-check: what the content alignment leaves undecided (align_notes),
the place of a reading's bars along the strip (bar_spans), and the vote on an unplaced word.

Usage: python -I test_align_check.py      (plain asserts, prints "ok"), or pytest
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_job as J  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402
from inkmap_omr.reader_unexplained import BARLINES  # noqa: E402

A = (("0", 69, "4"),)       # a whole note A4
G = (("0", 68, "4"),)       # G sharp (homr's A flat has the same midi number)
B = (("0", 71, "4"),)
C = (("0", 72, "2"), ("2", 74, "2"))
E = (("0", 76, "1"), ("1", 77, "3"))


def test_slide_along_a_row_of_whole_notes():
    """Ricordi m. 1 S 43: the reader reads A A G G, homr G G and two other bars; two differing
    bars cost more than two gaps, so the reader's G bars slide onto homr's first two."""
    reading, template = [A, A, G, G], [G, G, B, C]
    idx = J.align(reading, template)
    assert idx == [2, 3, None, None], idx
    notes = J.align_notes(reading, template, idx)
    assert [f["slid"] for f in notes] == [True, True, False, False], notes


def test_plain_staff_is_decided():
    reading = [A, C, B, E, G]
    idx = J.align(reading, reading)
    assert idx == [0, 1, 2, 3, 4]
    assert not any(v for f in J.align_notes(reading, reading, idx) for v in f.values())
    # one bar the reader reads differently: still one alignment, nothing slid
    other = [A, C, E, E, G]
    idx = J.align(other, reading)
    assert idx == [0, 1, 2, 3, 4]
    assert not any(v for f in J.align_notes(other, reading, idx) for v in f.values())


def test_extra_bar_in_a_row_of_equal_bars_is_ambiguous():
    reading, template = [A, A, A, C], [A, A, C]
    idx = J.align(reading, template)
    notes = J.align_notes(reading, template, idx)
    # which A is the extra one is not known: the A bars are ambiguous (same word either way),
    # the bar after the row is not
    assert [f["amb"] for f in notes] == [True, True, False], notes
    assert [f["ambw"] for f in notes] == [False, False, False], notes
    assert [f["run"] for f in notes] == [True, True, False], notes
    # the reader skips a bar next to a differing one: the alternative gives another word
    reading, template = [A, C], [A, B, C]
    idx = J.align(reading, template)
    assert idx == [0, None, 1]
    assert not any(v for f in J.align_notes(reading, template, idx) for v in f.values())


def test_row_of_equal_bars_next_to_a_dropped_bar():
    """The reader reads X G G G, the reading G G G (its first G wrong, its last bar missing): one
    alignment, no slide by the pattern, but the row may stand one place off."""
    reading, template = [A, G, G, G, C], [G, G, G, C]
    idx = J.align(reading, template)
    assert idx == [1, 2, 3, 4]
    notes = J.align_notes(reading, template, idx)
    assert [f["run"] for f in notes] == [True, True, True, False], notes
    assert not any(f["amb"] or f["slid"] for f in notes), notes
    # a pair that differs between the dropped bar and the row holds nothing; an equal pair does
    reading, template = [A, B, G, G], [E, G, G]
    notes = J.align_notes(reading, template, J.align(reading, template))
    assert [f["run"] for f in notes][1:] == [True, True], notes
    reading, template = [A, C, G, G], [C, G, G]
    notes = J.align_notes(reading, template, J.align(reading, template))
    assert [f["run"] for f in notes] == [False, False, False], notes
    # rows of rests: run, not run_n
    R = ("R",)
    reading, template = [A, R, R], [R, R]
    notes = J.align_notes(reading, template, J.align(reading, template))
    assert [(f["run"], f["run_n"]) for f in notes] == [(True, False)] * 2, notes


def _maps(width, lines):
    m = np.zeros((32, 128, width), np.uint8)
    m[0] = 255
    for x in lines:
        m[0, :, x:x + 2] = 0
        m[BARLINES[0], :, x:x + 2] = 255
    return m


def test_rule():
    f = dict(amb=False, ambw=False, slid=False, run=False, run_n=False)
    for mode in ("on", "narrow"):
        assert not J.unplaced_word(f, None, mode) and not J.unplaced_word(f, "off", mode)
        assert J.unplaced_word(dict(f, slid=True), "ok", mode)
    assert J.unplaced_word(dict(f, run=True, run_n=True), "ok", "on")
    assert not J.unplaced_word(dict(f, run=True), None, "on")            # a row of rests
    assert J.unplaced_word(dict(f, amb=True, ambw=True), None, "on")
    assert J.unplaced_word(dict(f, amb=True, ambw=True), "off", "on")
    assert not J.unplaced_word(dict(f, amb=True, ambw=True), "ok", "on")
    assert not J.unplaced_word(dict(f, amb=True), None, "on")            # the same word either way
    assert not J.unplaced_word(dict(f, amb=True, ambw=True, run=True, run_n=True), None, "narrow")
    assert J.unplaced_word(f, "off", "place") and not J.unplaced_word(f, "ok", "place")
    assert J.unplaced_word(dict(f, amb=True), None, "place")
    assert not J.unplaced_word(dict(f, amb=True), "ok", "place") and not J.unplaced_word(f, None, "place")


def test_bar_spans():
    m = _maps(400, [100, 200, 300])
    # four bars, no final barline; and three bars closed by the last line
    assert J.bar_spans(m, 4) == [(0, 101), (101, 201), (201, 301), (301, 400)]
    assert J.bar_spans(m, 3) == [(0, 101), (101, 201), (201, 301)]
    # another number of barlines than bars: no place
    assert J.bar_spans(m, 6) is None and J.bar_spans(m, 2) is None
    # the graph reader's own segments
    g = [{"x": [10, 99]}, {"x": [103, 199]}]
    assert J.bar_spans(m, 2, g) == [(10, 99), (103, 199)] and J.bar_spans(m, 3, g) is None


def test_unplaced_word_is_open_in_the_vote():
    rule = V.parse_rule("r6c+tie")
    def op(homr, **kw):
        return {"reading": "0:68/4", "conf": 0.95, "open": None, "homr": homr, "ctx": "treble/2",
                "reading_t": "0:68/4", "homr_t": homr, **kw}
    ops = {"homr": {}, "m9": op(True), "v4": op(True), "head": op(True)}
    assert V.decide(rule, ops, {"fill": True, "heads": None, "ledger": None})["accepted"]
    ops = {"homr": {}, "m9": op(False, open="unplaced"), "v4": op(False, open="unplaced"),
           "head": op(False, open="unplaced")}
    d = V.decide(rule, ops, {"fill": True, "heads": None, "ledger": None})
    assert not d["accepted"] and d["status"]["m9"] == "open", d
    # one unplaced reader of three: the two others still carry the bar
    ops = {"homr": {}, "m9": op(False, open="unplaced"), "v4": op(True), "head": op(True),
           "graph": op(True)}
    d = V.decide(rule, ops, {"fill": True, "heads": None, "ledger": None})
    assert d["status"]["m9"] == "open" and d["status"]["v4"] == "agrees", d


def test_the_check_only_withdraws_words():
    """M9's bar does not fill the metre (fill_bad) and is unplaced: without M9 the fill veto would
    be gone and v4 + graph would carry the bar; it stays open with the reason it had."""
    def bar(agrees, **kw):
        return {"agrees": agrees, "reading": "0:68/4", "conf": 0.9, "fill_ok": True, "ctx": "treble/2",
                "reading_t": "0:68/4", "homr_t": agrees, **kw}
    unpl = {"align": {"place": "off", "amb": False, "ambw": False, "slid": True, "run": False,
                      "run_n": False, "unplaced": True,
                      "was": {"agrees": True, "open": None}}, "open": "unplaced"}
    outs = {"m9": {"bars": {"b": bar(False, fill_ok=False, why="unplaced", **unpl)}},
            "v4": {"bars": {"b": bar(True)}}, "graph": {"bars": {"b": bar(True)}}}
    o = V.vote_job(outs, "r6c+tie", ledger={})["bars"]["b"]
    assert not o["agrees"] and o["why"] == "fill_bad" and o["vote"]["status"]["m9"] == "open", o
    # the same with a bar that fills the metre: v4 and the graph reader carry it
    outs["m9"]["bars"]["b"]["fill_ok"] = True
    o = V.vote_job(outs, "r6c+tie", ledger={})["bars"]["b"]
    assert o["agrees"] and o["vote"]["agree"] == ["homr", "v4", "graph"], o
    # all readers unplaced: open
    outs = {"m9": {"bars": {"b": bar(False, why="unplaced", **unpl)}},
            "v4": {"bars": {"b": bar(False, why="unplaced", **unpl)}}}
    o = V.vote_job(outs, "r6c+tie", ledger={})["bars"]["b"]
    assert not o["agrees"] and o["why"].startswith("need_2_of"), o


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("ok")
