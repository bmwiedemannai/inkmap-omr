#!/usr/bin/env python3
"""Tests of reader_verified (round 5, 25 Dec 2026): the word parser, the in-bar tie join and the
one-voice test that decide which verified bars become targets, and the read-back check of a label.

Usage: python -I test_reader_verified.py      (plain asserts, prints "ok"; or pytest)
"""
import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_tokens as T  # noqa: E402
from inkmap_omr import reader_verified as V  # noqa: E402


def test_parse_word():
    assert V.parse_word("R") == "R"
    assert V.parse_word(None) is None
    w = V.parse_word("0:72/1 1:74/0.5~ 1.5:74/0.166667 1.66667:76/0.166667")
    assert w == [(F(0), 72, F(1), False), (F(1), 74, F(1, 2), True), (F(3, 2), 74, F(1, 6), False),
                 (F(5, 3), 76, F(1, 6), False)]


def test_joined_and_one_voice():
    ev = V.parse_word("0:60/1.5~ 1.5:60/0.5 2:62/2~")
    j = V.joined(ev)
    assert j == [(F(0), 60, F(2), False), (F(2), 62, F(2), True)]          # the tie out of the bar stays
    assert V.one_voice([x[:3] for x in j])
    chord = V.joined(V.parse_word("0:60/4 0:64/4"))
    assert not V.one_voice([x[:3] for x in chord])
    two = V.joined(V.parse_word("0:72/4 1:60/1"))
    assert not V.one_voice([x[:3] for x in two])
    # a tie to another pitch is not joined
    assert len(V.joined(V.parse_word("0:60/1~ 1:62/1"))) == 2


def test_notes_target():
    assert V.notes_target([], F(4)) == ("R",)
    # the rests between and after the notes are part of the target (the automaton writes no other rest)
    assert V.notes_target([(F(0), 60, F(2)), (F(3), 62, F(1))], F(4)) == \
        ((F(0), 60, F(2)), (F(2), None, F(1)), (F(3), 62, F(1)))
    assert V.notes_target([(F(1), 60, F(1))], F(4)) == ((F(0), None, F(1)), (F(1), 60, F(1)), (F(2), None, F(2)))
    from inkmap_omr import reader_n9
    for ns in ([(F(0), 60, F(2))], [(F(1, 2), 60, F(1, 2)), (F(3), 62, F(1))], []):
        assert V.notes_target(ns, F(4)) == reader_n9.notes_target(ns, F(4))
    assert V.notes_target([(F(0), 60, F(5))], F(4)) is None                 # longer than the bar


def test_read_back_matches_word():
    """A label written with the printed pieces of a tied note reads back as the word's pieces."""
    toks = "clef:treble key:0 p2 d4 . ~ p2 d8 p3 d2 ~ |".split()
    _c, _k, _t, bars = T.parse(toks)
    back, _ = T.to_measures(bars, "treble", 0, F(4), None)
    lab = sorted((F(e[0]), e[1], F(e[2]), bool(e[3])) for e in back[0] if e[1] is not None)
    assert lab == V.parse_word("0:67/1.5~ 1.5:67/0.5 2:69/2~"), lab


def test_label_fill():
    def bar(text):
        return T.parse(("clef:treble key:0 " + text + " |").split())[3][0]
    assert V.label_fill(bar("p2 d2")) == F(2)                                # no closing rest: half a 4/4 bar
    assert V.label_fill(bar("p2 d2 r d2")) == F(4)
    assert V.label_fill(bar("p2 d4 . p3 d8 r d4 r d4")) == F(4)
    assert V.label_fill(bar("p2 d8 t3 p3 d8 t3 p4 d8 t3 r d4 r d2")) == F(4)
    assert V.label_fill(bar("r d1")) is None                                 # a whole-bar rest fills any metre


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
    print("ok")
