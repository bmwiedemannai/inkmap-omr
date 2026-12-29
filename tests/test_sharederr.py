"""Strand sharederr: +hstem (a whole note homr reads as a half note) and +tupl / +halfb (a bar too
long by what triplets take away, or half as long as the system's)."""
import os
import sys
from collections import Counter
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import ink_stem as K  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402

SP = 20


def page(draw, y0=190):
    """staff lines, one at y0, and draw(cv2, image)"""
    import cv2
    g = np.full((400, 400), 255, np.uint8)
    for k in range(-2, 3):
        cv2.line(g, (0, y0 + k * SP), (399, y0 + k * SP), 0, 2)
    draw(cv2, g)
    return g


def head(cv2, g, x=200, y=200):
    cv2.ellipse(g, (x, y), (13, 9), -25, 0, 360, 0, 4)


def look(g, dur="2", x=204, y=202, others=None):
    """the note alone in its bar, two other staffs with twice its length"""
    d = Fraction(dur)
    return K.verdict(K.evidence({"notes": [{"x": x, "y": y, "dur": dur, "onset": "0"}]}, g, SP), d,
                     Counter({2 * d: 2}) if others is None else others)


def test_stem():
    def up(c, g, gap=0, lean=0, n=70):
        head(c, g)
        c.line(g, (211, 198), (211 + lean, 200 - n), 0, 2)
        for y in range(200 - n, 190, 12):
            g[y:y + gap, 205:225] = 255                            # broken

    def down(c, g):
        head(c, g)
        c.line(g, (189, 202), (189, 270), 0, 2)
    for y0 in (190, 200):                                          # in a space, on a line
        assert look(page(head, y0)) is False                       # a whole note
        assert look(page(head, y0), dur="3") is False
        assert look(page(head, y0), dur="4") is None and look(page(head, y0), dur="1") is None
        for f in (up, down, lambda c, g: up(c, g, lean=6), lambda c, g: up(c, g, gap=4)):
            assert look(page(f, y0)) is True
        assert look(page(lambda c, g: None, y0)) is None           # homr's place is off: blank paper
        assert look(page(up, y0), x=300) is None

    def slur(c, g):
        head(c, g)
        c.ellipse(g, (260, 225), (70, 12), 0, 0, 180, 0, 3)
    assert look(page(slur)) is False
    F = Fraction
    assert look(page(head), others=Counter()) is None              # nothing to compare with
    assert look(page(head), others=Counter({F(2): 1, F(3): 2})) is True      # no staff has the length of a whole note
    assert look(page(head), others=Counter({F(2): 3, F(4): 1})) is True      # most others have homr's length
    ev = [["0", "2", 0.1, 0.6], ["0", "2", 0.2, 0.6], ["2", "2", 0.9, 0.6]]  # a chord counts once
    assert K.verdict(ev, F(4), Counter({F(6): 1})) is False and K.verdict(ev, F(4), Counter({F(8): 3})) is True


def bar(i, notes, part="P1"):
    """notes: (onset, duration, step or None for a rest) in quarters"""
    return {"id": f"{part}/s1/b{i}", "notes": [
        {"onset": o, "dur": d, "voice": "1", "rest": s is None, "step": s, "octave": s and 4, "alter": 0, "chord": False}
        for o, d, s in notes]}


def run(values):
    F = Fraction
    out, on = [], F(0)
    for v, s in values:
        out.append((str(on), v, s))
        on += F(v)
    return out


def test_tuplet():
    from inkmap_omr.reader_job import tuplet_over

    def over(values, others=("2 2",) * 4, more=()):
        bars = [bar(1, run(values))]
        for i, o in enumerate(list(others) + list(more)):
            bars.append(bar(1, run([(d, "C") for d in o.split()]), f"P{i + 2}"))
        return tuplet_over({"pages": [{"bars": bars}]})["P1/s1/b1"]
    eighths = [("1/2", "G")] * 12
    assert over(eighths) == ["6", "4"]                             # four triplets without a figure
    assert over([("3/2", "G")] * 4) == ["6", "4"]                  # tremolos written as dotted quarters
    assert over([("3/2", "G"), ("2", "A")], ("1 1 1",) * 3) == ["7/2", "3"]      # the timpani bar
    assert over([("1/2", None)] + eighths[:5] + [("2", "A")]) == ["5", "4"]      # a rest inside the triplet
    assert over(eighths[:8]) is False                              # the system's length
    assert over([("1", "G"), ("1/2", "G"), ("5/2", "A"), ("1", "G")]) is False   # too long, but not by a triplet
    assert over([("2", "G")] + [("1", None)] * 3) is False         # homr's rests are wrong, not its notes
    assert over(eighths, ("2 2",) * 2) is None                     # too few staffs to compare with
    assert over(eighths, more=("3 3",)) == ["6", "4"]
    assert over(eighths, more=("3 3",) * 2) is None                # others have homr's length too
    assert over(eighths, ("7/2",) * 4) is None                     # no metre
    assert over([("4", None)]) is None                             # no notes


def test_half():
    from inkmap_omr.reader_job import half_bars

    def half(values, *others):
        bars = [bar(1, run(values))] + [bar(1, run([(d, "C") for d in o.split()]), f"P{i + 2}") for i, o in enumerate(others)]
        return half_bars({"pages": [{"bars": bars}]})["P1/s1/b1"]
    assert half([("2", "G")], *("4",) * 3) == ["2", "4"]
    assert half([("1/4", "G")] * 8, *("2 2",) * 4, "2") == ["2", "4"]
    assert half([("2", "G")], *("4",) * 4, "2", "2") is None       # not clear
    assert half([("2", "G")], *("4",) * 2) is None                 # too few staffs
    assert half([("4", "G")], *("4",) * 3) is False and half([("3", "G")], *("4",) * 3) is False


def test_vote():
    base = "r6c+tie+fill+breve"
    ops = {r: {"reading": "0:69/2", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
           for r in ("m9", "v4", "head", "graph")}
    ops["homr"] = {}
    ch = {"fill": True, "heads": None, "ledger": False, "breve": None, "hstem": False, "tupl": False, "halfb": False}
    assert V.decide(V.parse_rule(base), ops, ch)["accepted"]       # off by default
    for f, why in (("hstem", "hstem:none"), ("tupl", "tupl:over"), ("halfb", "halfb:half")):
        rule = V.parse_rule(f"{base}+{f}")
        d = V.decide(rule, ops, ch)
        assert not d["accepted"] and d["reason"] == why
        for good in (True, None):
            assert V.decide(rule, ops, dict(ch, **{f: good}))["accepted"]
        bars = {"bars": {"b": {}}}
        V.check_data(rule, dict(bars, checks_run=["breve", f]))
        for bad in (lambda: V.check_data(rule, dict(bars, checks_run=["breve"])), lambda: V.parse_rule("m9+" + f)):
            try:
                bad()
            except ValueError as e:
                assert "+" + f in str(e)
            else:
                raise AssertionError("no error")
        lift = dict(ch, fill=False, sys_fill="ok", key_wit={"state": "ok"})
        assert V.decide_bar(V.parse_rule(base + "+sysfill"), ops, lift, {})["accepted"]
        assert not V.decide_bar(V.parse_rule(f"{base}+sysfill+{f}"), ops, lift, {})["accepted"]


if __name__ == "__main__":
    test_stem()
    test_tuplet()
    test_half()
    test_vote()
    print("ok")
