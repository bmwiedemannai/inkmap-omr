"""Strand wrongbars2: +breve (the strokes of a breve beside homr's whole note), +fdot (a dot further from the head than
+dots2 looks, in a bar homr reads too short), +vfill (homr's bar against the same bar of the system's other staffs)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import ink_breve as B  # noqa: E402
from inkmap_omr import ink_dots as I  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402

SP = 20


def page(left=(), right=(), half=13, tilt=0.0):
    """a whole note in a staff space at (200, 200), staff lines, upright strokes at the given dx (px) of the given half
    height; the class map has the head as hollow notehead."""
    import cv2
    g = np.full((400, 400), 255, np.uint8)
    for k in range(-2, 3):
        y = 190 + k * SP
        cv2.line(g, (0, int(y - 200 * tilt)), (399, int(y + 200 * tilt)), 0, 2)
    cls = np.zeros(g.shape, np.uint8)
    cv2.ellipse(g, (200, 200), (17, 9), 0, 0, 360, 0, -1)
    cv2.ellipse(g, (200, 200), (8, 6), 0, 0, 360, 255, -1)
    cv2.ellipse(cls, (200, 200), (17, 9), 0, 0, 360, 16, -1)
    for dx in tuple(-d for d in left) + tuple(right):
        cv2.line(g, (200 + dx, 200 - half), (200 + dx, 200 + half), 0, 2)
    return g, cls


def look(g, cls, dur="4", x=203, y=202):
    return B.verdict(B.evidence({"notes": [{"x": x, "y": y, "dur": dur}]}, g, B.head_boxes(cls, SP), SP))


def test_breve_strokes():
    assert look(*page()) is True                                   # a whole note
    assert look(*page((23, 28), (23, 28))) is False                # two strokes on each side
    assert look(*page((23,), (23,))) is False                      # one stroke on each side
    assert look(*page((23, 28), (23, 28), tilt=0.04)) is False     # the staff lines of a photo are not level
    assert look(*page((23,))) is True                              # an accidental's stroke on one side only
    assert look(*page((23,), (23,), half=60)) is True              # two barlines
    assert look(*page((23,), (23,)), dur="6") is False             # a dotted whole note is looked at,
    assert look(*page((23,), (23,)), dur="8") is None              # a breve and a half note are not
    assert look(*page((23,), (23,)), dur="2") is None
    g, cls = page((23,), (23,))
    assert look(g, np.zeros_like(cls)) is None                     # no head in the map: no opinion


def dotted(dx, dy=0.0, d=0, nx=None, bl=(), fh=(), area=0.24):
    return {"x": 10.0, "d": d, "ev": [[dx, dy, area]], "nx": nx, "fh": [list(f) for f in fh], "bl": list(bl)}


def test_far_dots():
    assert I.far_dots([dotted(5.15, -0.04, nx=7.41)]) == [[10.0, 5.15, -0.04, 0.24]]   # Elijah, Novello p. 36
    assert I.far_dots([dotted(3.5)]) == []                         # +dots2's own window
    assert I.far_dots([dotted(5.15, -0.5)]) == [[10.0, 5.15, -0.5, 0.24]]              # a head on a line: half a space up
    assert I.far_dots([dotted(5.15, 0.8)]) == []                   # off the head's row: staccato, repeat sign
    assert I.far_dots([dotted(5.15, bl=(5.0,))]) == []             # behind the barline
    assert I.far_dots([dotted(5.15, nx=5.5)]) == []                # at homr's next note
    assert I.far_dots([dotted(5.15, d=1)]) == []                   # homr has the dot
    assert I.far_dots([dotted(5.15, fh=((4.0, 0.0, 0.5),))]) == [] # behind another symbol's head
    # the chord's other note shows the dot near by
    assert I.far_dots([dotted(5.15), dict(dotted(1.3), x=10.1)]) == []


def test_system_fills():
    from inkmap_omr.reader_job import system_fills

    def bar(i, *durs):
        t, notes = 0, []
        for d in durs:
            notes.append({"onset": str(t), "dur": str(abs(d)), "rest": d < 0, "step": "C", "alter": 0, "octave": 4,
                          "voice": "1", "chord": False, "tie": False})
            t += abs(d)
        return {"id": i, "notes": notes}

    def man(*bars):
        return {"pages": [{"bars": list(bars)}]}
    three = [bar(f"P{k}/s1/b2", 2, 1) for k in (1, 2, 3)]
    f = system_fills(man(*three, bar("P4/s1/b2", 1, -1, 2), bar("P5/s1/b2", 2), bar("P6/s1/b2", -4)))
    assert f["P4/s1/b2"] == "over" and f["P5/s1/b2"] == "under"
    assert f["P6/s1/b2"] is None                                   # a bar of rests only
    assert f["P1/s1/b2"] is None                                   # two others agree, not three
    assert system_fills(man(*three, bar("P4/s1/b3", 4)))["P4/s1/b3"] is None      # another bar of the system
    two = [bar(f"P{k}/s1/b2", 4) for k in (5, 6, 7)]
    assert system_fills(man(*three, *two, bar("P8/s1/b2", 4)))["P8/s1/b2"] is None    # three against three


BASE = "r6c+tie+fill"


def test_vote():
    ops = {"homr": {}}
    for r in ("m9", "v4", "head", "graph"):
        ops[r] = {"reading": "0:69/4", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
    ch = {"fill": True, "heads": None, "ledger": False, "breve": False, "fdot": False, "vfill": "over"}
    assert V.decide(V.parse_rule(BASE), ops, ch)["accepted"]       # off by default
    for flag, why in (("breve", "breve:strokes"), ("fdot", "fdot:missed"), ("vfill", "vfill:over")):
        rule = V.parse_rule(BASE + "+" + flag)
        d = V.decide(rule, ops, ch)
        assert not d["accepted"] and d["reason"] == why and d["conf"] == 0.9
        for good in (True, None):
            assert V.decide(rule, ops, dict(ch, **{flag: "ok" if flag == "vfill" and good else good}))["accepted"]
        # a rule must not be voted on readings made without its check
        try:
            V.check_data(rule, {"bars": {"b": {}}, "checks_run": ["dots2"]})
            raise AssertionError("no error")
        except ValueError as e:
            assert "+" + flag in str(e)
        V.check_data(rule, {"bars": {"b": {}}, "checks_run": [flag]})
        try:
            V.parse_rule("m9+" + flag)
            raise AssertionError("no error")
        except ValueError as e:
            assert "+" + flag in str(e)


def test_lifted_bar():
    """a bar the lifts of openchords (vote_lifts) would accept is refused by the three checks too"""
    bop = {r: {"reading": "0:69/4", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
           for r in ("m9", "v4", "head", "graph")}
    bop["homr"] = {}
    ch = {"fill": False, "sys_fill": "ok", "key_wit": {"state": "ok"}, "breve": False, "fdot": False, "vfill": "under"}
    d = V.decide_bar(V.parse_rule(BASE + "+sysfill"), bop, ch, {})
    assert d["accepted"] and d["lifted"]["by"] == ["sysfill"]
    for flag in ("breve", "fdot", "vfill"):
        d = V.decide_bar(V.parse_rule(BASE + "+sysfill+" + flag), bop, ch, {})
        assert not d["accepted"] and d["reason"] == "fill_bad"       # open as before, with the reason of the plain vote


if __name__ == "__main__":
    test_lifted_bar()
    test_breve_strokes()
    test_far_dots()
    test_system_fills()
    test_vote()
    print("ok")
