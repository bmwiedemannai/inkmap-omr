"""Strand squarebreve: +breve2, a square breve (or a round one whose strokes touch the head) at homr's whole note."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import ink_breve as B  # noqa: E402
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


def look(g, dur="4", ys=(202,)):
    return B.verdict2(B.evidence2({"notes": [{"x": 204, "y": y, "dur": dur} for y in ys]}, g, SP))


def square(cv2, g, y=200, half=18, solid=False):
    for s in (-1, 1):
        cv2.rectangle(g, (180, y + s * 10 - 4), (220, y + s * 10 + 4), 0, -1)
        cv2.line(g, (200 + s * 20, y - half), (200 + s * 20, y + half), 0, 3)
    if solid:
        cv2.rectangle(g, (180, y - 12), (220, y + 12), 0, -1)


def whole(cv2, g, y=200):
    cv2.ellipse(g, (200, y), (18, 10), 0, 0, 360, 0, -1)
    cv2.ellipse(g, (200, y), (7, 7), 0, 0, 360, 255, -1)


def test_breves():
    for y0 in (190, 200):                                          # in a space, on a line
        assert look(page(square, y0)) is False
        assert look(page(lambda c, g: square(c, g, solid=True), y0)) is False       # ink ran together

        def touching(c, g):
            whole(c, g)
            for x in (182, 218):
                c.line(g, (x, 180), (x, 220), 0, 3)
        assert look(page(touching, y0)) is False                   # Ricordi: round, the strokes at the head
    assert look(page(square), dur="6") is False
    assert look(page(square), dur="8") is None and look(page(square), dur="2") is None


def test_no_breve():
    def stems(c, g):
        square(c, g, half=70)

    def rest(c, g):
        c.rectangle(g, (188, 190), (212, 200), 0, -1)

    def beam(c, g):
        c.rectangle(g, (170, 150), (230, 160), 0, -1)
        for x in (170, 230):
            c.line(g, (x, 150), (x, 215), 0, 2)

    def third(c, g):
        whole(c, g, 190)
        whole(c, g, 210)

    def accidental(c, g):
        whole(c, g)
        for x in (160, 168):
            c.line(g, (x, 175), (x, 225), 0, 2)

    def repeat(c, g):
        whole(c, g)
        c.line(g, (240, 150), (240, 230), 0, 3)
        c.rectangle(g, (246, 150), (254, 230), 0, -1)
    for y0 in (190, 200):
        for f in (whole, stems, rest, beam, accidental, repeat, lambda c, g: None):
            assert look(page(f, y0)) is True, (f, y0)
        assert look(page(third, y0), ys=(190, 210)) is True


def test_vote():
    base = "r6c+tie+fill+breve"
    ops = {r: {"reading": "0:69/4", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
           for r in ("m9", "v4", "head", "graph")}
    ops["homr"] = {}
    ch = {"fill": True, "heads": None, "ledger": False, "breve": True, "breve2": False}
    assert V.decide(V.parse_rule(base), ops, ch)["accepted"]       # off by default
    rule = V.parse_rule(base + "+breve2")
    d = V.decide(rule, ops, ch)
    assert not d["accepted"] and d["reason"] == "breve2:body"
    assert V.decide(rule, ops, dict(ch, breve=False))["reason"] == "breve:strokes"
    for good in (True, None):
        assert V.decide(rule, ops, dict(ch, breve2=good))["accepted"]
    bars = {"bars": {"b": {}}}
    V.check_data(rule, dict(bars, checks_run=["breve", "breve2"]))
    for bad in (lambda: V.check_data(rule, dict(bars, checks_run=["breve"])), lambda: V.parse_rule("m9+breve2")):
        try:
            bad()
        except ValueError as e:
            assert "+breve2" in str(e)
        else:
            raise AssertionError("no error")
    # a bar the lifts for chord bars would accept is refused too
    lift = dict(ch, fill=False, sys_fill="ok", key_wit={"state": "ok"})
    assert V.decide_bar(V.parse_rule(base + "+sysfill"), ops, lift, {})["accepted"]
    assert not V.decide_bar(V.parse_rule(base + "+sysfill+breve2"), ops, lift, {})["accepted"]


if __name__ == "__main__":
    test_breves()
    test_no_breve()
    test_vote()
    print("ok")
