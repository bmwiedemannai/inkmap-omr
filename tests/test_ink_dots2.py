"""Round 6: +dots2 = the dot check with wider windows (a far first dot, a far second dot) and the guard
against dots of other symbols (an old-style quarter rest that the detector marks as hollow head + stem + dot)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inkmap_omr import ink_dots as I  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402


def note(d, ev, nx=None, fh=None, x=10.0):
    n = {"x": x, "d": d, "ev": ev, "nx": nx}
    if fh is not None:
        n["fh"] = fh
    return n


def v2(notes):
    return I.verdict(notes, guard=True, **I.KW2)


def test_far_first_dot():
    far = [note(0, [[4.8, 0.4, 0.2]], fh=[])]
    assert I.verdict(far) == (True, [])                    # +dots: beyond its 4.0
    assert v2(far) == (False, ["missed"])
    assert v2([note(0, [[5.8, 0.4, 0.2]], fh=[])]) == (True, [])        # beyond X1_2
    assert v2([note(1, [[4.8, 0.4, 0.2]], fh=[])]) == (True, [])        # homr read the dot
    # the window ends before homr's next note (a staccato dot there is not this note's)
    assert v2([note(0, [[4.8, 0.4, 0.2]], nx=5.0, fh=[])]) == (True, [])


def test_far_second_dot():
    two = [note(1, [[1.2, 0.0, 0.2], [2.82, 0.05, 0.2]], fh=[])]       # 1.62 apart (ver-esc p. 35)
    assert I.verdict(two) == (True, [])                    # +dots: a second dot only within 1.0
    assert v2(two) == (False, ["missed"])
    assert v2([note(2, two[0]["ev"], fh=[])]) == (True, [])
    assert v2([note(1, [[1.2, 0.0, 0.2], [3.4, 0.0, 0.2]], fh=[])]) == (True, [])     # 2.2 apart: not a pair
    assert v2([note(1, [[1.2, 0.0, 0.2], [2.8, 0.6, 0.2]], fh=[])]) == (True, [])     # another height
    # the second dot may lie beyond X1_2, the first not
    assert I.seen_dots([[4.5, 0, 0.2], [6.2, 0, 0.2]], **I.KW2) == 2
    assert I.seen_dots([[5.8, 0, 0.2], [6.6, 0, 0.2]], **I.KW2) == 0


def test_guard():
    ev = [[4.8, 0.3, 0.2]]
    assert v2([note(0, ev, fh=[[4.1, 0.6, 0.5]])]) == (True, [])       # foreign head ink before the dot
    assert v2([note(0, ev, fh=[[5.5, -0.5, 0.5]])]) == (True, [])      # ... or just behind it
    assert v2([note(0, ev, fh=[[4.1, 0.6, 0.15]])]) == (False, ["missed"])   # too small
    assert v2([note(0, ev, fh=[[4.1, 2.5, 0.5]])]) == (False, ["missed"])    # another height
    assert v2([note(0, ev, fh=[[6.2, 0.3, 0.5]])]) == (False, ["missed"])    # further right
    assert I.verdict([note(0, ev, fh=[[4.1, 0.6, 0.5]])], **I.KW2) == (False, ["missed"])   # guard off


def test_evidence():
    sp = 10
    cls = np.zeros((200, 400), np.uint8)
    def blob(x, y, r, c):
        cls[y - r:y + r + 1, x - r:x + r + 1] = c
    blob(100, 100, 5, 2)            # the note's head
    blob(148, 100, 2, I.DOT)        # its dot, 4.8 sp right
    blob(250, 100, 5, 16)           # a hollow "head" where homr has no note ...
    blob(262, 104, 2, I.DOT)        # ... and a "dot" behind it: an old-style quarter rest
    bars = [{"id": "b", "notes": [{"x": 100, "y": 100, "dur": 1}, {"x": 200, "y": 100, "dur": 1},
                                  {"x": 150, "y": 100, "dur": 1, "rest": True}]}]
    dots, heads = I.dot_blobs(cls, sp), I.head_blobs(cls, sp)
    assert len(dots) == 2 and len(heads) == 2
    fh = I.foreign_heads(heads, bars, sp)
    assert [round(h[0]) for h in fh] == [250]
    old = I.evidence(bars[0], dots, sp)
    assert all("fh" not in n for n in old) and I.verdict(old) == (True, [])
    ev = I.evidence(bars[0], dots, sp, wide=I.WIDE2, foreign=fh)
    assert [n["fh"] for n in ev] == [[], [[5.0, 0.0, 1.21]]]
    # first note: the far dot is missed by homr; second note: the dot 6.2 sp right is the rest's
    assert I.verdict(ev[:1], guard=True, **I.KW2) == (False, ["missed"])
    assert I.verdict(ev[1:], guard=True, **I.KW2) == (True, [])
    near = I.evidence({"notes": [{"x": 212, "y": 100, "dur": 1}]}, dots, sp, wide=I.WIDE2,
                      foreign=I.foreign_heads(heads, [{"notes": [{"x": 212, "y": 100, "dur": 1}]}], sp))
    assert I.verdict(near, **I.KW2) == (False, ["missed"])              # in reach without the guard
    assert I.verdict(near, guard=True, **I.KW2) == (True, [])


def test_vote_flag():
    base = "r6c+tie+fill"
    assert V.parse_rule(base + "+dots2").get("dots2") and not V.parse_rule(base).get("dots2")
    try:
        V.parse_rule("m9+dots2")
        raise AssertionError("no error")
    except ValueError as e:
        assert "+dots2" in str(e)
    outs = {"m9": {"bars": {"b": {"dots2_ok": False, "dots2_why": ["missed"]}}}}
    assert V.checks_run(outs["m9"]) >= {"dots2"}
    try:
        V.check_data(V.parse_rule(base + "+dots2"), {"bars": {"b": {}}, "checks_run": ["dots"]})
        raise AssertionError("no error")
    except ValueError as e:
        assert "+dots2" in str(e)
    V.check_data(V.parse_rule(base + "+dots2"), {"bars": {"b": {}}, "checks_run": ["dots2"]})


if __name__ == "__main__":
    test_far_first_dot()
    test_far_second_dot()
    test_guard()
    test_evidence()
    test_vote_flag()
    print("ok")
