"""Strand clefline: +clefin, a clef printed inside a line that homr's bars do not stand in."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import ink_clef as C  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402

SP = 20
ST = (100, 1700, [100, 1700], [200.0, 200.0])
NAMES = "CDEFGAB"


def bar(n, x, clef, stand=None, rest=False):
    """four notes on the middle line and above, pitched in `stand` (default: the bar's clef)"""
    notes = []
    for k in range(4):
        step = C.BOTTOM[stand or clef] + 4 + k
        notes.append({"x": x + 40 * k, "y": 200.0 - k * SP / 2, "step": NAMES[step % 7], "octave": step // 7})
    if rest:
        notes = [{"x": x, "y": 200.0, "rest": True}]
    return {"id": f"P1/s1/b{n}", "clef": clef, "notes": notes}


def sign(px, clef, v=0.9, form=None):
    return [px, clef, v, form or clef[0], "test"]


def run(bars, seen, resume=True):
    bad, events = C.check(bars, ST, SP, [], seen, resume)
    return {k.rsplit("b")[-1]: v["why"] for k, v in bad.items()}, events


def test_check():
    first = sign(130, "F4")
    f = [bar(k, 100 + 300 * k, "F4") for k in range(1, 6)]
    assert run(f, [first]) == ({}, [])
    # the ink changes to C4 before bar 3, homr does not: open from there on
    bad, ev = run(f, [first, sign(960, "C4")])
    assert bad == {"3": "missed", "4": "missed", "5": "missed"} and ev[0]["ink"] == "C4" and ev[0]["homr"] == "F4"
    # back to F4 before bar 5: together again; without resume to the end of the line
    back = [first, sign(960, "C4"), sign(1560, "F4")]
    assert run(f, back)[0] == {"3": "missed", "4": "missed"}
    assert set(run(f, back, False)[0]) == {"3", "4", "5"}
    # homr has the change, in the clef or only in its pitches (the manifest dropped it)
    for g in ([bar(k, 100 + 300 * k, "C4" if k > 2 else "F4") for k in range(1, 6)],
              [bar(k, 100 + 300 * k, "F4", "C4" if k > 2 else "F4") for k in range(1, 6)]):
        assert run(g, [first, sign(960, "C4")])[0] == {}
    # only homr changes
    g = [bar(k, 100 + 300 * k, "G2" if k > 3 else "F4") for k in range(1, 6)]
    assert run(g, [first])[0] == {"4": "only_homr", "5": "only_homr"}
    assert C.check(g, ST, SP, [], [first], True, only=False) == ({}, [])
    # a bar of rests has nothing to get wrong; a weak look does not count
    assert "4" not in run([b if b["id"][-1] != "4" else bar(4, 1300, "F4", rest=True) for b in f], [first, sign(960, "C4")])[0]
    assert run(f, [first, sign(960, "C4", 0.55)])[0] == {}


def test_way_back_inside_a_bar():
    first = sign(130, "F4")
    f = [bar(k, 100 + 300 * k, "F4") for k in range(1, 6)]
    # C4 before bar 3, F4 again between the notes of bar 4: bar 5 stands right
    seen = [first, sign(960, "C4"), sign(1360, "F4")]
    assert run(f, seen)[0] == {"3": "missed", "4": "missed"}
    assert set(run(f, seen, False)[0]) == {"3", "4", "5"}


def test_change_inside_a_bar_homr_has_only_in_the_next():
    first = sign(130, "F4")
    f = [bar(k, 100 + 300 * k, "C4" if k > 2 else "F4") for k in range(1, 6)]
    assert run(f, [first, sign(730, "C4")])[0] == {"2": "missed"}
    f[1]["notes"][1:] = bar(2, 700, "F4", "C4")["notes"][1:]      # its notes already stand in the new clef
    assert run(f, [first, sign(730, "C4")])[0] == {}


def test_octave_clef_is_written_as_it_sounds():
    assert [C.bottom(c) for c in ("G2", "G2-8", "F4+8", "G2-15", "C4", "G1", None, "")] == [30, 23, 25, 16, 22, None, None, None]
    g = [bar(k, 100 + 300 * k, "G2") for k in range(1, 6)]
    for b in g:
        b["clef"] = "G2-8"
        for n in b["notes"]:
            n["octave"] -= 1
    for clef in ("C4", "C3"):
        assert run(g, [sign(130, "G2"), sign(960, clef)])[0] == {"3": "missed", "4": "missed", "5": "missed"}
    assert run(g, [sign(130, "G2")])[0] == {}


def test_not_looked_at_and_big_pages():
    found = [ST]
    gray, cls = np.full((400, 1800), 255, np.uint8), np.zeros((400, 1800), np.uint8)
    bars = [bar(k, 100 + 300 * k, "F4") for k in range(1, 6)]
    assert set(C.page_check(bars, gray, cls, found, SP).values()) == {None}
    bars[0]["clef"] = "G1"
    assert C.page_check(bars, gray, cls, found, SP) == {}
    # a page over remap's limit gives the same strip as the small one
    big = np.full((400, 33000), 255, np.uint8)
    gray[190:210, 900:960] = big[190:210, 900:960] = 0
    assert np.array_equal(C.strip(gray, ST, SP), C.strip(big, ST, SP))


def test_page():
    """a clef cut pasted into an empty staff is found at its place, and page_check opens the bars after it"""
    import cv2
    g = np.full((400, 1800), 255, np.uint8)
    for k in range(-2, 3):
        g[199 + k * SP:201 + k * SP, 100:1700] = 0
    cuts = C.load_cuts()
    for x, clef in ((120, "F4"), (940, "C4")):
        c, y0 = next((q[1], q[2]) for q in cuts if q[0] == clef and " " not in q[3])
        big = cv2.resize(c, None, fx=SP / C.PX, fy=SP / C.PX, interpolation=cv2.INTER_LINEAR)
        top = 200 + int((y0 / C.PX - 6) * SP)
        g[top:top + big.shape[0], x:x + big.shape[1]] = big
    found = [ST]
    seen = [q for q in C.looks(g, ST, SP, cuts) if q[2] >= C.LEAST[q[3]]]
    assert [q[1] for q in seen] == ["F4", "C4"] and abs(seen[1][0] - 965) < 25, seen
    cls = np.zeros(g.shape, np.uint8)
    bars = [bar(k, 100 + 300 * k, "F4") for k in range(1, 6)] + [{"id": "P9/s1/b1", "clef": "G2", "notes": []}]
    r = C.page_check(bars, g, cls, found, SP)
    assert [k for k in sorted(r) if r[k]] == ["P1/s1/b3", "P1/s1/b4", "P1/s1/b5"] and "P9/s1/b1" not in r
    assert C.page_check(bars, g, cls, [], SP) == {}


def test_vote():
    base = "r6c+tie+fill+breve"
    ops = {r: {"reading": "0:69/4", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
           for r in ("m9", "v4", "head", "graph")}
    ops["homr"] = {}
    ch = {"fill": True, "heads": None, "ledger": False, "breve": True, "clefin": False, "clefin_ev": {"why": "missed"}}
    assert V.decide(V.parse_rule(base), ops, ch)["accepted"]       # off by default
    rule = V.parse_rule(base + "+clefin")
    d = V.decide(rule, ops, ch)
    assert not d["accepted"] and d["reason"] == "clefin:missed"
    for good in (True, None):
        assert V.decide(rule, ops, dict(ch, clefin=good))["accepted"]
    V.check_data(rule, {"bars": {"b": {}}, "checks_run": ["breve", "clefin"]})
    for bad in (lambda: V.check_data(rule, {"bars": {"b": {}}, "checks_run": ["breve"]}), lambda: V.parse_rule("m9+clefin")):
        try:
            bad()
        except ValueError as e:
            assert "+clefin" in str(e)
        else:
            raise AssertionError("no error")


if __name__ == "__main__":
    test_check()
    test_way_back_inside_a_bar()
    test_change_inside_a_bar_homr_has_only_in_the_next()
    test_octave_clef_is_written_as_it_sounds()
    test_not_looked_at_and_big_pages()
    test_page()
    test_vote()
    print("ok")
