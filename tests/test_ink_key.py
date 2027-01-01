"""+keyc, +keyin: a key the witnesses on the line contradict, a signature printed inside the line (work/b9wrong/REPORT.md)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import ink_key as K  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402

SP = 10.0
STAFF = (0, 1000, np.array([0.0, 1000.0]), np.array([100.0, 100.0]), 100.0)


def note(x, step, alter=0, octave=5):
    return {"x": x, "y": 100.0, "step": step, "alter": alter, "octave": octave, "dur": "1"}


def line(key=1):
    return [{"id": f"P1/s1/b{i}", "clef": "G2", "key": key, "notes": n} for i, n in enumerate(
        ([note(200, "F", 1)], [note(440, "F", 1)], [note(600, "C")], [note(800, "B")]), 1)]


def sign(x, kind, step, share=1.0):
    """a sign `step` steps above the middle line"""
    y = -step / 2 - (K.FLAT_UP if kind == "f" else 0)
    return [x, x + 0.9, y - 1.2, y + 1.2, kind, share, 1.0]


BAR = [30.0, 30.3, -2.0, 2.0, "b", 1.0, 2.0]


def test_key_change():
    row = [BAR, sign(31.0, "f", 0)]                                  # one sharp, then one flat behind the barline
    bad = K.check(line(), STAFF, SP, row)
    assert sorted(bad) == ["P1/s1/b2", "P1/s1/b4"] and bad["P1/s1/b2"]["ink"] == -1      # C5 is the same in both keys
    assert K.check(line(-1), STAFF, SP, row) == {}                   # homr has the new key
    assert K.check(line(), STAFF, SP, [BAR, sign(31.0, "s", 4)]) == {}                   # the old signature again


def test_before_a_repeat():
    row = [[34.0, 34.5, -2.0, 2.0, "b", 1.0, 2.0], sign(30.0, "f", 0)]
    assert sorted(K.check(line(), STAFF, SP, row)) == ["P1/s1/b2", "P1/s1/b4"]


def test_touching_signs():
    p = [0.0, 2.1, -3.2, 1.2, "s", 1.0, 3.0]                         # F and C sharp in one component
    assert K.count(p) == 2 and K.key_of([p], "G2", 0) == 2
    assert K.key_of([[0.0, 2.1, -0.2, 4.2, "s", 1.0, 3.0]], "G2", 0) is None


def test_not_a_signature():
    assert K.check(line(), STAFF, SP, [sign(31.0, "f", 0)]) == {}    # no barline before it
    assert K.check(line(), STAFF, SP, [BAR, sign(31.0, "f", 2)]) == {}                   # not where the first flat stands
    assert K.check(line(), STAFF, SP, [BAR, sign(31.0, "f", 0, 0.2)]) == {}              # the detector calls it an accidental
    head = [32.2, 33.4, -0.5, 0.5, "h", 0.0, 1.0]                     # a flat at its note
    assert K.check(line(), STAFF, SP, [BAR, sign(31.0, "f", 0), head]) == {}


def test_key_of():
    assert K.key_of([sign(0, "s", 4), sign(1, "s", 1)], "G2", -1) == 2
    assert K.key_of([sign(0, "f", -2)], "F4", 2) == -1
    assert K.key_of([sign(0, "s", -2)], "C4", 0) == 1 and K.key_of([sign(0, "s", 1)], "C4", 0) is None
    assert K.key_of([sign(0, "n", 4), sign(1, "n", 1)], "G2", 3) == 1                    # naturals take signs away
    assert K.key_of([sign(0, "n", 4)], "G2", 0) is None


def test_vote():
    base = "r6c+tie+fill"
    ops = {r: {"reading": "0:69/2", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
           for r in ("m9", "v4", "head", "graph")}
    ops["homr"] = {}
    kw = {"key": -2, "read": -1, "p": 1.0, "lines": {"m9": -1, "v4": -1}, "state": "doubt", "hit": True}
    ch = {"fill": True, "heads": None, "ledger": False, "keyin": False, "key_wit": kw}
    assert V.decide(V.parse_rule(base), ops, ch)["accepted"]         # off by default
    assert V.decide(V.parse_rule(base + "+keyin"), ops, ch)["reason"] == "keyin:missed"
    assert V.decide(V.parse_rule(base + "+keyin"), ops, dict(ch, keyin=None))["accepted"]
    rule = V.parse_rule(base + "+keyc")
    assert V.decide(rule, ops, ch)["reason"] == "key_against"
    for good in ({"p": 0.8}, {"lines": {"m9": -1, "v4": -2}}, {"lines": {"m9": -1}}, {"hit": False}, {"state": "ok"}, {"read": None}):
        assert V.decide(rule, ops, dict(ch, key_wit=dict(kw, **good)))["accepted"], good
    V.check_data(V.parse_rule(base + "+keyc+keyin"), {"bars": {"b": {}}, "checks_run": ["keyw", "keyin"]})
    for bad in (lambda: V.check_data(rule, {"bars": {"b": {}}, "checks_run": []}), lambda: V.parse_rule("m9+keyin")):
        try:
            bad()
        except ValueError as e:
            assert "+key" in str(e)
        else:
            raise AssertionError("no error")


if __name__ == "__main__":
    for f in (test_key_change, test_before_a_repeat, test_touching_signs, test_not_a_signature, test_key_of, test_vote):
        f()
