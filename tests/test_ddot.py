"""+ddot: a double dot read as one dot leaves a hole behind the short note (work/ddot/REPORT.md)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import reader_vote as V  # noqa: E402
from inkmap_omr.reader_job import dot_hole, dot_holes  # noqa: E402


def bar(*values, voice="1"):
    """values in a row, "r" behind a rest's"""
    return [{"dur": v.rstrip("r"), "voice": voice, **({"rest": True} if v.endswith("r") else {"step": "G", "octave": 4})}
            for v in values]


def test_hole():
    assert dot_hole(bar("1", "3/4", "1/8")) == ["1", "3/4", "1/8"]            # dotted eighth, 32nd, the bar ends
    assert dot_hole(bar("3/4", "1/8", "3/4", "1/8")) == ["0", "3/4", "1/8"]
    assert dot_hole(bar("3/4", "1/8", "1/2", "1/4r")) == ["0", "3/4", "1/8"]
    assert dot_hole(bar("1r", "3/4r", "1/8", "2")) == ["1", "3/4", "1/8"]     # a double-dotted rest
    assert dot_hole(bar("3/2", "1/4", "1")) == ["0", "3/2", "1/4"]            # dotted quarter, 16th
    for good in (("7/8", "1/8", "1"), ("3/4", "1/8", "1/8"), ("3/4", "1/8", "1/16", "1/16"), ("3/4", "1/8", "1/8r"),
                 ("3/4", "1/4", "1"), ("3", "1/2r"), ("1", "1/6", "1/6", "1/6")):
        assert dot_hole(bar(*good)) is None, good
    assert dot_hole(bar("3/4") + bar("3/4r", "1/8", "1/8", voice="2")) is None
    assert dot_hole(bar("3/4") + [dict(bar("1/8", voice="2")[0], onset="3/4")]) is None    # two voices


def test_bars():
    man = {"pages": [{"bars": [{"id": "a", "notes": bar("3/4", "1/8")}, {"id": "b", "notes": bar("1")},
                               {"id": "c", "notes": bar("4r")}]}]}
    assert dot_holes(man) == {"a": ["0", "3/4", "1/8"], "b": False, "c": None}


def test_vote():
    base = "r6c+tie+fill"
    ops = {r: {"reading": "0:69/2", "conf": 0.9, "open": None, "homr": True, "homr_t": True, "ctx_confirmed": True}
           for r in ("m9", "v4", "head", "graph")}
    ops["homr"] = {}
    ch = {"fill": True, "heads": None, "ledger": False, "ddot": False}
    rule = V.parse_rule(base + "+ddot")
    assert V.decide(V.parse_rule(base), ops, ch)["accepted"]       # off by default
    d = V.decide(rule, ops, ch)
    assert not d["accepted"] and d["reason"] == "ddot:hole"
    for good in (True, None):
        assert V.decide(rule, ops, dict(ch, ddot=good))["accepted"]
    V.check_data(rule, {"bars": {"b": {}}, "checks_run": ["ddot"]})
    for bad in (lambda: V.check_data(rule, {"bars": {"b": {}}, "checks_run": []}), lambda: V.parse_rule("m9+ddot")):
        try:
            bad()
        except ValueError as e:
            assert "+ddot" in str(e)
        else:
            raise AssertionError("no error")


if __name__ == "__main__":
    test_hole()
    test_bars()
    test_vote()
    print("ok")
