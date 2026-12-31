"""--repair ddot: the hole of a double dot read as one dot is filled, the bar stays open (work/ddot/REPORT-repair.md)."""
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import dot_repair as R  # noqa: E402
from inkmap_omr import reader_vote as V  # noqa: E402

RULE = V.parse_rule("r6c+tie+fill+ddot")
HOLE = "0:67/1 1:67/0.75 1.75:67/0.125"
READ2 = "0:67/1 1:67/0.875 1.875:67/0.125"


def bar(*values, voice="1"):
    return [{"dur": v.rstrip("r"), "voice": voice, **({"rest": True} if v.endswith("r") else {"step": "G", "octave": 4})}
            for v in values]


def job(notes, **readings):
    """the bar between two full ones, and what the vote says of it"""
    man = {"pages": [{"bars": [{"id": "P1/s1/b1", "notes": bar("2")}, {"id": "P1/s1/b2", "notes": notes},
                               {"id": "P1/s1/b3", "notes": bar("2")}]}]}
    ops = {r: {"reading": w, "reading_t": w, "conf": 0.9, "open": None, "homr": w == HOLE, "homr_t": w == HOLE,
               "ctx_confirmed": True} for r, w in readings.items()}
    out = {"agrees": False, "readers": ops, "checks": {"fill": True, "heads": None, "ledger": False, "ddot": False}}
    return R.repairs(man, {"P1/s1/b2": out}, RULE).get("P1/s1/b2")


def test_fill():
    r = R.repaired(bar("3/4", "1/8", "3/4", "1/8"))
    assert [(n["onset"], n["dur"]) for n in r["notes"]] == [("0", "7/8"), ("7/8", "1/8"), ("1", "7/8"), ("15/8", "1/8")]
    assert r["holes"] == [(F(0), F(3, 4)), (F(7, 8), F(3, 4))]
    assert [n["dur"] for n in R.repaired(bar("1r", "3/4r", "1/8"))["notes"]] == ["1", "7/8", "1/8"]
    assert R.repaired(bar("3/4", "1/8", "1/8")) is None                            # no hole
    assert R.repaired(bar("3/4", "1/8") + bar("2", voice="2")) is None             # two voices
    assert R.repaired(bar(*["3/4", "1/8"] * (R.HOLES + 1))) is None                # too many holes


def test_offered():
    r = job(bar("1", "3/4", "1/8"), m9=READ2, v4=HOLE, head=READ2, graph=HOLE)
    assert r["refused"] is None and r["readers"] == {"m9": 1, "v4": 0, "head": 1, "graph": 0} and r["conf"] is not None
    assert R.record(r)["notes"] == [["0", "1"], ["1", "7/8"], ["15/8", "1/8"]]


def test_refused():
    r = job(bar("1", "3/4", "1/8"), m9=HOLE, v4=HOLE, head=HOLE, graph=HOLE)
    assert r["refused"] == "no reader sees two dots" and r["conf"] is None         # a lost rest looks the same
    other = "0:67/1 1:67/0.875 1.875:69/0.125"
    r = job(bar("1", "3/4", "1/8"), m9=other, v4=other, head=other, graph=READ2)
    assert r["refused"] and r["refused"] != "no reader sees two dots" and not r["readers"]
    r = job(bar("3/4", "1/8"), m9=READ2, v4=READ2, head=READ2, graph=READ2)
    assert r["refused"] == "length"


def test_accepted_bar_untouched():
    man = {"pages": [{"bars": [{"id": "P1/s1/b1", "notes": bar("3/4", "1/8")}]}]}
    assert R.repairs(man, {"P1/s1/b1": {"agrees": True, "readers": {}}}, RULE) == {}


if __name__ == "__main__":
    test_fill()
    test_offered()
    test_refused()
    test_accepted_bar_untouched()
