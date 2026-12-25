#!/usr/bin/env python3
"""Lines that print no clef (omrpipe carry, the manifest's "start" per bar): the staff's mark, the
bars of a line nothing was carried to stay open, in the single-reader path and in the vote.

Usage: python -I test_carry_start.py      (plain asserts, prints "ok"), or pytest
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_vote as V  # noqa: E402
from inkmap_omr.reader_job import DOUBT_START, NO_START, no_start, staff_start  # noqa: E402

CARRIED = {"state": "carried", "clef": "C4", "key": -2, "conf": 0.99, "systems_back": 2,
           "from": {"page": 1, "image": "page/p1.png", "system": 0, "staff": 3}}
NONE = {"state": "none", "why": "another number of staffs on the way back"}
DOUBT = {"state": "doubt", "why": "a clef inside the line repeats the one in effect", "clef": "F4"}


def test_the_mark_of_a_staff():
    assert staff_start([{"id": "a"}, {"id": "b"}]) is None
    assert staff_start([{"start": CARRIED}, {"id": "rest bar without place"}, {"start": dict(CARRIED)}]) == CARRIED
    assert staff_start([{"start": NONE}]) == NONE
    # bars of two lines on one found staff: nothing is taken as carried
    assert staff_start([{"start": CARRIED}, {"start": NONE}])["state"] == "none"
    # a clef the readers have no name for
    assert staff_start([{"start": dict(CARRIED, clef="C2")}])["state"] == "none"


def test_single_reader_path_leaves_the_bars_open():
    out = {"bars": {"a": {"agrees": True, "start": NONE}, "b": {"agrees": True, "start": CARRIED},
                    "c": {"agrees": True}, "d": {"agrees": False, "why": "fill_bad", "start": NONE}}}
    no_start(out)
    assert out["bars"]["a"] == {"agrees": False, "why": NO_START, "start": NONE}
    assert out["bars"]["b"]["agrees"] and out["bars"]["c"]["agrees"]
    assert out["bars"]["d"]["why"] == "fill_bad"


def bar(agrees, reading, **kw):
    return dict({"agrees": agrees, "reading": reading, "fill_ok": True, "conf": 0.99}, **kw)


def test_the_vote_does_not_accept_a_bar_without_start():
    m9 = {"model": "m/reader.pt", "model_sha256": "0", "bars": {
        "P1/s1/b1": bar(True, "A", start=NONE), "P1/s1/b2": bar(True, "A", start=CARRIED),
        "P1/s1/b3": bar(True, "A")}}
    others = {name: {"model": name, "model_sha256": "0",
                     "bars": {k: bar(True, "A") for k in m9["bars"]}} for name in ("v4", "head", "graph")}
    out = V.vote_job(dict(others, m9=m9), "r6c+tie")
    b1, b2, b3 = (out["bars"][f"P1/s1/b{i}"] for i in (1, 2, 3))
    assert not b1["agrees"] and b1["why"] == NO_START == V.NO_START and b1["vote"]["reason"] == NO_START
    assert b1["readers"]["m9"]["homr"] is True          # the opinions stay
    assert b2["agrees"] and b2["start"] == CARRIED and b3["agrees"] and "start" not in b3
    again = V.rejudge(out, "r6c+tie")
    assert not again["bars"]["P1/s1/b1"]["agrees"] and again["bars"]["P1/s1/b1"]["why"] == NO_START
    assert again["bars"]["P1/s1/b2"]["agrees"]




def test_a_line_whose_clef_is_in_doubt_is_left_open_too():
    assert staff_start([{"start": DOUBT}, {}]) == DOUBT
    out = no_start({"bars": {"a": {"agrees": True, "start": DOUBT}, "b": {"agrees": True}}})
    assert out["bars"]["a"] == {"agrees": False, "why": DOUBT_START, "start": DOUBT} and out["bars"]["b"]["agrees"]
    m9 = {"model": "m/reader.pt", "model_sha256": "0", "bars": {
        "P1/s1/b1": bar(True, "A", start=DOUBT), "P1/s1/b2": bar(True, "A")}}
    others = {name: {"model": name, "model_sha256": "0",
                     "bars": {k: bar(True, "A") for k in m9["bars"]}} for name in ("v4", "head", "graph")}
    out = V.vote_job(dict(others, m9=m9), "r6c+tie")
    b1 = out["bars"]["P1/s1/b1"]
    assert not b1["agrees"] and b1["why"] == DOUBT_START == V.DOUBT_START and b1["start"] == DOUBT
    assert out["bars"]["P1/s1/b2"]["agrees"]
    assert not V.rejudge(out, "r6c+tie")["bars"]["P1/s1/b1"]["agrees"]


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
