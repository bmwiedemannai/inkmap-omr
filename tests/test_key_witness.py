#!/usr/bin/env python3
"""The key evidence of a bar's line (reader_job.layout_keys / key_witness, INKMAP_KEY_RECORD): the key
the reading stands on, the clef/key model's reading on the line start, the same of the brace partner.
Taizé m142: three sharps for four on a curled photo line; the model reads two on the lower staff and
four on the upper one, so the brace itself says the key is not settled.

Usage: python -I test_key_witness.py      (plain asserts, prints "ok"), or pytest
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_vote as V  # noqa: E402
from inkmap_omr.reader_job import key_verdict, key_witness, layout_keys  # noqa: E402


def staff(y, key, read, p, grand):
    lines = [[[100, y + 10 * i], [900, y + 10 * i]] for i in range(5)]
    return {"lines": lines, "space": 10.0, "grand": grand,
            "start": {"clef": "G2", "key": key, "read": {"key": read, "key_p": p}}}


def layout(tmp, systems):
    f = os.path.join(tmp, "p.layout.json")
    json.dump({"systems": [{"staffs": s} for s in systems]}, open(f, "w"))
    return f


def test_brace_and_system():
    with tempfile.TemporaryDirectory() as tmp:
        f = layout(tmp, [[staff(100, 3, 4, 0.66, True), staff(200, 3, 2, 0.88, True)],
                         [staff(400, 4, 4, 0.99, False), staff(500, 4, 4, 0.98, False)]])
        st, why = layout_keys(f)
        assert why is None and [(s["system"], s["staff"]) for s in st] == [(0, 0), (0, 1), (1, 0), (1, 1)]
        low = {"notes": [{"x": 300, "y": 225}, {"x": 340, "y": 215}]}
        assert key_witness(low, st) == {"key": 3, "read": 2, "p": 0.88, "at": [0, 1],
                                        "brace": [[3, 4, 0.66]], "near": [[4, 4, 0.98]], "system": [3]}
        # staves of a score are no brace: the other staff is no witness for the printed signature
        up = {"notes": [{"x": 300, "y": 420}]}
        assert key_witness(up, st) == {"key": 4, "read": 4, "p": 0.99, "at": [1, 0], "brace": [],
                                       "near": [[3, 4, 0.66]], "system": [4]}
        # a system of another size is no neighbour
        g = layout(tmp, [[staff(100, 3, 3, 0.5, False)], [staff(400, 3, 3, 0.99, False), staff(500, 3, 3, 0.99, False)]])
        st2, _why = layout_keys(g)
        assert key_witness({"notes": [{"x": 300, "y": 120}]}, st2)["near"] == []


def test_nothing_to_say():
    with tempfile.TemporaryDirectory() as tmp:
        f = layout(tmp, [[staff(100, 0, 0, 1.0, False)]])
        st, _why = layout_keys(f)
        assert key_witness({"notes": []}, st) is None                       # no placed note
        assert key_witness({"notes": [{"x": 300, "y": 900}]}, st) is None   # no staff near the notes
        assert key_witness({"notes": [{"x": 300, "y": 120}]}, None) is None
        assert layout_keys(os.path.join(tmp, "missing.json")) == (None, "no_layout")
        g = os.path.join(tmp, "q.layout.json")
        json.dump({"systems": [{"staffs": [{"lines": [], "start": None}]}]}, open(g, "w"))
        assert layout_keys(g) == (None, "no_line_starts")


def test_verdict():
    # Taizé m142, lower staff: three sharps stand, the model reads two (0.88), the brace partner four,
    # M one, v4 none: nobody confirms; a D is altered by four sharps and not by three
    kw = {"key": 3, "read": 2, "p": 0.8773, "at": [0, 1], "brace": [[3, 4, 0.6598]], "system": [3]}
    v = key_verdict(kw, {"m9": 1, "v4": 0}, ["A", "D"])
    assert (v["state"], v["confirmed"], v["cand"], v["hit"]) == ("doubt", [], [0, 1, 2, 4], True)
    assert v["lines"] == {"m9": 1, "v4": 0} and v["key"] == 3
    # a bar of that line with notes no candidate key alters differently is not hit
    assert key_verdict(kw, {"m9": 1, "v4": 0}, ["B", "E"])["hit"] is False
    # the model sure of the key: confirmed, whatever the readers read
    ok = key_verdict(dict(kw, read=3, p=0.99), {"m9": 1, "v4": 0}, ["D"])
    assert ok["state"] == "ok" and ok["confirmed"] == ["model"] and "hit" not in ok
    # the model unsure, one reader reads the key itself: confirmed
    assert key_verdict(dict(kw, read=2, p=0.6), {"m9": 3, "v4": 0}, ["D"])["confirmed"] == ["m9"]
    # Peters, horn line in a G major system: homr's key guard set one sharp, the model reads none at
    # 1.0; M reads one sharp by mistake.  One reader against a sure model is no confirmation ...
    horn = {"key": 1, "read": 0, "p": 1.0, "at": [0, 4], "brace": [], "system": [1]}
    h = key_verdict(horn, {"m9": 1, "v4": 0}, ["C", "E", "G"])
    assert (h["state"], h["confirmed"], h["cand"], h["hit"]) == ("doubt", ["m9"], [0], False)
    assert key_verdict(horn, {"m9": 1, "v4": 0}, ["F"])["hit"] is True
    # ... both readers are
    assert key_verdict(horn, {"m9": 1, "v4": 1}, ["F"])["state"] == "ok"
    # the brace partner / the same staff's line next to it stands on the key and the model is sure of
    # it there: confirmed, unless the model reads another key here at p >= 0.9
    part = {"key": -3, "read": -3, "p": 0.55, "brace": [[-3, -3, 0.92]], "near": []}
    assert key_verdict(part, {"m9": 2, "v4": 0}, ["A"])["confirmed"] == ["brace"]
    assert key_verdict(dict(part, brace=[], near=[[-3, -3, 0.95]]), {}, ["A"])["confirmed"] == ["near"]
    assert key_verdict(dict(part, brace=[[-3, -3, 0.7]]), {"m9": 2, "v4": 0}, ["A"])["state"] == "doubt"
    assert key_verdict(dict(part, brace=[[-2, -3, 0.99]]), {"m9": 2, "v4": 0}, ["A"])["state"] == "doubt"
    assert key_verdict(dict(part, read=-1, p=0.97), {"m9": 2, "v4": 0}, ["A"])["state"] == "doubt"
    # no witness at all (no reader answered, the model has no reading): doubt, every bar with a note
    none = key_verdict({"key": 2, "read": None, "p": None, "brace": []}, {}, ["C"])
    assert (none["state"], none["cand"], none["hit"]) == ("doubt", [], True)


def test_vote_flag():
    def op(agrees, conf=0.9):
        return {"reading": "A", "conf": conf, "open": None, "homr": agrees, "fill_ok": True}
    ops = {"homr": {}, "m9": op(True), "v4": op(True), "head": op(True, 0.95), "graph": op(True)}
    ch = {"fill": True, "heads": None, "ledger": False, "homr_fill": "ok"}
    base = "r6c+tie+fill"
    doubt = dict(ch, keyw="doubt", key_wit={"key": 3, "state": "doubt", "cand": [2, 4], "hit": True})
    assert V.decide(V.parse_rule(base), ops, doubt)["accepted"]              # the flag is off by default
    d = V.decide(V.parse_rule(base + "+keyw"), ops, doubt)
    assert not d["accepted"] and d["reason"] == "key_unconfirmed"
    nohit = dict(ch, keyw="doubt", key_wit={"key": 3, "state": "doubt", "cand": [2, 4], "hit": False})
    assert V.decide(V.parse_rule(base + "+keyw"), ops, nohit)["accepted"]
    okw = dict(ch, keyw="ok", key_wit={"key": 3, "state": "ok", "confirmed": ["model"]})
    assert V.decide(V.parse_rule(base + "+keyw"), ops, okw)["accepted"]
    # a bar the check could not look at says so and is not refused
    assert V.decide(V.parse_rule(base + "+keyw"), ops, dict(ch, keyw="not_checked:no_layout"))["accepted"]
    # a check of homr's bar: only for a rule anchored on homr; readings without the check are an error
    try:
        V.parse_rule("m9;2:v4,head,graph+keyw")
        raise AssertionError("no error")
    except ValueError as e:
        assert "anchored on homr" in str(e)
    jb = {"agrees": True, "reading": "A", "reading_t": "A", "conf": 0.9, "fill_ok": True, "homr_t": True}
    outs = {r: {"model": r, "bars": {"b": dict(jb)}} for r in ("m9", "v4", "head", "graph")}
    try:
        V.vote_job(outs, "r6c+keyw", ledger={})
        raise AssertionError("no error")
    except ValueError as e:
        assert "+keyw" in str(e)
    outs["m9"]["bars"]["b"].update(keyw="doubt", key_wit=doubt["key_wit"])
    out = V.vote_job(outs, "r6c+keyw", ledger={})
    assert out["bars"]["b"]["agrees"] is False and out["bars"]["b"]["vote"]["reason"] == "key_unconfirmed"
    assert out["bars"]["b"]["checks"]["keyw"] == "doubt"


if __name__ == "__main__":
    test_brace_and_system()
    test_nothing_to_say()
    test_verdict()
    test_vote_flag()
    print("ok")
