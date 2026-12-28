#!/usr/bin/env python3
"""Tests of vote_lifts.py and the lifts in reader_vote (+sysfill, +ctie, +gconf, +clefw).
Usage: python -I test_vote_lifts.py   (plain asserts, prints "ok"), or pytest"""
import copy
import os
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import reader_vote as V, vote_lifts as L  # noqa: E402

BASE = "r6c+tie+fill+hrange+lfit"
READERS = ("m9", "v4", "head", "graph")


def op(homr=True, conf=0.9, open_=None, reading="0:60/1", homr_t=True, **kw):
    return {"reading": reading, "reading_t": reading, "homr": homr, "conf": conf, "open": open_, "homr_t": homr_t, **kw}


def ops(**kw):
    return {"homr": {}, **{r: op() for r in READERS}, **kw}


def judge(flags, o, ch=None):
    return V.decide_bar(V.parse_rule(BASE + flags), o, ch or {}, {})


def test_flags():
    r = V.parse_rule(BASE + "+clefw+sysfill")
    assert r["lifts"] == ["sysfill", "clefw"] and "lifts" not in V.parse_rule(BASE)
    try:
        V.parse_rule("m9,v4+sysfill")
    except ValueError:
        pass
    else:
        raise AssertionError("a lift without homr as the anchor")
    top = {"bars": {"P1/s1/b1": {"checks": {}}}, "checks_run": ["hrange", "lfit"]}
    for flag, ok in (("+sysfill", False), ("+ctie", False), ("+clefw", False), ("+gconf", True)):
        try:
            V.check_data(V.parse_rule(BASE + flag), top, stored=True)
        except ValueError:
            assert not ok, flag
        else:
            assert ok, flag


def test_open_conf_is_the_graph_readers():
    src = open(os.path.join(os.path.dirname(V.__file__), "graph_read.py"), encoding="utf-8").read()
    assert f"\nOPEN_CONF = {L.OPEN_CONF}\n" in src


def test_sysfill():
    ok = {"state": "ok"}
    ch = {"fill": False, "sys_fill": "ok", "key_wit": ok}
    assert judge("", ops(), ch)["reason"] == "fill_bad"
    d = judge("+sysfill", ops(), ch)
    assert d["accepted"] and d["lifted"] == {"was": "fill_bad", "by": ["sysfill"]}
    for bad in ({"sys_fill": "mixed"}, {"sys_fill": "alone"}, {"sys_fill": "whole"}, {"key_wit": {"state": "doubt"}},
                {"key_wit": None}):
        assert judge("+sysfill", ops(), {**ch, **bad})["reason"] == "fill_bad", bad
    # an accepted bar is decided as without the flag, and another objection stays
    assert judge("+sysfill", ops(), {"fill": True}) == judge("", ops(), {"fill": True})
    assert judge("+sysfill", ops(), {**ch, "ledger": True})["reason"] == "fill_bad"


def bar(part, n, dur, step="C", rest=False):
    return {"id": f"{part}/s1/b{n}", "notes": [{"rest": rest, "step": step, "octave": 4, "alter": 0, "dur": str(dur),
                                                "onset": "0", "voice": "1"}]}


def homr_bar(notes):
    k = tuple(sorted({(F(n["onset"]), 12 * (n["octave"] + 1) + "C D EF G A B".index(n["step"]), F(n["dur"]))
                      for n in notes if not n["rest"]}))
    return k or ("R",), max(F(n["onset"]) + F(n["dur"]) for n in notes)


def test_system_fills():
    bars = [bar(p, n, 3) for p in ("P1", "P2") for n in range(2, 7)]
    bars += [bar("P1", 1, 1), bar("P2", 1, 1),                      # a pickup in both
             bar("P1", 7, 2), bar("P2", 7, 3),                      # a lost dot in one
             bar("P1", 8, 2), bar("P2", 8, 4, rest=True)]           # the other staff rests: nothing to compare
    man = {"pages": [{"image": "p", "bars": bars}]}
    v = L.system_fills(man, homr_bar)
    assert v["P1/s1/b1"] == v["P2/s1/b1"] == v["P1/s1/b3"] == "ok"
    assert v["P1/s1/b7"] == v["P2/s1/b7"] == "mixed" and v["P1/s1/b8"] == "alone" and "P2/s1/b8" not in v
    # breves read as whole notes in every staff of a 4/2 piece
    breve = {"pages": [{"image": "p", "bars": [bar(p, n, 8 if n < 5 else 4) for p in ("P1", "P2") for n in range(1, 6)]}]}
    assert L.system_fills(breve, homr_bar)["P1/s1/b5"] == "whole"
    # a bar of the same number on another page is not of the system
    two = {"pages": [{"image": "p", "bars": [bar("P1", 1, 1)]}, {"image": "q", "bars": [bar("P2", 1, 1)]}]}
    assert L.system_fills(two, homr_bar)["P1/s1/b1"] == "alone"


def test_chord_ties():
    # the tie of the upper note goes on inside the bar; the reader's chord token ties both
    homr = [(F(0), 60, F(3, 2), False), (F(0), 63, F(3, 2), True), (F(3, 2), 63, F(1, 2), False)]
    assert L.ties_equal(homr, "0:60/1.5~ 0:63/1.5~ 1.5:63/0.5", None, F(2))
    assert not L.ties_equal(homr, "0:60/1.5 0:63/1.5 1.5:63/0.5", None, F(2))      # a tie missed stays one
    # over the barline: homr's next bar decides, and an unknown one leaves the objection
    homr, word = [(F(0), 57, F(2), False), (F(0), 67, F(2), True)], "0:57/2~ 0:67/2~"
    assert L.ties_equal(homr, word, frozenset({67, 55}), F(2))
    assert not L.ties_equal(homr, word, frozenset({67, 57}), F(2))
    assert not L.ties_equal(homr, word, None, F(2))
    assert not L.ties_equal(homr, word, frozenset(), F(2))                         # nothing goes on: no opinion
    # single notes as before; two voices in unison are one note
    assert not L.ties_equal([(F(0), 60, F(2), False)], "0:60/2~", frozenset({62}), F(2))
    assert L.ties_equal([(F(0), 55, F(2), True), (F(0), 55, F(2), False)], "0:55/2~", frozenset({55}), F(2))
    bad = {r: op(homr_t=False, homr_tc=True) for r in ("head", "graph")}
    assert judge("", ops(**bad))["reason"].startswith("tie:")
    assert judge("+ctie", ops(**bad))["lifted"]["by"] == ["ctie"]


def test_gconf():
    chord = "0:60/1 0:64/1 1:60/1 1:64/1"
    g = lambda **kw: op(**{"open_": "low_conf", "conf": 0.3, "reading": chord, **kw})  # noqa: E731
    few = {"v4": op(False), "head": op(False)}
    assert judge("", ops(graph=g(), **few))["reason"].startswith("need_2_of")
    assert judge("+gconf", ops(graph=g(), **few))["lifted"]["by"] == ["gconf"]
    for no in (g(conf=0.2), g(reading="0:60/1 1:62/1", conf=0.4), g(open_="fill"), g(align={"unplaced": True}), g(homr=False)):
        assert not judge("+gconf", ops(graph=no, **few))["accepted"]


def clef_ops(conf=0.9, **alt):
    own = dict(ctx="bass/0", ctx_line="bass/0", ctx_src="own")
    new = dict(op(conf=conf), ctx="treble/0", ctx_src="homr", **alt)
    o = {r: dict(op(False, conf=conf), **own, clefw=dict(new, ctx_line="bass/0")) for r in ("m9", "head", "v4")}
    o["graph"] = dict(op(False, open_="fill"), ctx="treble/0", ctx_line="treble/0", ctx_src="own",
                      clefw=dict(new, open="fill", ctx_line="treble/0"))
    return {"homr": {}, **o}


def test_clefw():
    wit = {"clef_wit": {"state": "ok"}}
    o = clef_ops()
    assert judge("", o, wit)["reason"].startswith("need_2_of")
    before = copy.deepcopy(o)
    d = judge("+clefw", o, wit)
    assert d["accepted"] and d["lifted"]["by"] == ["clefw"] and o == before
    for st in ("no_model", "no_reader", "not_checked"):
        assert not judge("+clefw", o, {"clef_wit": {"state": st}})["accepted"]
    assert not judge("+clefw", clef_ops(conf=0.05), wit)["accepted"]
    # M9's own fill check of the reading that counts
    assert judge("+clefw", clef_ops(fill_ok=False), wit)["accepted"] is False


def test_clef_verdict():
    st = {"state": "printed", "read": "treble", "p": 0.95}
    v = lambda start, lines, homr="treble": L.clef_verdict(homr, start, lines)["state"]  # noqa: E731
    assert v(st, {"m9": "bass", "v4": "treble_8", "graph": None}) == "ok"
    assert v(st, {"m9": "bass", "v4": "bass", "graph": None}) == "no_reader"
    assert v(dict(st, p=0.8), {"v4": "treble"}) == v(dict(st, read="alto"), {"v4": "treble"}) == "no_model"
    assert v(dict(st, against_second=True), {"v4": "treble"}) == "no_model"
    assert v(dict(st, state="unsure"), {"v4": "treble"}) == v(None, {"v4": "treble"}) == "not_checked"


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")
