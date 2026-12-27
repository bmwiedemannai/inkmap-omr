#!/usr/bin/env python3
"""Tests of reader_vote.py: rule parsing, the per-bar decision, r0 = the production path
(reader_confirm + ledger + head checks), rejudge, determinism.

Usage: python -I test_vote.py      (plain asserts, prints "ok"), or pytest
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_vote as V  # noqa: E402
from inkmap_omr.reader_confirm import confirm  # noqa: E402


def test_parse_presets_and_specs():
    r = V.parse_rule("r0")
    assert r["all"] == [("homr", None), ("m9", None)] and r["k"] == 1 and r["any"] == [("v4", None)]
    r = V.parse_rule("homr,m9;1:head@0.85,graph@0.9")
    assert r["any"] == [("head", 0.85), ("graph", 0.9)] and r["name"] == r["spec"]
    for bad in ("x9", "m9;3:v4,head", "m9,m9", ";1:v4"):
        try:
            V.parse_rule(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    for name in V.PRESETS:
        V.parse_rule(name)


def op(reading, homr=None, conf=0.99, open_=None):
    return {"reading": reading, "homr": homr, "conf": conf, "open": open_}


def test_decide_homr_rules():
    ops = {"homr": {}, "m9": op("A", True), "v4": op("B", False), "head": op("A", True, 0.95),
           "graph": op("A", True, 0.5)}
    d = V.decide(V.parse_rule("r0"), ops)
    assert not d["accepted"] and d["reason"] == "need_1_of:v4_differs"
    assert d["agree"] == ["homr", "m9", "head", "graph"]
    d = V.decide(V.parse_rule("r1"), ops)
    assert d["accepted"] and d["reason"] == "accepted" and d["conf"] == 0.95
    d = V.decide(V.parse_rule("homr,m9;1:head@0.96,graph@0.9"), ops)
    assert not d["accepted"] and d["status"]["head"] == "low_conf" and d["status"]["graph"] == "low_conf"
    # M9 differs from homr: open whatever the others say
    ops["m9"] = op("C", False)
    d = V.decide(V.parse_rule("r1"), ops)
    assert not d["accepted"] and d["reason"] == "m9_differs" and d["agree"] == ["homr", "head", "graph"]
    # an open head bar does not agree
    ops = {"homr": {}, "m9": op("A", True), "head": op("A", True, 0.0, "fill")}
    d = V.decide(V.parse_rule("r2"), ops)
    assert not d["accepted"] and d["reason"] == "head_open"


def test_decide_no_homr_rules():
    ops = {"m9": op("A"), "v4": op(None), "head": op("A", conf=0.97), "graph": op("A", conf=0.4)}
    d = V.decide(V.parse_rule("r4"), ops)
    assert d["accepted"] and d["agree"] == ["m9", "head", "graph"]
    assert d["conf"] == 0.4                     # the second agreeing reader is the weak link
    d = V.decide(V.parse_rule("m9;2:v4,head,graph@0.5"), ops)
    assert not d["accepted"] and d["reason"].startswith("need_2_of:v4_missing,head_agrees,graph_low_conf")
    # homr named on a set without homr: missing
    d = V.decide(V.parse_rule("r0"), ops)
    assert not d["accepted"] and d["reason"] == "homr_missing"
    # readers without a confidence (markeval staves) pass a threshold
    ops = {"m9": op("A", conf=None), "v4": op("A", conf=None)}
    d = V.decide(V.parse_rule("m9,v4@0.9"), ops)
    assert d["accepted"] and d["conf"] is None


def test_ctx_head_needs_an_independent_clef():
    def o(reading, homr, ctx):
        return dict(op(reading, homr), ctx=ctx)
    # homr, M9 and the head reader share a clef error; the graph reader reads another clef
    ops = {"homr": {}, "m9": o("A", True, "alto/2"), "head": o("A", True, "alto/2"),
           "v4": o("R", False, "treble/2"), "graph": o("B", False, "treble/2")}
    assert V.decide(V.parse_rule("r2"), ops)["accepted"]
    d = V.decide(V.parse_rule("r2c"), ops)
    assert not d["accepted"] and d["reason"] == "head_ctx_unconfirmed"
    ops["graph"]["ctx"] = "alto/2"              # an independent reader read the same clef
    assert V.decide(V.parse_rule("r2c"), ops)["accepted"]
    # reader_job --checked-clef: every reader stands on homr's clef, so the ctx used is the same
    # everywhere; what counts is the clef an independent reader read ITSELF on the line.
    # homr alto, M9 reads alto itself, v4 and graph read bass there: the head reader's
    # agreement on M9's clef has no independent witness
    def c(reading, homr, line, own=None):
        return dict(op(reading, homr), ctx="alto/2", ctx_src="homr", ctx_own=own or line, ctx_line=line)
    ops = {"homr": {}, "m9": c("A", True, "alto/2"), "head": c("A", True, "alto/2"),
           "v4": c("X", False, "bass/2"), "graph": c("Y", False, "bass/2")}
    d = V.decide(V.parse_rule("r6c"), ops)
    assert not d["accepted"] and d["status"]["head"] == "ctx_unconfirmed"
    ops["v4"] = c("X", False, "alto/2")           # v4 reads the alto clef on the line itself
    assert V.decide(V.parse_rule("r6c"), ops)["status"]["head"] == "agrees"
    ops["v4"] = c("X", False, None, own="alto/2")  # it read no clef on the line: no witness,
    assert V.decide(V.parse_rule("r6c"), ops)["status"]["head"] == "ctx_unconfirmed"   # whatever the part says
    ops["v4"] = dict(op("X", False), ctx="alto/2", ctx_src="homr", ctx_own="bass/2")   # an output without ctx_line
    assert V.decide(V.parse_rule("r6c"), ops)["status"]["head"] == "ctx_unconfirmed"
    # a line that is not read on homr's clef (a marked line, no line starts, unconfirmed): the
    # readers stand on their own clefs and the ctx they used counts, as without the option
    ops["m9"] = dict(op("A", True), ctx="alto/2", ctx_src="own", ctx_own="alto/2", ctx_line=None)
    ops["v4"] = dict(op("X", False), ctx="alto/2", ctx_src="own", ctx_own="alto/2", ctx_line=None)
    assert V.decide(V.parse_rule("r6c"), ops)["status"]["head"] == "agrees"
    # no ctx anywhere (labelled staves): no constraint
    ops = {"m9": op("A"), "head": op("A")}
    assert V.decide(V.parse_rule("m9,head+ctx"), ops)["accepted"]
    assert V.parse_rule("r1c")["ctx"] and not V.parse_rule("r1")["ctx"]


def test_tie_flags_parse():
    r = V.parse_rule("r1c+tie")
    assert r["ctx"] and r["tie"] == "tie" and r["spec"] == "homr,m9;1:v4,head,graph+ctx+tie"
    assert V.parse_rule("r6c+tieall")["tie"] == "tieall" and V.parse_rule("r0")["tie"] is None
    assert V.parse_rule("r6c+tiem")["tie"] == "tiem"
    for bad in ("r0+tie+tie1", "r0+tie+tiem", "r0+ties", "m9,v4+foo"):
        try:
            V.parse_rule(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def top(reading, homr, homr_t, conf=0.99, open_=None):
    return dict(op(reading, homr, conf, open_), homr_t=homr_t)


def test_tie_veto():
    # homr, M9 and v4 agree on the notes; the head reader has the notes but another tie
    ops = {"homr": {}, "m9": top("A", True, False), "v4": top("A", True, True),
           "head": top("A", True, False), "graph": top("B", False, None)}
    assert V.decide(V.parse_rule("r0"), ops)["accepted"]
    d = V.decide(V.parse_rule("r0+tie"), ops)
    assert not d["accepted"] and d["reason"] == "tie:head"
    # M9's ties are no opinion under +tie, they count under +tieall
    ops["head"] = top("A", True, True)
    assert V.decide(V.parse_rule("r0+tie"), ops)["accepted"]
    assert V.decide(V.parse_rule("r0+tieall"), ops)["reason"] == "tie:m9"
    # +tiem: the M reader's ties count, v4's do not
    assert V.decide(V.parse_rule("r0+tiem"), ops)["reason"] == "tie:m9"
    ops["m9"] = top("A", True, True)
    ops["v4"] = top("A", True, False)
    assert V.decide(V.parse_rule("r0+tiem"), ops)["accepted"]
    assert V.decide(V.parse_rule("r0+tieall"), ops)["reason"] == "tie:v4"
    ops["m9"], ops["v4"] = top("A", True, False), top("A", True, True)
    # an open head bar, or no tie-aware comparison, is no opinion; +tie1 then has no confirmer
    ops["head"] = top("A", True, False, 0.0, "fill")
    assert V.decide(V.parse_rule("r0+tie"), ops)["accepted"]
    assert V.decide(V.parse_rule("r0+tie1"), ops)["reason"] == "tie_unconfirmed"
    ops["graph"] = top("A", True, True)
    assert V.decide(V.parse_rule("r0+tie1"), ops)["accepted"]
    # no homr in the rule: no tie check
    assert V.decide(V.parse_rule("r0n+tie"), {"m9": top("A", None, False), "v4": top("A", None, None),
                                               "head": top("A", None, False)})["accepted"]


def test_tie_keys_of_reader_job():
    from fractions import Fraction as F
    from inkmap_omr import reader_tokens as T
    from inkmap_omr.reader_job import homr_bar_ties, reader_keys_ties, text_ties, homr_bar, \
        reader_keys
    # homr: a half tied to the next bar, a chord note sharing the onset
    notes = [{"dur": "1", "step": "C", "octave": 4, "tie": False},
             {"dur": "1", "step": "E", "octave": 4, "chord": True},
             {"dur": "2", "step": "G", "octave": 4, "tie": True}]
    hk = homr_bar_ties(notes)
    assert hk == ((F(0), 60, F(1), False), (F(0), 64, F(1), False), (F(1), 67, F(2), True))
    assert tuple(x[:3] for x in hk) == homr_bar(notes)[0]
    assert text_ties(hk) == "0:60/1 0:64/1 1:67/2~"
    # the reader: "~" on a bar's last note is its tie into the next bar
    toks = ["<bos>", "clef:treble", "key:0", "p-2", "d4", "p2", "d2", "~", "|", "p2", "d2", "|", "<eos>"]
    _c, _k, _t, bars = T.parse(toks)
    mm, _tied = T.to_voices([b for b in bars if b], "treble", 0)
    k0, k1 = reader_keys_ties(mm[0]), reader_keys_ties(mm[1])
    assert [x[3] for x in k0] == [False, True] and [x[3] for x in k1] == [False]
    assert tuple(x[:3] for x in k0) == reader_keys(mm[0])


def test_rejudge_keeps_tie_opinions():
    m9, v4, ledger = cases()
    head = job({k: dict(bar(b["agrees"], b["reading"], conf=0.95), homr_t=b["agrees"] and
                        k.endswith(("0", "2", "4")), reading_t=b["reading"])
                for k, b in m9["bars"].items()}, "t2f0s0/model.pt")
    outs = {"m9": m9, "v4": v4, "head": head}
    for rule in ("r0+tie", "r6c+tie1", "r1+tieall"):
        direct = V.vote_job(outs, rule, ledger=ledger)
        again = V.rejudge(V.vote_job(outs, "r0", ledger=ledger), rule)
        assert json.dumps(direct, sort_keys=True) == json.dumps(again, sort_keys=True), rule
    n0 = sum(b["agrees"] for b in V.vote_job(outs, "r0", ledger=ledger)["bars"].values())
    nt = sum(b["agrees"] for b in V.vote_job(outs, "r0+tie", ledger=ledger)["bars"].values())
    assert nt < n0


def fop(reading, homr, fill_ok, conf=0.99, open_=None):
    return dict(op(reading, homr, conf, open_), fill_ok=fill_ok)


def test_fill_rule_refuses_a_short_homr_bar_a_differing_reader_fills():
    """+fill (round 5): homr lost an augmentation dot, v4 / head / graph share it, the M reader
    reads the dot: without the flag the bar is accepted (M9's fill veto looks at M9's bar only
    where M9 agrees), with it the bar is open and says why."""
    ops = {"homr": {}, "m9": fop("B", False, True), "v4": fop("A", True, False),
           "head": fop("A", True, None, 0.95), "graph": fop("A", True, None, 0.9)}
    short = {"fill": True, "heads": None, "ledger": False, "homr_fill": "under"}
    assert V.decide(V.parse_rule("r6c"), ops, short)["accepted"]
    d = V.decide(V.parse_rule("r6c+fill"), ops, short)
    assert not d["accepted"] and d["reason"] == "homr_fill:m9" and d["conf"] is not None
    # both sequence readers differ and fill: both are named, in reader order
    ops2 = dict(ops, v4=fop("B", False, True))
    assert V.decide(V.parse_rule("r6c+fill"), ops2, short)["reason"] == "homr_fill:m9,v4"
    # a pickup bar: the differing reader's bar is short too -> no veto
    assert V.decide(V.parse_rule("r6c+fill"), dict(ops, m9=fop("B", False, False)), short)["accepted"]
    # homr's bar has the usual length, is longer, or has no verdict -> no veto
    for hf in ("ok", "over", None):
        assert V.decide(V.parse_rule("r6c+fill"), ops, dict(short, homr_fill=hf))["accepted"], hf
    # a differing reader that is open, or has no fill verdict, is no opinion
    assert V.decide(V.parse_rule("r6c+fill"), dict(ops, m9=fop("B", False, True, open_="unplaced")),
                    short)["accepted"]
    assert V.decide(V.parse_rule("r6c+fill"), dict(ops, m9=op("B", False)), short)["accepted"]
    # the head and graph readers' fill is not asked (FILL_READERS)
    ops3 = {"homr": {}, "m9": fop("A", True, True), "v4": fop("A", True, True),
            "head": fop("B", False, True), "graph": fop("B", False, True)}
    assert V.decide(V.parse_rule("r6c+fill"), ops3, short)["accepted"]
    # a bar that is not accepted keeps its own reason
    ops4 = {"homr": {}, "m9": fop("B", False, True), "v4": fop("B", False, True),
            "head": fop("A", True, None), "graph": fop("C", False, None)}
    assert V.decide(V.parse_rule("r6c+fill"), ops4, short)["reason"].startswith("need_2_of:")


def test_fillc_is_the_fill_veto_for_v4():
    ops = {"homr": {}, "m9": fop("B", False, True), "v4": fop("A", True, False),
           "head": fop("A", True, None, 0.95), "graph": fop("A", True, None, 0.9)}
    ch = {"fill": True, "heads": None, "ledger": False}
    assert V.decide(V.parse_rule("r6c"), ops, ch)["accepted"]
    d = V.decide(V.parse_rule("r6c+fillc"), ops, ch)
    assert not d["accepted"] and d["reason"] == "fill_bad:v4"
    assert V.decide(V.parse_rule("r6c+fillc"), dict(ops, v4=fop("A", True, True)), ch)["accepted"]
    # v4 differs: its bar is not the accepted one, no veto from it
    ops2 = dict(ops, v4=fop("B", False, False))
    assert V.decide(V.parse_rule("r6c+fillc"), ops2, ch)["accepted"]
    # M9's own veto keeps its name and its place in the order
    ops3 = dict(ops, m9=fop("A", True, False))
    assert V.decide(V.parse_rule("r6c+fillc"), ops3, dict(ch, fill=False))["reason"] == "fill_bad"


def test_fill_flags_parse_and_leave_other_rules_alone():
    r = V.parse_rule("r6c+tie+fill")
    assert r["fill"] and not r["fillc"] and r["spec"] == "homr;2:m9,v4,head,graph+ctx+fill+tie"
    assert V.parse_rule("r6c+tie+fill+fillc")["fillc"] and not V.parse_rule("r6c+tie")["fill"]
    assert V.homr_fill(3, 4) == "under" and V.homr_fill(4, 4) == "ok" and V.homr_fill(5, 4) == "over"
    assert V.homr_fill(None, 4) is None and V.homr_fill(3, None) is None and V.homr_fill(0, 4) is None
    # a job vote: the opinions and checks carry the fill fields only under the flags
    def out(agrees, fill_ok, **kw):
        return {"model": "x", "bars": {"P1/s1/b1": dict({"agrees": agrees, "reading": "A" if agrees else "B",
                                                        "conf": 0.9, "fill_ok": fill_ok}, **kw)}}
    outs = {"m9": out(False, True, homr_fill="under"), "v4": out(True, False), "head": out(True, True),
            "graph": out(True, True)}
    plain = V.vote_job(outs, "homr;2:m9,v4,head,graph", ledger={})
    b = plain["bars"]["P1/s1/b1"]
    assert b["agrees"] and "fill_ok" not in b["readers"]["m9"] and "homr_fill" not in b["checks"]
    f = V.vote_job(outs, "homr;2:m9,v4,head,graph+fill", ledger={})["bars"]["P1/s1/b1"]
    assert not f["agrees"] and f["why"] == "homr_fill:m9" and f["vote"]["reason"] == "homr_fill:m9"
    assert f["readers"]["m9"]["fill_ok"] is True and f["checks"]["homr_fill"] == "under"
    # rejudge of an output made without the flag: no fill opinions stored, no veto (and no crash)
    assert V.rejudge(plain, "homr;2:m9,v4,head,graph+fill+fillc")["bars"]["P1/s1/b1"]["agrees"]
    # rejudge of the flagged output under the plain rule accepts again; deterministic
    full = V.vote_job(outs, "homr;2:m9,v4,head,graph+fill", ledger={})
    assert V.rejudge(full, "homr;2:m9,v4,head,graph")["bars"]["P1/s1/b1"]["agrees"]
    assert json.dumps(V.rejudge(full, "homr;2:m9,v4,head,graph+fill"), sort_keys=True) == \
        json.dumps(V.rejudge(full, "homr;2:m9,v4,head,graph+fill"), sort_keys=True)


def test_tie_objection_of_one_reader_overruled():
    """+tieg / +tie2 (strand vetoes): a lone tie objection against the other tie reader and M9."""
    def op(homr_t, homr=True, **kw):
        return dict({"reading": "A", "conf": 0.9, "open": None, "homr": homr, "homr_t": homr_t}, **kw)
    base = "homr;2:m9,v4,head,graph+ctx+tie"
    # graph alone objects, head and M9 have homr's notes and ties
    ops = {"homr": {}, "m9": op(True), "v4": op(False), "head": op(True), "graph": op(False)}
    assert V.decide(V.parse_rule(base), ops)["reason"] == "tie:graph"
    for flag in ("+tieg", "+tie2"):
        d = V.decide(V.parse_rule(base + flag), ops)
        assert d["accepted"] and d["overruled"] == "tie:graph"
    # head alone objects: only +tie2 overrules
    ops = {"homr": {}, "m9": op(True), "v4": op(True), "head": op(False), "graph": op(True)}
    assert V.decide(V.parse_rule(base + "+tieg"), ops)["reason"] == "tie:head"
    d = V.decide(V.parse_rule(base + "+tie2"), ops)
    assert d["accepted"] and d["overruled"] == "tie:head"
    # the objection stands: both object; M9 has other ties; the other tie reader is open, has
    # other notes or no tie-aware comparison; no M9 bar
    for ops in (
            {"homr": {}, "m9": op(True), "v4": op(True), "head": op(False), "graph": op(False)},
            {"homr": {}, "m9": op(False), "v4": op(True), "head": op(True), "graph": op(False)},
            {"homr": {}, "m9": op(True), "v4": op(True), "head": op(False), "graph": op(True, open="x")},
            {"homr": {}, "m9": op(True), "v4": op(True), "head": op(False), "graph": op(True, homr=False)},
            {"homr": {}, "m9": op(True), "v4": op(True), "head": op(False), "graph": op(None)},
            {"homr": {}, "v4": op(True), "head": op(True), "graph": op(False)}):
        for flag in ("+tieg", "+tie2"):
            d = V.decide(V.parse_rule(base + flag), ops)
            assert not d["accepted"] and "overruled" not in d, (flag, ops, d)
    # a witness counts as the rule counts a reader: below the rule's threshold (+cmin, @) or
    # with a clef no independent reader read (+ctx) it does not overrule
    ops = {"homr": {}, "m9": op(True, conf=0.03), "v4": op(True), "head": op(True, conf=0.04),
           "graph": op(False)}
    assert V.decide(V.parse_rule(base + "+tieg"), ops)["overruled"] == "tie:graph"
    d = V.decide(V.parse_rule(base + "+tieg+cmin"), ops)
    assert not d["accepted"] and "overruled" not in d
    ops["m9"]["conf"] = 0.9                       # M9 counts again, the head reader still does not
    assert "overruled" not in V.decide(V.parse_rule(base + "+tieg+cmin"), ops)
    ops["head"]["conf"] = 0.9
    assert V.decide(V.parse_rule(base + "+tieg+cmin"), ops)["overruled"] == "tie:graph"
    thr = "homr;2:m9@0.95,v4,head,graph+ctx+tie+tieg"
    assert "overruled" not in V.decide(V.parse_rule(thr), ops)
    for r in ops:
        if r != "homr":
            ops[r]["ctx"] = "alto/0" if r in ("m9", "head") else "bass/0"
    d = V.decide(V.parse_rule(base + "+tieg"), ops)       # head_ctx_unconfirmed: no witness
    assert d["status"]["head"] == "ctx_unconfirmed" and "overruled" not in d
    # the flags need +tie and exclude each other; without them nothing changes
    for bad in ("homr;2:m9,v4,head,graph+tieg", base + "+tieg+tie2"):
        try:
            V.parse_rule(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    ops = {"homr": {}, "m9": op(True), "v4": op(True), "head": op(True), "graph": op(True)}
    assert V.decide(V.parse_rule(base + "+tie2"), ops) == V.decide(V.parse_rule(base), ops)
    # the vote output names the overruled objection, rejudge keeps it
    def jb(homr_t):
        return {"agrees": True, "reading": "A", "reading_t": "A", "conf": 0.9, "fill_ok": True,
                "homr_t": homr_t}
    outs = {r: {"model": r, "bars": {"b": jb(r != "graph")}} for r in ("m9", "v4", "head", "graph")}
    # M9 is a witness of homr's ties only as a model trained with the ties over barlines
    raises(lambda: V.vote_job(outs, base + "+tieg", ledger={}), "TIE_TRAINED_M")
    assert not V.vote_job(outs, base, ledger={})["bars"]["b"]["agrees"]
    outs["m9"]["model_sha256"] = V.TIE_TRAINED_M[0]
    v = V.vote_job(outs, base + "+tieg", ledger={})
    assert v["bars"]["b"]["agrees"] and v["bars"]["b"]["vote"]["overruled"] == "tie:graph"
    assert not V.vote_job(outs, base, ledger={})["bars"]["b"]["agrees"]
    assert V.rejudge(v, base + "+tieg")["bars"]["b"]["vote"]["overruled"] == "tie:graph"
    assert "overruled" not in V.rejudge(v, base)["bars"]["b"]["vote"]
    # a word the align check withdrew (open "unplaced") keeps its objection: overruled the same way,
    # and the vote says so; a line without a trusted clef stays open without the note
    outs["graph"]["bars"]["b"].update(open="unplaced", agrees=False,
                                      align={"was": {"agrees": True, "open": None}})
    v = V.vote_job(outs, base + "+tieg", ledger={})
    assert v["bars"]["b"]["agrees"] and v["bars"]["b"]["vote"]["overruled"] == "tie:graph"
    assert V.vote_job(outs, base, ledger={})["bars"]["b"]["why"] == "tie:graph"
    outs["m9"]["bars"]["b"]["start"] = {"state": "doubt"}
    v = V.vote_job(outs, base + "+tieg", ledger={})
    assert not v["bars"]["b"]["agrees"] and "overruled" not in v["bars"]["b"]["vote"]


def test_hrange_and_lfit_take_the_narrower_checks():
    """+hrange / +lfit (strand vetoes): the vote takes reader_job's range head count and the ledger
    check with the height premise.  The production verdicts keep their names ("heads",
    "ledger"), the narrow ones have their own ("heads_rng", "ledger_fit"): a rule takes what its
    flags say, whatever rule the stored vote was made with, and a narrow check without a
    verdict falls back to the production one."""
    def jb(**kw):
        return dict({"agrees": True, "reading": "A", "reading_t": "A", "conf": 0.9, "fill_ok": True,
                     "homr_t": True}, **kw)
    base = "homr;2:m9,v4,head,graph+ctx+tie"
    outs = {r: {"model": r, "bars": {"b": jb()}} for r in ("m9", "v4", "head", "graph")}
    # the strip count is off, the range count fits: open by default, accepted with +hrange
    outs["m9"]["bars"]["b"].update(heads_ok=False, heads_rng_ok=True)
    v = V.vote_job(outs, base, ledger={})
    assert v["bars"]["b"]["why"] == "heads" and "heads_rng" not in v["bars"]["b"]["checks"]
    v = V.vote_job(outs, base + "+hrange", ledger={})
    assert v["bars"]["b"]["agrees"] and v["bars"]["b"]["checks"]["heads"] is False \
        and v["bars"]["b"]["checks"]["heads_rng"] is True
    # the range count is off too: the veto stays
    outs["m9"]["bars"]["b"].update(heads_rng_ok=False)
    assert V.vote_job(outs, base + "+hrange", ledger={})["bars"]["b"]["why"] == "heads"
    # a bar without a range count keeps the production veto (None is "not counted", not "fits")
    two = {r: {"model": r, "bars": {"b": jb(), "c": jb()}} for r in ("m9", "v4", "head", "graph")}
    two["m9"]["bars"]["b"].update(heads_ok=False)
    two["m9"]["bars"]["c"].update(heads_ok=True, heads_rng_ok=True)
    v = V.vote_job(two, base + "+hrange", ledger={})
    assert v["bars"]["b"]["why"] == "heads" and v["bars"]["c"]["agrees"]
    r = V.parse_rule(base + "+hrange")
    ops = {"homr": {}, "m9": op("A", True), "v4": op("A", True), "head": op("A", True)}
    assert V.decide(r, ops, {"heads": False, "heads_rng": None})["reason"] == "heads"
    assert V.decide(r, ops, {"heads": False, "heads_rng": True})["accepted"]
    assert V.decide(r, ops, {"heads": True, "heads_rng": False})["reason"] == "heads"
    # an M output read without +hrange (heads_ok, no heads_rng_ok anywhere): an error, not a vote
    del outs["m9"]["bars"]["b"]["heads_rng_ok"]
    raises(lambda: V.vote_job(outs, base + "+hrange", ledger={}), "+hrange")
    # ledger: the production mismatch came from a note whose height does not fit
    outs["m9"]["bars"]["b"].update(heads_ok=True, heads_rng_ok=True)
    v = V.vote_job(outs, base, ledger={"b": True}, ledger_fit={"b": False})
    assert v["bars"]["b"]["why"] == "ledger" and "ledger_fit" not in v["bars"]["b"]["checks"]
    v = V.vote_job(outs, base + "+lfit", ledger={"b": True}, ledger_fit={"b": False})
    assert v["bars"]["b"]["agrees"] and v["bars"]["b"]["checks"]["ledger"] is True \
        and v["bars"]["b"]["checks"]["ledger_fit"] is False
    v = V.vote_job(outs, base + "+lfit", ledger={"b": True}, ledger_fit={"b": True})
    assert v["bars"]["b"]["why"] == "ledger"
    # +lfit without a verdict for the bar: the production one; without the data at all: an error
    v = V.vote_job(outs, base + "+lfit", ledger={"b": True}, ledger_fit={})
    assert v["bars"]["b"]["why"] == "ledger"
    raises(lambda: V.vote_job(outs, base + "+lfit", ledger={"b": True}), "+lfit")
    # rejudge: every rule decides on a stored vote as it decides directly, whatever flags the
    # stored vote was made with (the narrow verdicts must not stand in for the production ones)
    outs["m9"]["bars"]["b"].update(heads_ok=False, heads_rng_ok=True)
    kw = {"ledger": {"b": True}, "ledger_fit": {"b": False}}
    rules = (base, base + "+hrange", base + "+lfit", base + "+lfit+hrange")
    want = {base: "ledger", base + "+hrange": "ledger", base + "+lfit": "heads", base + "+lfit+hrange": None}
    stored = V.vote_job(outs, base + "+lfit+hrange", **kw)
    for rule in rules:
        direct = V.vote_job(outs, rule, **kw)["bars"]["b"]
        again = V.rejudge(stored, rule)["bars"]["b"]
        assert direct.get("why") == want[rule] and again.get("why") == want[rule], rule
        assert direct["agrees"] == again["agrees"] == (want[rule] is None)
    # an output of the first version of the flags ("heads" = range count, "heads_all" = the
    # production count, the same for the ledger) is read the same way
    old = json.loads(json.dumps(stored))
    old["bars"]["b"]["checks"] = {"fill": True, "heads": True, "heads_all": False,
                                  "ledger": False, "ledger_all": True}
    for rule in rules:
        assert V.rejudge(old, rule)["bars"]["b"].get("why") == want[rule], rule
    assert V.norm_checks(old["bars"]["b"]["checks"]) == {
        "fill": True, "heads": False, "heads_rng": True, "ledger": True, "ledger_fit": False}
    # the notes +lfit left out are named in the checks ("ledger_off"); they refuse nothing
    outs["m9"]["bars"]["b"].update(heads_ok=True, heads_rng_ok=True, ledger_off=[1.0, 3.5])
    v = V.vote_job(outs, base + "+lfit", ledger={"b": True}, ledger_fit={"b": False})
    assert v["bars"]["b"]["agrees"] and v["bars"]["b"]["checks"]["ledger_off"] == [1.0, 3.5]
    assert "ledger_off" not in V.vote_job(outs, base, ledger={"b": False})["bars"]["b"]["checks"]


def raises(f, part):
    try:
        f()
    except (ValueError, SystemExit) as e:
        assert part in str(e), (part, str(e))
        return
    raise AssertionError("no error: " + part)


def test_wrongbars_flags():
    """+dots, +keyd / +keyl, +ufill, +mv, +cmin (strand wrongbars): each opens an accepted bar with its
    own reason and leaves every other rule alone."""
    ops = {"homr": {}, "m9": fop("B", False, False), "v4": fop("A", True, False),
           "head": fop("A", True, None, 0.95), "graph": fop("A", True, None, 0.9)}
    ch = {"fill": True, "heads": None, "ledger": False, "homr_fill": "ok"}
    base = "r6c+tie+fill"
    assert V.decide(V.parse_rule(base), ops, ch)["accepted"]
    # +dots: the detector shows a dot homr did not read
    miss = dict(ch, dots=False, dots_why=["missed"])
    assert V.decide(V.parse_rule(base), ops, miss)["accepted"]
    d = V.decide(V.parse_rule(base + "+dots"), ops, miss)
    assert not d["accepted"] and d["reason"] == "dots:missed" and d["conf"] is not None
    # a dot homr read and the detector does not show is no veto (DOTS_KINDS), nor is no verdict
    assert V.decide(V.parse_rule(base + "+dots"), ops, dict(ch, dots=False, dots_why=["extra"]))["accepted"]
    assert V.decide(V.parse_rule(base + "+dots"), ops, dict(ch, dots=True))["accepted"]
    assert V.decide(V.parse_rule(base + "+dots"), ops, dict(ch, dots=None))["accepted"]
    # +dots2 (round 6): the same refusal from the wider check, under its own name
    miss2 = dict(ch, dots2=False, dots2_why=["missed"])
    assert V.decide(V.parse_rule(base), ops, miss2)["accepted"]
    assert V.decide(V.parse_rule(base + "+dots"), ops, miss2)["accepted"]
    d = V.decide(V.parse_rule(base + "+dots2"), ops, miss2)
    assert not d["accepted"] and d["reason"] == "dots2:missed" and d["conf"] is not None
    assert V.decide(V.parse_rule(base + "+dots2"), ops, dict(ch, dots2=False, dots2_why=["extra"]))["accepted"]
    assert V.decide(V.parse_rule(base + "+dots2"), ops, dict(ch, dots2=None))["accepted"]
    # +keyd: the line's key in doubt and a note on a step the two keys alter differently
    kd = {"key": -1, "read": 0, "p": 0.51, "hit": True, "system": False}
    assert V.decide(V.parse_rule(base), ops, dict(ch, key_doubt=kd))["accepted"]
    d = V.decide(V.parse_rule(base + "+keyd"), ops, dict(ch, key_doubt=kd))
    assert not d["accepted"] and d["reason"] == "key_doubt"
    # no note on such a step: +keyd leaves the bar, +keyl opens every bar of the line
    nohit = dict(ch, key_doubt=dict(kd, hit=False))
    assert V.decide(V.parse_rule(base + "+keyd"), ops, nohit)["accepted"]
    assert V.decide(V.parse_rule(base + "+keyl"), ops, nohit)["reason"] == "key_doubt"
    # the reading's key was set by the system's other staffs: no doubt
    for f in ("+keyd", "+keyl"):
        assert V.decide(V.parse_rule(base + f), ops, dict(ch, key_doubt=dict(kd, system=True)))["accepted"]
    # +ufill: homr's bar is short and M9 reads another bar, short too (+fill leaves it)
    short = dict(ch, homr_fill="under")
    assert V.decide(V.parse_rule(base), ops, short)["accepted"]
    d = V.decide(V.parse_rule(base + "+ufill"), ops, short)
    assert not d["accepted"] and d["reason"] == "homr_short:m9"
    # +ufill alone asks for the fill fields too, and is not the +fill veto
    r = V.parse_rule("r6c+ufill")
    assert r["fill"] and not r["fill_veto"]
    assert V.decide(r, dict(ops, m9=fop("B", False, True)), short)["reason"] == "homr_short:m9"
    # both sequence readers read homr's short bar (a pickup): it stays
    ops2 = {"homr": {}, "m9": fop("A", True, True), "v4": fop("A", True, True),
            "head": fop("B", False, None), "graph": fop("B", False, None)}
    assert V.decide(V.parse_rule(base + "+ufill"), ops2, short)["accepted"]
    # +mv: M9 and v4 read the same other bar; one alone, or two different bars, leave homr's
    two = dict(ops, m9=fop("B", False, True), v4=fop("B", False, True))
    assert V.decide(V.parse_rule(base), two, ch)["accepted"]
    d = V.decide(V.parse_rule(base + "+mv"), two, ch)
    assert not d["accepted"] and d["reason"] == "m9_v4_agree"
    assert V.decide(V.parse_rule(base + "+mv"), ops, ch)["accepted"]
    assert V.decide(V.parse_rule(base + "+mv"), dict(two, v4=fop("C", False, True)), ch)["accepted"]
    # a reader that differs from homr in the ties only has homr's text: no second reading
    assert V.decide(V.parse_rule(base + "+mv"), dict(two, m9=fop("A", False, True), v4=fop("A", False, True)), ch)["accepted"]
    # +cmin: a reader below CONF_MIN does not count; with two others the bar stays
    low = dict(ops, v4=fop("A", True, False, conf=0.05), head=fop("A", True, None, 0.95),
               graph=fop("B", False, None, 0.9))
    assert V.decide(V.parse_rule(base), low, ch)["accepted"]
    d = V.decide(V.parse_rule(base + "+cmin"), low, ch)
    assert not d["accepted"] and d["status"]["v4"] == "low_conf"
    assert V.decide(V.parse_rule(base + "+cmin"), dict(low, graph=fop("A", True, None, 0.9)), ch)["accepted"]
    assert V.parse_rule("r6c+cmin")["any"][0] == ("m9", V.CONF_MIN)
    # ... and every reader the rule names, the ALL list too (homr has no confidence)
    r4 = V.parse_rule("homr,m9;1:v4,head+cmin")
    assert r4["all"] == [("homr", None), ("m9", V.CONF_MIN)] and r4["any"][0] == ("v4", V.CONF_MIN)
    lowm = {"homr": {}, "m9": fop("A", True, True, conf=0.05), "v4": fop("A", True, True)}
    assert V.decide(V.parse_rule("homr,m9;1:v4,head"), lowm, ch)["accepted"]
    assert V.decide(r4, lowm, ch)["reason"] == "m9_low_conf"
    # the checks of homr's bar only for rules anchored on homr
    for f in ("dots", "keyd", "keyl", "ufill", "mv"):
        raises(lambda: V.parse_rule("m9;2:v4,head,graph+" + f), "anchored on homr")
        assert V.parse_rule("homr,m9;1:v4,head+" + f)[f]
    # a vote asked for a check its readings do not carry is an error (combine too), not a pass
    def jb(**kw):
        return dict({"agrees": True, "reading": "A", "reading_t": "A", "conf": 0.9, "fill_ok": True,
                     "homr_t": True}, **kw)
    outs = {r: {"model": r, "bars": {"b": jb()}} for r in ("m9", "v4", "head", "graph")}
    raises(lambda: V.vote_job(outs, base + "+dots", ledger={}), "+dots")
    raises(lambda: V.vote_job(outs, base + "+keyd", ledger={}), "+keyd")
    raises(lambda: V.vote_job(outs, base + "+keyl", ledger={}), "+keyl")
    # reader_job says which checks a read ran ("checks_run"); the vote keeps it and rejudge
    # refuses a rule whose check the stored vote was not made with
    outs["m9"]["checks_run"] = ["dots"]
    v = V.vote_job(outs, base + "+dots", ledger={})
    assert v["checks_run"] == ["dots"] and v["bars"]["b"]["agrees"]
    raises(lambda: V.vote_job(outs, base + "+dots+keyd", ledger={}), "+keyd")
    raises(lambda: V.rejudge(v, base + "+keyd"), "+keyd")
    raises(lambda: V.rejudge(v, base + "+hrange"), "+hrange")
    raises(lambda: V.rejudge(v, base + "+tieg"), "TIE_TRAINED_M")
    assert V.rejudge(v, base)["bars"]["b"]["agrees"] and V.rejudge(v, base + "+dots")["bars"]["b"]["agrees"]
    del outs["m9"]["checks_run"]
    assert "checks_run" not in V.vote_job(outs, base, ledger={})
    outs["m9"]["bars"]["b"].update(dots_ok=True, key_check="not_checked:no_layout")
    v = V.vote_job(outs, base + "+dots+keyd", ledger={})
    # a bar the key check could not look at is not refused, and says so
    assert v["bars"]["b"]["agrees"] and v["bars"]["b"]["checks"]["key_check"] == "not_checked:no_layout"
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        del outs["m9"]["bars"]["b"]["dots_ok"]
        for r, o in outs.items():
            with open(os.path.join(d, r + ".json"), "w") as f:
                json.dump(o, f)
        argv = ["combine", "--rule", base + "+dots", "--out", os.path.join(d, "out.json")] \
            + [x for r in outs for x in ("--" + r, os.path.join(d, r + ".json"))]
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()) as err:
            raises(lambda: V.main(argv), "2")
        assert "+dots" in err.getvalue() and not os.path.exists(os.path.join(d, "out.json"))
    # an explicit threshold of the rule is kept
    assert V.parse_rule("homr;2:m9@0.5,v4+cmin")["any"] == [("m9", 0.5), ("v4", V.CONF_MIN)]
    # without the flags the parsed rule is what it was
    r0, r1 = V.parse_rule("r6c+tie+fill"), V.parse_rule("r6c+tie+fill+dots")
    assert r0["spec"] == "homr;2:m9,v4,head,graph+ctx+fill+tie" and "dots" not in r0
    assert r1["dots"] and r1["any"] == r0["any"]


def test_key_doubt_and_dots_of_reader_job():
    from inkmap_omr import reader_job as J, ink_dots as K
    # one staff, centre line y = 200, staff space 20; the line start: reading one flat, model none
    st = [([0.0, 400.0], [200.0, 200.0], {"key": -1, "read": {"key": 0, "key_p": 0.5}}, 20.0)]
    b = {"notes": [{"step": "B", "octave": 4, "x": 100, "y": 200}, {"step": "G", "octave": 4, "x": 150, "y": 220}]}
    assert J.key_doubt(b, st) == ({"key": -1, "read": 0, "p": 0.5, "hit": True, "system": False}, "doubt")
    assert J.key_doubt({"notes": [{"step": "G", "octave": 4, "x": 150, "y": 220}]}, st)[0]["hit"] is False
    # checked and the keys agree: "ok".  Everything else says why it was not checked: no layout
    # (the reason layout_starts gave), no placed note, no staff near, no key at the start
    same = [(st[0][0], st[0][1], {"key": 0, "read": {"key": 0, "key_p": 1.0}}, 20.0)]
    assert J.key_doubt(b, same) == (None, "ok")
    assert J.key_doubt(b, None) == (None, "not_checked:no_layout")
    assert J.key_doubt(b, "no_line_starts") == (None, "not_checked:no_line_starts")
    assert J.key_doubt({"notes": []}, st) == (None, "not_checked:no_notes")
    assert J.key_doubt({"notes": [{"step": "B", "rest": True}]}, st) == (None, "not_checked:no_notes")
    for start in ({"key": None, "read": {"key": 0}}, {"key": -1, "read": {}}, {"key": -1}):
        assert J.key_doubt(b, [(st[0][0], st[0][1], start, 20.0)]) == (None, "not_checked:no_key")
    # a note far from every staff has no line start
    far = {"notes": [{"step": "B", "octave": 4, "x": 100, "y": 900}]}
    assert J.key_doubt(far, st) == (None, "not_checked:no_staff")
    # layout_starts on homr's own layout files (--line-starts; systems cut from three pages of
    # the cleared prints, line points thinned): the field names, the reasons
    data = os.path.join(HERE, "data")
    staffs, why = J.layout_starts(os.path.join(data, "layout-ver-esc-p-084.json"))
    assert why is None and len(staffs) == 4 and [s[3] for s in staffs] == [12.75, 13.25, 13.25, 12.75]
    xs, ys, start, space = staffs[2]
    assert xs[0] == 214 and xs[-1] == 1390 and 1860 < ys[0] < 1880 and xs == sorted(xs)
    assert start["key"] == -1 and start["read"]["key"] == 0 and start["read"]["key_p"] == 0.9854 \
        and start["key_against_system"] is True and start["state"] == "printed"
    # a bar on the third staff (the model read no flat, the system's other staffs carry one)
    nb = {"notes": [{"step": "B", "octave": 4, "x": 700, "y": 1871}]}
    assert J.key_doubt(nb, staffs) == ({"key": -1, "read": 0, "p": 0.9854, "hit": True, "system": True},
                                       "doubt")
    nb["notes"][0]["step"] = "A"
    assert J.key_doubt(nb, staffs)[0]["hit"] is False
    # ... on the first staff (key -1 read as -1): checked, no doubt; between the staffs the
    # nearer one counts
    assert J.key_doubt({"notes": [{"step": "B", "x": 700, "y": 1590}]}, staffs) == (None, "ok")
    assert J.key_doubt({"notes": [{"step": "B", "x": 700, "y": 1700}]}, staffs) == (None, "ok")
    assert J.key_doubt({"notes": [{"step": "B", "x": 700, "y": 1830}]}, staffs)[1] == "doubt"
    # a line homr marked "unsure" with the key it carried (-3) against the model's 0, no system guard
    staffs, why = J.layout_starts(os.path.join(data, "layout-eli-nov-p-084.json"))
    assert why is None and len(staffs) == 6 and staffs[3][2]["state"] == "unsure"
    kd, stat = J.key_doubt({"notes": [{"step": "E", "x": 900, "y": 2553}]}, staffs)
    assert stat == "doubt" and kd == {"key": -3, "read": 0, "p": 0.473, "hit": True, "system": False}
    assert J.key_doubt({"notes": [{"step": "C", "x": 900, "y": 2553}]}, staffs)[0]["hit"] is False
    assert J.key_doubt({"notes": [{"step": "E", "x": 900, "y": 2826}]}, staffs)[0] == {
        "key": -3, "read": -1, "p": 0.9328, "hit": True, "system": False}
    # a start without a key (the job begins there without one): not checked, and it says so
    staffs, why = J.layout_starts(os.path.join(data, "layout-eli-nov-p-098.json"))
    assert why is None and staffs[0][2]["key"] is None
    assert J.key_doubt({"notes": [{"step": "B", "x": 900, "y": 960}]}, staffs) == (None, "not_checked:no_key")
    assert J.key_doubt({"notes": [{"step": "B", "x": 900, "y": 1117}]}, staffs) == (None, "ok")
    # no layout, an unreadable one, one of a homr without --line-starts, one without staffs
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.layout.json")
        assert J.layout_starts(p) == (None, "no_layout")
        with open(p, "w") as f:
            f.write("{")
        assert J.layout_starts(p) == (None, "no_layout")
        with open(os.path.join(data, "layout-ver-esc-p-084.json")) as f:
            lay = json.load(f)
        del lay["systems"][0]["staffs"][1]["start"]
        with open(p, "w") as f:
            json.dump(lay, f)
        assert J.layout_starts(p) == (None, "no_line_starts") and J.line_starts(p) is False
        with open(p, "w") as f:
            json.dump({"systems": []}, f)
        assert J.layout_starts(p) == (None, "no_staffs")
    assert J.key_steps(3, 4) == {"D"} and J.key_steps(-1, 1) == {"B", "F"} and J.key_steps(2, 2) == set()
    # dots: durations
    assert [K.homr_dots(d) for d in ("1", "3/2", "3/4", "7/4", "1/3", "2", "6", "3", "7/2", "4", "1/2")] \
        == [0, 1, 1, 2, 0, 0, 1, 1, 2, 0, 0]
    import numpy as np
    sp = 20
    cls = np.zeros((400, 400), np.uint8)
    cls[196:204, 126:134] = K.DOT                     # one dot 1.5 spaces right of the head at x = 100
    blobs = K.dot_blobs(cls, sp)
    assert len(blobs) == 1
    bar = {"notes": [{"x": 100, "y": 200, "dur": "1"}, {"x": 250, "y": 200, "dur": "1"}]}
    ok, kinds = K.verdict(K.evidence(bar, blobs, sp))
    assert ok is False and kinds == ["missed"]
    bar["notes"][0]["dur"] = "3/2"
    assert K.verdict(K.evidence(bar, blobs, sp)) == (True, [])
    bar["notes"][1]["dur"] = "3/2"
    assert K.verdict(K.evidence(bar, blobs, sp)) == (False, ["extra"])
    # a staccato dot above the head is no augmentation dot; a rest has no opinion
    cls2 = np.zeros((400, 400), np.uint8)
    cls2[166:174, 96:104] = K.DOT
    bar2 = {"notes": [{"x": 100, "y": 200, "dur": "1"}, {"rest": True, "x": 200, "y": 200, "dur": "1"}]}
    assert K.verdict(K.evidence(bar2, K.dot_blobs(cls2, sp), sp)) == (True, [])
    assert K.verdict([]) == (None, [])
    # the window ends before homr's next NOTE: a dot right of it belongs to that note ...
    def one(dots, notes):
        c = np.zeros((400, 600), np.uint8)
        for x, y in dots:
            c[y - 4:y + 4, x - 4:x + 4] = K.DOT
        return K.evidence({"notes": notes}, K.dot_blobs(c, sp), sp)
    ev = one([(156, 200)], [{"x": 100, "y": 200, "dur": "1"}, {"x": 140, "y": 200, "dur": "1"}])
    assert [e["nx"] for e in ev] == [2.0, None] and K.verdict(ev) == (False, ["missed"])
    assert K.seen_dots(ev[0]["ev"], ev[0]["nx"]) == 0 and K.seen_dots(ev[1]["ev"], ev[1]["nx"]) == 1
    assert K.seen_dots(ev[0]["ev"], None) == 1        # without the bound the first note took it
    ev = one([(156, 200)], [{"x": 100, "y": 200, "dur": "1"}, {"x": 140, "y": 200, "dur": "3/2"}])
    assert K.verdict(ev) == (True, [])
    # ... but not before its next rest (homr puts a rest where it lost a dot)
    ev = one([(130, 200)], [{"x": 100, "y": 200, "dur": "1"}, {"rest": True, "x": 135, "y": 200, "dur": "1/2"}])
    assert ev[0]["nx"] is None and K.verdict(ev) == (False, ["missed"])
    # a chord (heads within CHORD_DX): the other head is not "the next note", one dot per head
    # in its own row, and the chord has the dots homr read when its heads show them
    chord = [{"x": 100, "y": 200, "dur": "3/2"}, {"x": 104, "y": 240, "dur": "3/2"},
             {"x": 300, "y": 200, "dur": "1/2"}]
    ev = one([(130, 200), (134, 240)], chord)
    assert [e["nx"] for e in ev] == [10.0, 9.8, None] and K.verdict(ev) == (True, [])
    chord[0]["dur"] = chord[1]["dur"] = "1"
    assert K.verdict(one([(130, 200), (134, 240)], chord)) == (False, ["missed"])
    # a second dot in the same row: homr's single dot is not the print's two; a dot of another
    # row is no second dot
    two = [{"x": 100, "y": 200, "dur": "3/2"}, {"x": 300, "y": 200, "dur": "1/4"}]
    ev = one([(130, 200), (146, 200)], two)
    assert K.seen_dots(ev[0]["ev"], ev[0]["nx"]) == 2 and K.verdict(ev) == (False, ["missed"])
    two[0]["dur"] = "7/4"
    assert K.verdict(one([(130, 200), (146, 200)], two)) == (True, [])
    assert K.verdict(one([(130, 200)], two)) == (False, ["extra"])
    ev = one([(130, 200), (146, 212)], two)
    assert K.seen_dots(ev[0]["ev"], ev[0]["nx"]) == 1


def test_rejudge_keeps_the_align_check_rule():
    """rejudge decides as vote_job: a word the align check withdrew must not open the way."""
    was = {"align": {"was": {"agrees": True, "open": None}}}
    outs = {"m9": {"model": "x", "bars": {"b": dict({"agrees": False, "reading": "A", "conf": 0.9,
                                                    "fill_ok": False, "open": "unplaced"}, **was)}},
            "v4": {"model": "y", "bars": {"b": {"agrees": True, "reading": "A", "conf": 0.9, "fill_ok": True}}},
            "head": {"model": "z", "bars": {"b": {"agrees": True, "reading": "A", "conf": 0.9}}}}
    v = V.vote_job(outs, "homr;2:m9,v4,head", ledger={})
    assert not v["bars"]["b"]["agrees"] and v["bars"]["b"]["why"] == "fill_bad"
    r = V.rejudge(v, "homr;2:m9,v4,head")
    assert not r["bars"]["b"]["agrees"] and r["bars"]["b"]["why"] == "fill_bad"


def test_checked_clef_source():
    """reader_job --checked-clef: homr's checked clef where the line prints its clef and has no
    mark; the doubt rule kept (a marked line and a page without line starts read as before);
    every choice names its source, and a line not read with the checked clef says why."""
    import tempfile
    from inkmap_omr.reader_job import staff_clef, line_starts, clef_unchecked
    doubt = {"state": "doubt", "why": "the clef model and the reading differ at the line's start",
             "clef": "G2"}
    none = {"state": "none", "why": "the job begins without a clef on this staff"}
    carried = {"state": "carried", "clef": "F4", "key": 2, "conf": 1.0}
    # without the option: as it always was (own, the reading's where the reader read no clef)
    assert staff_clef(None, None, "bass", "treble") == ("bass", "own")
    assert staff_clef(None, None, None, "treble") == ("treble", "reading")
    assert staff_clef(None, None, "bass", "treble", mode="reading") == ("treble", "reading")
    assert staff_clef("alto", carried, "bass", "treble") == ("alto", "told")
    assert staff_clef(None, carried, "treble", "treble") == ("bass", "carried")
    # with it: an unmarked line of a page WITH line starts takes homr's clef
    assert staff_clef(None, None, "bass", "treble", checked=True, starts=True) == ("treble", "homr")
    # no line start = nothing was checked = today's own clef: a page whose layout has no line
    # starts (False), and a page without a readable layout (None)
    for starts in (False, None):
        assert staff_clef(None, None, "bass", "treble", checked=True, starts=starts) == ("bass", "own")
        assert staff_clef(None, None, None, "treble", checked=True, starts=starts) == ("treble", "reading")
    assert staff_clef(None, None, "bass", "treble", checked=True) == ("bass", "own")
    assert clef_unchecked(None, None, "treble", None) == "no_layout"
    assert clef_unchecked(None, False, "treble", None) == "no_line_starts"
    assert clef_unchecked(doubt, True, "treble", None) == "mark:doubt"
    assert clef_unchecked(None, True, None, None) == "no_homr_clef"
    assert clef_unchecked(None, True, "treble", False) == "unconfirmed"
    assert clef_unchecked(None, True, "treble", True) is None
    # the doubt rule: a marked line keeps today's clef (its bars are open by the mark)
    assert staff_clef(None, doubt, "bass", "treble", checked=True, starts=True) == ("bass", "own")
    assert staff_clef(None, none, "bass", "treble", checked=True, starts=True) == ("bass", "own")
    assert staff_clef(None, doubt, None, "treble", checked=True, starts=True) == ("treble", "reading")
    # told and carried win as before; a clef the reader cannot write falls back to its own
    assert staff_clef("alto", None, "bass", "treble", checked=True, starts=True) == ("alto", "told")
    assert staff_clef(None, carried, "treble", "treble", checked=True, starts=True) == ("bass", "carried")
    assert staff_clef(None, None, "bass", None, checked=True, starts=True) == ("bass", "own")
    assert staff_clef(None, None, None, None, checked=True, starts=True) == (None, "reading")
    # --clef reading is not changed by the option (the caller turns it off there)
    assert staff_clef(None, None, "bass", "treble", mode="reading", checked=True, starts=True) \
        == ("treble", "reading")
    assert staff_clef(None, None, "bass", "alto", checked=True, starts=True, confirmed=False) == ("bass", "own")
    assert staff_clef(None, None, "bass", "alto", checked=True, starts=True, confirmed=True) == ("alto", "homr")
    assert staff_clef(None, None, None, "alto", checked=True, starts=True, confirmed=False) == ("alto", "reading")
    assert staff_clef(None, carried, "treble", "alto", checked=True, starts=True, confirmed=False) \
        == ("bass", "carried")
    with tempfile.TemporaryDirectory() as d:
        def lay(staffs):
            p = os.path.join(d, "x.layout.json")
            with open(p, "w") as f:
                json.dump({"systems": [{"staffs": staffs}]}, f)
            return p
        assert line_starts(lay([{"start": {"state": "printed"}}, {"start": {"state": "none"}}])) is True
        assert line_starts(lay([{"start": {"state": "printed"}}, {}])) is False
        assert line_starts(lay([])) is False
        assert line_starts(os.path.join(d, "missing.json")) is None
    assert line_starts(os.path.join(HERE, "data", "layout-ver-esc-p-084.json")) is True


def test_checked_clef_confirmed_two_step_flow():
    """--checked-clef confirmed as reader_job runs it: every reader reads the staves first and
    says which clef it read on each staff (read_steps' first yield); the witnesses of all
    readers (clef_witnesses) go back in, and each reader chooses its clef per staff
    (checked_ctx); the vote then asks the readers' OWN clefs (+ctx).  One reader must not put
    all the others on homr's clef."""
    from collections import Counter
    from inkmap_omr.reader_job import clef_confirmed, clef_witnesses, checked_ctx

    def step1(line):
        """what read_steps yields for a reader that read these clefs: {staff id: clef | None}"""
        part = Counter(c for c in line.values() if c is not None)
        return {"part": {"P1": part}, "line": line}

    def flow(homr, lines, starts=True, start=None):
        """both steps for one staff (0, 0): {reader: (clef, source, why unchecked)} and the vote
        opinions of a bar on it."""
        seen = clef_witnesses({r: step1(ln) for r, ln in lines.items()})
        assert "head" not in seen and set(seen) == set(lines) - {"head"}
        res, ops = {}, {"homr": {}}
        for r, ln in lines.items():
            own = ln.get((0, 0))
            clef, src, clef0, conf, why = checked_ctx(None, start, own, homr, "own", True, starts,
                                                      seen, (0, 0))
            res[r] = (clef, src, why)
            ops[r] = dict(op("A" if clef == homr else r, clef == homr), ctx=f"{clef}/0", ctx_src=src,
                          ctx_own=f"{clef0}/0", ctx_line=None if own is None else f"{own}/0")
            if conf is not None:
                ops[r]["ctx_confirmed"] = conf
        return res, ops

    s = (0, 0)
    # the review's scenario (BWV 248 m. 5): homr alto without a mark, M9 reads alto, v4 and the
    # graph reader read bass on the line.  Not confirmed: every reader keeps its own clef, the
    # bar stays open as it is today (M9 and the head reader agree, the head reader's clef has
    # no independent witness)
    lines = {"m9": {s: "alto"}, "v4": {s: "bass"}, "head": {s: "alto"}, "graph": {s: "bass"}}
    res, ops = flow("alto", lines)
    assert res == {"m9": ("alto", "own", "unconfirmed"), "v4": ("bass", "own", "unconfirmed"),
                   "head": ("alto", "own", "unconfirmed"), "graph": ("bass", "own", "unconfirmed")}
    d = V.decide(V.parse_rule("r6c+tie+fill"), ops, {})
    assert not d["accepted"] and d["status"]["head"] == "ctx_unconfirmed" \
        and d["reason"].startswith("need_2_of")
    # with `on` no witnesses are asked: every reader stands on homr's clef and the bar is
    # accepted on M9, v4 and graph (that is what `on` is: homr's ck model is the only check of
    # the clef); the vote still does not take the shared ctx for a confirmation of the head reader
    res, ops = {}, {"homr": {}}
    for r, ln in lines.items():
        clef, src, clef0, conf, why = checked_ctx(None, None, ln[s], "alto", "own", True, True, None, s)
        assert (clef, src, conf, why) == ("alto", "homr", None, None)
        ops[r] = dict(op("A", True), ctx="alto/0", ctx_src=src, ctx_own=f"{clef0}/0", ctx_line=f"{ln[s]}/0")
    d = V.decide(V.parse_rule("r6c+tie+fill"), ops, {})
    assert d["accepted"] and d["status"] == {"homr": "agrees", "m9": "agrees", "v4": "agrees",
                                             "graph": "agrees", "head": "ctx_unconfirmed"}
    # one witness against one: not confirmed.  One witness, the others without a clef of their
    # own on the line (the graph reader found none: its "treble" is a default): confirmed
    assert not clef_confirmed("alto", s, clef_witnesses({"m9": step1({s: "alto"}), "v4": step1({s: "bass"})}))
    res, ops = flow("treble", {"m9": {s: "treble"}, "v4": {s: None}, "head": {s: "treble"}, "graph": {s: None}})
    assert all(v == ("treble", "homr", None) for v in res.values())
    # the head reader is no witness (its clef is M9's)
    res, _ = flow("alto", {"m9": {s: None}, "v4": {s: None}, "head": {s: "alto"}, "graph": {s: None}})
    assert res["v4"] == ("alto", "reading", "unconfirmed") and res["head"] == ("alto", "own", "unconfirmed")
    # a reader's clef on ANOTHER staff of the part is no witness for this one (the part's
    # majority put a treble line of a bass part on bass, and the reverse)
    seen = clef_witnesses({"m9": step1({(0, 0): None, (0, 1): "bass", (0, 2): "bass"}),
                           "v4": step1({(0, 0): None, (0, 1): "bass"})})
    assert not clef_confirmed("bass", (0, 0), seen) and clef_confirmed("bass", (0, 1), seen)
    assert not clef_confirmed("bass", (0, 2), {}) and not clef_confirmed("bass", (9, 9), seen)
    # an octave clef counts as its clef
    seen = clef_witnesses({"m9": step1({s: "treble_8"}), "graph": step1({s: "treble"})})
    assert clef_confirmed("treble", s, seen) and clef_confirmed("treble_8", s, seen)
    # all witnesses read homr's clef: every reader takes it, and says so; a marked line and a
    # page without line starts keep the own clef whatever the witnesses say
    lines = {"m9": {s: "bass"}, "v4": {s: "bass"}, "head": {s: "bass"}, "graph": {s: "bass"}}
    res, ops = flow("bass", lines)
    assert all(v == ("bass", "homr", None) for v in res.values())
    assert V.decide(V.parse_rule("r6c+tie+fill"), ops, {})["status"]["head"] == "agrees"
    res, _ = flow("bass", dict(lines, v4={s: "treble"}), starts=False)
    assert res["v4"] == ("treble", "own", "no_line_starts") and res["m9"] == ("bass", "own", "no_line_starts")
    res, _ = flow("bass", dict(lines, v4={s: "treble"}), starts=None)
    assert res["v4"] == ("treble", "own", "no_layout")
    res, _ = flow("bass", dict(lines, v4={s: "treble"}), start={"state": "doubt"})
    assert res["v4"] == ("treble", "own", "mark:doubt")
    # the vote keeps the source and the own clefs of every reader's bar
    def out(src):
        return {"model": "x", "bars": {"b": {"agrees": True, "reading": "A", "conf": 0.9,
                                             "ctx": "treble/0", "ctx_src": src, "ctx_own": "bass/0",
                                             "ctx_line": None, "ctx_unchecked": None}}}
    v = V.vote_job({"m9": out("homr"), "v4": out("homr"), "head": out("homr")}, "homr;2:m9,v4,head+ctx",
                   ledger={})
    rd = v["bars"]["b"]["readers"]
    assert rd["m9"]["ctx_src"] == "homr" and rd["v4"]["ctx_own"] == "bass/0" \
        and "ctx_line" in rd["v4"] and rd["v4"]["ctx_line"] is None and v["bars"]["b"]["ctx_src"] == "homr"
    # the head reader agrees with M9 on homr's clef; v4 read no clef on the line itself: the
    # shared ctx "treble/0" is no confirmation
    assert v["bars"]["b"]["vote"]["status"]["head"] == "ctx_unconfirmed"


def test_checked_clef_values_are_checked():
    """an unknown value of --checked-clef / $INKMAP_CHECKED_CLEF is an error (argparse does not
    check a default against its choices: "", "0", "Confirmed" meant "on")."""
    import subprocess
    from inkmap_omr import paths
    cmd = paths.command("read") + ["--manifest", "none.json", "--out", "none.out.json"]
    for val in ("", "0", "false", "Confirmed", "confirm", "ON"):
        r = subprocess.run(cmd, env=dict(os.environ, INKMAP_CHECKED_CLEF=val), capture_output=True, text=True)
        assert r.returncode == 2 and "is not one of off, on, confirmed" in r.stderr, (val, r.stderr[-300:])
    r = subprocess.run(cmd + ["--checked-clef", "Confirmed"], capture_output=True, text=True)
    assert r.returncode == 2 and "invalid choice" in r.stderr
    for val in ("off", "on", "confirmed"):       # a known value gets past the option (no manifest: another error)
        r = subprocess.run(cmd, env=dict(os.environ, INKMAP_CHECKED_CLEF=val), capture_output=True, text=True)
        assert r.returncode != 0 and "is not one of" not in r.stderr, (val, r.stderr[-300:])


def test_tie_flags_need_a_tie_trained_model_before_any_reading():
    """reader_job --vote with +tieg / +tie2 and an M model that is not in TIE_TRAINED_M stops at
    the options (no manifest is read); the rule without the flag gets past them."""
    import subprocess
    import tempfile
    from inkmap_omr import paths
    with tempfile.TemporaryDirectory() as d:
        model = os.path.join(d, "reader.pt")
        with open(model, "wb") as f:
            f.write(b"not a tie-trained model")
        cmd = paths.command("read") + ["--manifest", os.path.join(d, "none.json"), "--out",
                                       os.path.join(d, "out.json"), "--model", model]
        for rule in ("r6c+tie+fill+hrange+lfit+tieg", "r6c+tie+tie2"):
            r = subprocess.run(cmd + ["--vote", rule], capture_output=True, text=True)
            assert r.returncode == 2 and "TIE_TRAINED_M" in r.stderr, (rule, r.stderr[-300:])
        r = subprocess.run(cmd + ["--vote", "r6c+tie+fill+hrange+lfit"], capture_output=True, text=True)
        assert r.returncode != 0 and "TIE_TRAINED_M" not in r.stderr and "none.json" in r.stderr


def test_checks_veto_in_production_order():
    ops = {"homr": {}, "m9": op("A", True), "v4": op("A", True)}
    r0 = V.parse_rule("r0")
    assert V.decide(r0, ops, {"fill": False, "ledger": True, "heads": False})["reason"] == "fill_bad"
    assert V.decide(r0, ops, {"fill": True, "ledger": True, "heads": False})["reason"] == "ledger"
    assert V.decide(r0, ops, {"fill": None, "ledger": None, "heads": False})["reason"] == "heads"
    assert V.decide(r0, ops, {"fill": True, "ledger": False, "heads": None})["accepted"]
    # M9's checks do not veto a bar whose accepted reading M9 does not share (r6)
    ops6 = {"homr": {}, "m9": op("X", False), "v4": op("A", True), "head": op("A", True)}
    d = V.decide(V.parse_rule("r6"), ops6, {"fill": False, "heads": False, "ledger": False})
    assert d["accepted"] and d["agree"] == ["homr", "v4", "head"]
    assert V.decide(V.parse_rule("r6"), ops6, {"ledger": True})["reason"] == "ledger"
    # ledger is a check of homr's notes: no veto for a rule without homr
    ops = {"m9": op("A"), "v4": op("A")}
    assert V.decide(V.parse_rule("r0n"), ops, {"ledger": True})["accepted"]


def job(bars, model="m9/reader.pt"):
    return {"version": 1, "model": model, "model_sha256": "0" * 64, "bars": bars, "pages": []}


def bar(agrees, reading, conf=0.99, fill_ok=True, **kw):
    return dict({"agrees": agrees, "reading": reading, "conf": conf, "fill_ok": fill_ok}, **kw)


def production(m9raw, v4raw, ledger_bad):
    """reader_job's production path on raw outputs: confirm, then the ledger and head checks."""
    out = confirm(m9raw, v4raw)
    for k, b in out["bars"].items():
        if b["agrees"] and ledger_bad.get(k):
            out["bars"][k] = dict(b, agrees=False, why="ledger")
    for k, b in out["bars"].items():
        if b["agrees"] and b.get("heads_ok") is False:
            out["bars"][k] = dict(b, agrees=False, why="heads")
    return out


def cases():
    """every combination of M9 / v4 agreement, fill, heads and ledger, and a missing v4 bar."""
    m9, v4, ledger = {}, {}, {}
    i = 0
    for ma in (True, False):
        for va in (True, False, None):
            for fill in (True, False, None):
                for heads in (True, False, None):
                    for led in (True, False):
                        k = f"P1/s0/b{i:03d}"
                        kw = {} if heads is None else {"heads_ok": heads}
                        m9[k] = bar(ma, "A" if ma else "X", fill_ok=fill, **kw)
                        if va is not None:
                            v4[k] = bar(va, "A" if va else "Y")
                        ledger[k] = led
                        i += 1
    return job(m9), job(v4, "model_v4/reader.pt"), ledger


def test_r0_is_the_production_path():
    m9, v4, ledger = cases()
    prod = production(m9, v4, ledger)
    vote = V.vote_job({"m9": m9, "v4": v4}, "r0", ledger=ledger)
    assert sorted(prod["bars"]) == sorted(vote["bars"])
    for k in prod["bars"]:
        assert prod["bars"][k]["agrees"] == vote["bars"][k]["agrees"], k
        assert vote["bars"][k]["confirm"] == prod["bars"][k]["confirm"], k
    # agreed: M9 and v4 agree, fill ok / None, heads ok / None, no ledger mismatch: 2 x 2
    assert sum(b["agrees"] for b in vote["bars"].values()) == 4
    # the same from M9's own output with its checks applied (reader_job --confirm none): the raw
    # agreement and the ledger flag are recovered from why
    m9c = {"bars": {}}
    for k, b in m9["bars"].items():
        if b["agrees"] and ledger[k]:
            b = dict(b, agrees=False, why="ledger")
        elif b["agrees"] and b.get("heads_ok") is False:
            b = dict(b, agrees=False, why="heads")
        m9c["bars"][k] = b
    vote2 = V.vote_job({"m9": dict(m9, **m9c), "v4": v4}, "r0")
    assert {k: b["agrees"] for k, b in vote2["bars"].items()} == \
        {k: b["agrees"] for k, b in prod["bars"].items()}


def test_rejudge_equals_direct_vote_and_is_deterministic():
    m9, v4, ledger = cases()
    head = job({k: bar(b["agrees"], b["reading"], conf=0.85) for k, b in m9["bars"].items()},
               "g1/model.pt")
    outs = {"m9": m9, "v4": v4, "head": head}
    for rule in ("r1", "r2", "homr,m9;1:v4,head@0.9", "r4"):
        direct = V.vote_job(outs, rule, ledger=ledger)
        again = V.rejudge(V.vote_job(outs, "r0", ledger=ledger), rule)
        assert json.dumps(direct, sort_keys=True) == json.dumps(again, sort_keys=True), rule
    a = json.dumps(V.vote_job(outs, "r1", ledger=ledger), sort_keys=True, indent=1)
    b = json.dumps(V.vote_job(dict(reversed(list(outs.items()))), "r1", ledger=ledger),
                   sort_keys=True, indent=1)
    assert a == b


def test_every_bar_has_reason_and_conf():
    m9, v4, ledger = cases()
    out = V.vote_job({"m9": m9, "v4": v4}, "r1", ledger=ledger)
    for k, b in out["bars"].items():
        assert b["vote"]["reason"] and (b["agrees"] == (b["vote"]["reason"] == "accepted"))
        assert "conf" in b["vote"] and (b["agrees"] or b["why"] == b["vote"]["reason"])
        assert set(b["vote"]["status"]) >= {"homr", "m9", "v4"}


def test_production_keys_in_vote_output():
    m9, v4, ledger = cases()
    out = V.vote_job({"m9": m9, "v4": v4}, "r0", ledger=ledger)
    assert out["confirm_model"] == "model_v4/reader.pt" and out["confirm_model_sha256"] == "0" * 64
    for k, b in out["bars"].items():
        if k in v4["bars"]:
            assert b["confirm_fill_ok"] == v4["bars"][k]["fill_ok"]
        else:
            assert "confirm_fill_ok" not in b and b["confirm"] is None


def test_verify_model_against_models_json(tmp_path=None):
    import hashlib
    import tempfile
    from inkmap_omr import paths
    d = tmp_path or tempfile.mkdtemp()
    d = str(d)
    os.makedirs(os.path.join(d, "synth", "e11c", "model_x"))
    f = os.path.join(d, "synth", "e11c", "model_x", "reader.pt")
    with open(f, "wb") as fh:
        fh.write(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    with open(os.path.join(d, "MODELS.json"), "w") as fh:
        json.dump({"models": [{"path": "synth/e11c/model_x/reader.pt", "sha256": sha}]}, fh)
    old = paths.MODELS, paths._LISTED
    try:
        paths.MODELS, paths._LISTED = d, None
        paths._SHA.clear()
        paths.verify_model(f)                       # listed, right sha: passes
        paths.verify_model(os.path.join(d, "MODELS.json"))   # not listed: passes
        with open(f, "wb") as fh:
            fh.write(b"other")
        paths._SHA.clear()
        try:
            paths.verify_model(f)
        except SystemExit as e:
            assert "sha256" in str(e)
        else:
            raise AssertionError("a wrong sha256 must stop")
    finally:
        paths.MODELS, paths._LISTED = old
        paths._SHA.clear()


if __name__ == "__main__":
    for name, f in sorted(globals().items()):
        if name.startswith("test_"):
            f()
    print("ok")


def test_manifest_onsets_place_a_second_voice_where_the_reading_has_it():
    """A second voice that enters inside the bar: without onsets (old manifests) it lands on the
    first beat, as before; with the manifest's onsets it stands where the reading has it."""
    from fractions import Fraction as F
    from inkmap_omr.reader_job import has_onsets, homr_bar, homr_bar_ties
    def note(step, octave, dur, voice, onset=None, **kw):
        n = {"rest": False, "step": step, "alter": 0, "octave": octave, "dur": dur, "voice": voice, **kw}
        if onset is not None:
            n["onset"] = onset
        return n
    old = [note("C", 5, "2", "1"), note("D", 5, "2", "1"), note("E", 4, "2", "2")]
    new = [note("C", 5, "2", "1", "0"), note("D", 5, "2", "1", "2"), note("E", 4, "2", "2", "2")]
    # without onsets: exactly the old reading of the bar (voice 2 on beat 0)
    assert homr_bar(old) == (((F(0), 64, F(2)), (F(0), 72, F(2)), (F(2), 74, F(2))), F(4))
    # with onsets: the lower voice enters on the third quarter
    assert homr_bar(new) == (((F(0), 72, F(2)), (F(2), 64, F(2)), (F(2), 74, F(2))), F(4))
    assert tuple(x[:3] for x in homr_bar_ties(new)) == homr_bar(new)[0]
    assert homr_bar_ties(new)[1] == (F(2), 64, F(2), False)
    # a chord note carries its own onset; one voice in order reads the same either way
    chord_old = [note("C", 4, "1", "1"), note("E", 4, "1", "1", chord=True), note("G", 4, "3", "1")]
    chord_new = [note("C", 4, "1", "1", "0"), note("E", 4, "1", "1", "0", chord=True),
                 note("G", 4, "3", "1", "1")]
    assert homr_bar(chord_old) == homr_bar(chord_new)
    assert homr_bar_ties(chord_old) == homr_bar_ties(chord_new)
    # a gap in the reading's timing is kept: the bar's length is its latest end
    gap = [note("C", 4, "1", "1", "0"), note("D", 4, "1", "1", "3")]
    assert homr_bar(gap) == (((F(0), 60, F(1)), (F(3), 62, F(1))), F(4))
    man = lambda notes: {"pages": [{"image": "x.png", "bars": [{"id": "P1/s1/b1", "notes": notes}]}]}
    assert not has_onsets(man(old)) and has_onsets(man(new))
    assert has_onsets({"pages": [], "empty": man(new)["pages"]})
