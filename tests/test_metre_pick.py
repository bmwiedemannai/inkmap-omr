"""+mpick: the length a bar must have, the pick among M's readings, and what the vote does with it."""
import math
from fractions import Fraction as F

import pytest
import torch

from inkmap_omr import metre_pick as P, reader_job as J, reader_tokens as T, reader_vote as V


def note(dur, step="G", voice="1", rest=False):
    return {"dur": str(dur), "step": step, "octave": 4, "alter": 0, "voice": voice, "rest": rest}


def man(**parts):
    """parts: P1=[length, ...] per bar; None = a bar of rest of 4"""
    bars = [{"id": f"{p}/s1/b{n}", "notes": [note(4, rest=True)] if q is None else [note(q)]}
            for p, qs in parts.items() for n, q in enumerate(qs, 1)]
    return {"pages": [{"image": "a.png", "bars": bars}]}


def lens(**parts):
    return P.bar_lengths(man(**parts), J.homr_bar)


def test_length_from_the_system():
    out = lens(P1=[4, 3, 4, 4], P2=[4, 4, 4, 2], P3=[4, 4, 4, 2])
    assert out["P1/s1/b2"] == (F(4), "system")
    assert out["P1/s1/b1"] == (F(4), "system")              # a first bar the other staves confirm
    assert out["P1/s1/b4"] == (None, "system_differs")      # a split or last bar: the others are short


def test_length_from_the_neighbours():
    out = lens(P1=[4] * 9 + [3] + [4] * 9)
    assert out["P1/s1/b10"] == (F(4), "neighbours")
    assert out["P1/s1/b9"] == (None, "neighbours_differ")
    assert out["P1/s1/b1"] == out["P1/s1/b19"] == (None, "end_bar")
    # a bar of rest beside it says nothing about the length
    assert lens(P1=[4] * 9 + [None, 1, None] + [4] * 9)["P1/s1/b11"] == (None, "neighbours_differ")
    # more bars of rest than notes, of another length: two answers
    assert lens(P1=[3] * 4 + [None] * 6)["P1/s1/b2"] == (None, "usual_differs")
    # a change of metre: no usual length without other staves
    assert lens(P1=[4] * 5 + [3] * 5 + [4])["P1/s1/b5"] == (None, "no_usual_length")


def test_pickup_and_rests_give_no_length():
    out = lens(P1=[1, 4, 4, 4], P2=[1, 4, 4, 4], P3=[None] * 4)
    assert out["P1/s1/b1"] == (None, "system_differs")
    assert out["P3/s1/b2"] == (None, "no_notes")


TWO = "v1 p6 d4 v2 p2 d2 v1 p5 d4"                 # both voices one half long


def test_choose():
    got = P.choose([("p2 d2".split(), -0.1, 0.9), ("p2 d2 . p3 d4".split(), -1.0, 0.4),
                    ("p2 d2 . p3 d4 ~".split(), -1.2, 0.3), ("p2 d2 p3 d4 r d4".split(), -2.0, 0.2)], F(4))
    assert got["toks"] == "p2 d2 . p3 d4" and got["full"] == 3
    assert got["cost"] == 0.9 and got["margin"] == 1.0      # the tie alone is no other reading
    assert got["conf"] == 0.4 and got["tie_margin"] == 0.2
    assert P.choose([("p2 d2".split(), -0.1, 0.9)], F(4)) is None


def test_every_voice_fills():
    assert P.fills(P.events(TWO.split()), F(2))
    assert not P.fills(P.events("v1 p6 d4 v2 p2 d2".split()), F(2))
    assert P.fills(P.events(["r", "d1"]), F(3))             # a full-bar rest
    assert P.events([]) is None


def test_beam_is_the_model_s_best_and_repeatable():
    from inkmap_omr.reader_model import Reader
    torch.manual_seed(3)
    m = Reader(cin=1, d=24, enc=1, dec=2, heads=2, ff=32, max_len=64, stem=8).eval()
    with torch.no_grad():
        mem, mask = m.encode(torch.rand(1, 1, 128, 64), torch.tensor([64]))
        ids = [T.TOK["ctx:?"], T.TOK["p2"], T.TOK["d4"], T.TOK["|"], T.TOK["p3"], T.TOK["d4"], T.TOK["|"]]
        r = {"mem": mem, "mmask": mask, "ids": ids}
        a, b = P.BarBeam(m, r).readings(4, beam=400), P.BarBeam(m, r)
        b.readings(1, beam=400)
        assert a == b.readings(4, beam=400)                   # the order of the bars does not matter
        toks, lp, low = a[0]
        full = ids[:4] + [T.TOK[t] for t in toks]
        assert 0 < low <= 1 and [x[1] for x in a] == sorted((x[1] for x in a), reverse=True)
        want = 0.0
        y = m.emb(torch.tensor([[T.BOS] + full])) * math.sqrt(m.d) + m.pos(torch.arange(len(full) + 1))[None]
        causal = torch.ones(len(full) + 1, len(full) + 1, dtype=torch.bool).tril()
        for layer in m.dec:
            k, v = layer.cross.kv(mem)
            y = layer(y, causal, k, v, mask)
        p = torch.log_softmax(m.out(m.dec_norm(y))[0], -1)
        for j, t in enumerate(full[4:], 4):
            want += float(p[j, t])
        end = max(float(p[len(full), T.TOK["|"]]), float(p[len(full), T.EOS]))
        assert abs(want + end - lp) < 1e-3


# --- the vote

GOOD, BAD = "0:67/4", "0:67/3"
RULE = "r6c+fill"


def ops(m9, v4=GOOD, graph="0:60/4", homr=GOOD, pick=None):
    out = {"homr": {}}
    for name, w in (("m9", m9), ("v4", v4), ("graph", graph)):
        out[name] = {"reading": w, "reading_t": w, "conf": 0.9, "homr": w == homr, "homr_t": w == homr,
                     "ctx": "treble/0", "fill_ok": w.endswith("/4")}
    if pick:
        out["m9"]["mpick"] = dict({"state": "pick", "reading": pick, "reading_t": pick, "agrees": pick == homr,
                                   "homr_t": pick == homr, "homr_len": homr.endswith("/4"),
                                   "homr_full": homr.endswith("/4"),
                                   "margin": 2.0, "tie_margin": None, "cost": 1.0, "conf": 0.5}, q="4", by="system")
    return out


def run(rule, o, fill=False):
    return V.decide_bar(V.parse_rule(rule), o, {"fill": fill, "heads": None, "ledger": False}, {})


def test_pick_is_m9s_word():
    o = ops(BAD, pick=GOOD)
    assert not run(RULE, o)["accepted"]
    d = run(RULE + "+mpick", o)
    assert d["accepted"] and d["mpick"] == "used" and d["conf"] == 0.5
    assert o == ops(BAD, pick=GOOD)                         # the stored opinions stay as they are


def test_off_without_the_flag():
    assert run(RULE, ops(BAD, pick=GOOD)) == run(RULE, ops(BAD))


def test_fill_veto_is_not_lost():
    # homr and M9 share a short bar; the pick reads another one: the veto of homr's bar stays
    o = ops(BAD, v4=BAD, graph=BAD, homr=BAD, pick=GOOD)
    assert run(RULE + "+mpick", o)["reason"] == "fill_bad"


def test_same_short_bar_with_a_rest_is_no_witness():
    # all readers lost a dot: homr, M9, v4 and graph read a half in 3/4 ... and the pick fills it up with a rest
    o = ops(BAD, v4=BAD, graph=BAD, homr=BAD, pick=BAD)
    assert o["m9"]["mpick"]["agrees"] and not o["m9"]["mpick"]["homr_len"]
    d = run(RULE + "+mpick", o)
    assert not d["accepted"] and d["reason"] == "fill_bad" and "mpick" not in d


def test_one_short_voice():
    # a dot lost in one of two voices: homr's bar is as long as its longest voice
    two = [dict(note(2, "D"), onset="0"), dict(note(3, "G", "2"), onset="0")]
    assert J.homr_bar(two)[1] == 3 and not J.voices_end(two, F(3))
    assert J.voices_end([dict(note(3), onset="0"), two[1]], F(3))
    o = ops(BAD, v4=BAD, graph=BAD, homr=BAD, pick=BAD)
    o["m9"]["mpick"].update(homr_len=True)
    assert run(RULE + "+mpick", o)["reason"] == "fill_bad"


def test_short_voice_gets_no_second_witness():
    # v4 has homr's bar with one short voice, M9 read another short bar and its pick is homr's bar with a rest
    o = ops(BAD, v4=GOOD, graph="0:60/4", homr=GOOD, pick=GOOD)
    assert run(RULE + "+mpick", o)["accepted"]
    o["m9"]["mpick"]["homr_full"] = False
    assert not run(RULE + "+mpick", o)["accepted"]


def test_old_picks_are_refused():
    o = ops(BAD, pick=GOOD)
    del o["m9"]["mpick"]["homr_len"]
    with pytest.raises(ValueError):
        run(RULE + "+mpick", o)


def test_rest_pick_needs_a_margin():
    o = ops(BAD, v4="R", graph="R", homr="R", pick="R")
    o["m9"]["mpick"].update(homr_len=True, homr_full=True, margin=None)
    assert "mpick" not in run(RULE + "+mpick", o)
    o["m9"]["mpick"]["margin"] = 1.0
    assert run(RULE + "+mpick", o)["mpick"] == "used"


def test_a_guessed_tie_is_no_witness():
    for margin, want in ((0.01, None), (1.0, True), (None, True)):
        o = ops(BAD, pick=GOOD)
        o["m9"]["mpick"]["tie_margin"] = margin
        assert V.picked(o["m9"])[0]["homr_t"] is want
    o = ops(GOOD, pick=GOOD)                                # M9's own objection to homr's ties stays
    o["m9"].update(homr_t=False)
    o["m9"]["mpick"].update(tie_margin=0.01, homr_tc=True)
    new = V.picked(o["m9"])[0]
    assert new["homr_t"] is False and "homr_tc" not in new


def test_unsure_pick(monkeypatch):
    monkeypatch.setattr(V, "MPICK_MARGIN", 3.0)
    o = ops(BAD, pick=GOOD)
    assert "mpick" not in run(RULE + "+mpick", o)


def test_no_length_no_change():
    o = ops(BAD)
    o["m9"]["mpick"] = {"state": "no_length:end_bar"}
    assert "mpick" not in run(RULE + "+mpick", o)


def test_rule_words():
    with pytest.raises(ValueError):
        V.parse_rule("r6c+mv+mpick")
    with pytest.raises(ValueError):
        V.parse_rule("m9,v4+mpick")
    out = {"bars": {"b": {}}, "checks_run": []}
    with pytest.raises(ValueError):
        V.check_data(V.parse_rule("r6c+mpick"), out)
