"""Head reader, round 4: two voices on one staff (labels, targets, assembly)."""
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inkmap_omr import headread as H  # noqa: E402
from inkmap_omr import reader_tokens as T  # noqa: E402
from test_headread import onehot, strip  # noqa: E402

VAL = {v: i for i, v in enumerate(H.VAL_LIST)}


def heads_of(objs):
    """{(x, staff position): candidate index} of the head candidates."""
    return {(int(round(o["x"])), int(round(H.pos_of_y(o["y"])))): i
            for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD}


def probs(objs, notes, rests=(), pairs=()):
    """per-candidate probabilities: notes {(x, pos): (value, voice class)}, rests {x: (value,
    voice class)}, pairs [((x, pos), (x, pos))]; every other candidate is false."""
    n = len(objs)
    hx = heads_of(objs)
    kind = [onehot(5, 0)] * n
    val = [onehot(8, 3)] * n
    vce = [onehot(4, 0)] * n
    for key, (v, c) in notes.items():
        kind[hx[key]], val[hx[key]], vce[hx[key]] = onehot(5, 1), onehot(8, VAL[v]), onehot(4, c)
    for i, o in enumerate(objs):
        if o["typ"] == H.TYP_REST and int(round(o["x"])) in dict(rests):
            v, c = dict(rests)[int(round(o["x"]))]
            kind[i], val[i], vce[i] = onehot(5, 3), onehot(8, VAL[v]), onehot(4, c)
    pr = {"kind": np.stack(kind), "dpos": np.stack([onehot(5, 2)] * n),
          "acc": np.stack([onehot(6, 0)] * n), "val": np.stack(val),
          "dots": np.stack([onehot(3, 0)] * n), "tup": np.stack([onehot(2, 0)] * n),
          "tie": np.stack([onehot(2, 0)] * n), "ferm": np.stack([onehot(2, 0)] * n),
          "pair": np.zeros((n, n)), "vce": np.stack(vce)}
    for a, b in pairs:
        pr["pair"][hx[a], hx[b]] = pr["pair"][hx[b], hx[a]] = 0.99
    return pr


def test_voice_cols_and_chain():
    ev = T.parse("<bos> v1 r d4 v2 p2 d2 v1 p6 d8 v1 p7 d8 p3 + p5 d2 |".split())[3][0]
    cols = H.voice_cols(ev)
    assert [(str(o), c) for o, c in cols] == [("0", [0, 1]), ("1", [2]), ("3/2", [3]), ("2", [4])]
    nxt, first = H.chain_next(ev)
    assert nxt == [[2], [4], [3], [4], []] and first == {1: 0, 2: 1}
    one = T.parse("<bos> p2 d4 r d4 p3 d2 |".split())[3][0]
    assert H.chain_next(one) == ([[1], [2], []], {1: 0, 2: 0})


def test_two_voice_bar_gets_targets_per_voice():
    # upper voice: two quarters p6, p7; lower voice: a half p2 under the first
    m = strip(heads=[(60, 6), (140, 7)], hollow=[(60, 2)], bars=[300])
    toks = [["v1", "p6", "d4", "v2", "p2", "d2", "v1", "p7", "d4", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    hx = heads_of(objs)
    t = {k: tg[i] for k, i in hx.items()}
    assert st["bars_aligned"] == 1 and st["voice_bars_aligned"] == 1, dict(st)
    assert [t[k]["vce"] for k in ((60, 6), (60, 2), (140, 7))] == [1, 2, 1]
    assert [t[k]["val"] for k in ((60, 6), (60, 2), (140, 7))] == [VAL[4], VAL[2], VAL[4]]
    assert len({t[k]["ev"] for k in t}) == 3 and all(t[k]["ev2"] == -1 for k in t)
    assert all(t[k]["kind"] == 1 and t[k]["tie"] == 0 and t[k]["acc"] == 0 for k in t)
    # the same bar without the voices' bars (round 3): left out
    H.VOICES = False
    try:
        st0 = H.label_staff(m, toks, [True])[3]
    finally:
        H.VOICES = True
    assert st0["bars_aligned"] == 0 and st0["bars_out_voices"] == 1, dict(st0)


def test_one_voice_bar_has_class_0():
    m = strip(heads=[(60, 2), (140, 4)], rests=[220], bars=[300])
    objs, cuts, tg, st = H.label_staff(m, [["p2", "d4", "p4", "d4", "r", "d2", "|"]], [True])
    got = [t["vce"] for t, o in zip(tg, objs) if o["typ"] != H.TYP_BAR and t is not None]
    assert got == [0, 0, 0] and st["voice_bars_aligned"] == 0


def test_unison_one_shared_head_or_two_side_by_side():
    # equal values: one head with two stems belongs to both events
    m = strip(heads=[(60, 4), (140, 5), (140, 1)], bars=[300])
    toks = [["v1", "p4", "d4", "v2", "p4", "d4", "v1", "p5", "d4", "v2", "p1", "d4", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    hx = heads_of(objs)
    sh = tg[hx[(60, 4)]]
    assert sh["vce"] == H.VCE_SHARED and sh["ev"] == 0 and sh["ev2"] == 1, sh
    assert st["voice_shared_heads"] == 1
    # unlike values: two heads side by side; the hollow candidate is the half note's
    m = strip(heads=[(56, 4)], hollow=[(70, 4)], rests=[140], bars=[300])
    toks = [["v1", "p4", "d4", "v2", "p4", "d2", "v1", "r", "d4", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    hx = heads_of(objs)
    assert st["bars_aligned"] == 1, dict(st)
    assert (tg[hx[(56, 4)]]["vce"], tg[hx[(56, 4)]]["val"]) == (1, VAL[4])
    assert (tg[hx[(70, 4)]]["vce"], tg[hx[(70, 4)]]["val"]) == (2, VAL[2])
    # ... and the other way round on the page
    m = strip(heads=[(70, 4)], hollow=[(56, 4)], rests=[140], bars=[300])
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    hx = heads_of(objs)
    assert (tg[hx[(70, 4)]]["vce"], tg[hx[(70, 4)]]["val"]) == (1, VAL[4])
    assert (tg[hx[(56, 4)]]["vce"], tg[hx[(56, 4)]]["val"]) == (2, VAL[2])
    # two filled heads of unlike values (quarter and eighth): which is which is not known, so
    # the two heads get no voice, value, stem and tie target (kind and position only)
    m = strip(heads=[(56, 4), (70, 4), (140, 6)], bars=[300])
    toks = [["v1", "p4", "d8", "v2", "p4", "d4", "v1", "p6", "d8", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    hx = heads_of(objs)
    assert st["bars_aligned"] == 1 and st["voice_unison_heads_unknown"] == 2, dict(st)
    for k in ((56, 4), (70, 4)):
        t = tg[hx[k]]
        assert (t["kind"], t["vce"], t["val"], t["ev"], t["tiej"]) == (1, -1, -1, -1, -1), t
        assert t["dpos"] == H.DPOS
    assert tg[hx[(140, 6)]]["vce"] == 1


def test_rest_of_one_voice_and_tie_partner_in_the_voice():
    # upper: rest, then p6 tied to p6; lower: p0 quarter x 3 -- the tie's partner is the next head
    # of the upper voice, not the lower voice's head between them
    m = strip(heads=[(64, 0), (140, 6), (140, 0), (220, 6), (220, 0)], rests=[60], bars=[300])
    toks = [["v1", "r", "d4", "v2", "p0", "d4", "v1", "p6", "d4", "~", "v2", "p0", "d4",
             "v1", "p6", "d4", "v2", "p0", "d4", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    hx = heads_of(objs)
    assert st["bars_aligned"] == 1, dict(st)
    rest = [t for t, o in zip(tg, objs) if o["typ"] == H.TYP_REST][0]
    assert rest["kind"] == 3 and rest["vce"] == 1 and rest["val"] == VAL[4]
    assert tg[hx[(140, 6)]]["tiej"] == hx[(220, 6)] and tg[hx[(140, 6)]]["tie"] == 1
    assert tg[hx[(140, 0)]]["tiej"] == H.TIE_NONE and tg[hx[(220, 6)]]["tiej"] == H.TIE_NONE
    rec = H.staff_record(["t", "", "s", 0], objs, cuts, tg, 600)
    assert rec["tgv"] == 2 and len(rec["tg"][hx[(140, 6)]]) == len(H.TG_FIELDS)


def test_assemble_two_voices_with_their_own_rhythms():
    m = strip(heads=[(60, 6), (140, 7)], hollow=[(60, 2)], bars=[300])
    objs, cuts = H.propose(m)
    pr = probs(objs, {(60, 6): (4, 1), (60, 2): (2, 2), (140, 7): (4, 1)})
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(2))
    assert bars[0]["toks"] == ["v1", "p6", "d4", "v2", "p2", "d2", "v1", "p7", "d4", "|"], bars[0]
    assert bars[0]["open"] is None and bars[0]["conf"] > 0.9
    ev = T.parse(["<bos>"] + bars[0]["toks"])[3]
    got = {(m_[0], m_[1], m_[2]) for m_ in T.to_voices(ev, "treble", 0)[0][0]}
    assert got == {("0", 74, "1"), ("0", 67, "2"), ("1", 76, "1")}, got
    # the metre says three quarters: open
    assert H.assemble(objs, cuts, pr, bar_q=Fraction(3))[0]["open"] == "fill"
    # the lower voice a quarter: the voices do not fill the bar alike, with or without a metre
    pr = probs(objs, {(60, 6): (4, 1), (60, 2): (4, 2), (140, 7): (4, 1)})
    assert H.assemble(objs, cuts, pr)[0]["open"] == "voice_fill"
    assert H.assemble(objs, cuts, pr, bar_q=Fraction(2))[0]["open"] == "voice_fill"
    # round 3's assembly on the same decisions: three notes in a row
    b3 = H.assemble(objs, cuts, pr, bar_q=Fraction(2), voices="off")
    assert b3[0]["toks"] == ["p2", "d4", "p6", "d4", "p7", "d4", "|"] and b3[0]["open"] == "fill"


def test_assemble_shared_head_rest_and_chord_per_voice():
    # x 60: one head of both voices (unison); x 140: upper p5 + p7 on one stem, lower p1;
    # x 220: upper rest, lower p1
    m = strip(heads=[(60, 4), (140, 5), (140, 7), (140, 1), (224, 1)], rests=[220], bars=[300])
    objs, cuts = H.propose(m)
    pr = probs(objs, {(60, 4): (4, 3), (140, 5): (4, 1), (140, 7): (4, 1), (140, 1): (4, 2),
                      (224, 1): (4, 2)}, rests={220: (4, 1)}, pairs=[((140, 5), (140, 7))])
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(3))
    assert bars[0]["toks"] == ["v1", "p4", "d4", "v2", "p4", "d4", "v1", "p5", "+", "p7", "d4",
                               "v2", "p1", "d4", "v1", "r", "d4", "v2", "p1", "d4", "|"], bars[0]
    assert bars[0]["open"] is None


def test_shared_head_accidental_is_written_once():
    m = strip(heads=[(60, 4), (140, 5), (140, 1)], bars=[300])
    objs, cuts = H.propose(m)
    pr = probs(objs, {(60, 4): (4, 3), (140, 5): (4, 1), (140, 1): (4, 2)})
    pr["acc"][heads_of(objs)[(60, 4)]] = onehot(6, 1)
    bars = H.assemble(objs, cuts, pr, bar_q=Fraction(2))
    assert bars[0]["toks"] == ["v1", "acc:#", "p4", "d4", "v2", "p4", "d4", "v1", "p5", "d4",
                               "v2", "p1", "d4", "|"], bars[0]
    ev = T.parse(["<bos>"] + bars[0]["toks"])[3]
    assert [m_[1] for m_ in T.to_voices(ev, "treble", 0)[0][0]][:2] == [72, 72]      # both B sharp


def test_assemble_onsets_against_the_x_order():
    # upper: two eighths at x 60 and 100; the lower voice's quarter stands under the second
    m = strip(heads=[(60, 6), (100, 7), (100, 1)], bars=[300])
    objs, cuts = H.propose(m)
    pr = probs(objs, {(60, 6): (8, 1), (100, 7): (8, 1), (100, 1): (4, 2)})
    assert H.assemble(objs, cuts, pr, bar_q=Fraction(1))[0]["open"] == "voice_order"
    # an event of both voices where the voices stand apart
    m = strip(heads=[(60, 6), (60, 1), (140, 4)], bars=[300])
    objs, cuts = H.propose(m)
    pr = probs(objs, {(60, 6): (4, 1), (60, 1): (8, 2), (140, 4): (4, 0)})
    assert "voice_sync" in H.assemble(objs, cuts, pr)[0]["open"]


def test_one_voice_bars_assemble_as_before():
    # a model with the voice class that says 0 everywhere gives round 3's bars, value for value
    m = strip(heads=[(60, 2), (78, 6), (140, 4), (360, 4)], rests=[180], bars=[300, 500])
    objs, cuts = H.propose(m)
    pr = probs(objs, {(60, 2): (4, 0), (78, 6): (4, 0), (140, 4): (4, 0), (360, 4): (1, 0)},
               rests={180: (4, 0)}, pairs=[((60, 2), (78, 6))])
    old = {k: v for k, v in pr.items() if k != "vce"}
    for q in (None, Fraction(3), Fraction(4)):
        assert H.assemble(objs, cuts, pr, bar_q=q) == H.assemble(objs, cuts, old, bar_q=q)
    assert H.assemble(objs, cuts, pr)[0]["toks"] == ["p2", "+", "p6", "d4", "p4", "d4", "r", "d4", "|"]


def test_model_voice_output_and_old_records(tmp_path):
    import random

    import torch

    from inkmap_omr import headread_model as HM
    m = strip(heads=[(60, 6), (140, 7)], hollow=[(60, 2)], bars=[300], width=480)
    toks = [["v1", "p6", "d4", "v2", "p2", "d2", "v1", "p7", "d4", "|"]]
    objs, cuts, tg, st = H.label_staff(m, toks, [True])
    np.savez(tmp_path / "s.npz", m0=m, g0=np.full((128, 480), 255, np.uint8))
    rec = H.staff_record(["t", "", "s", 0], objs, cuts, tg, 480, {"strip": "s.npz", "set": "t"})
    it = HM.make_item(rec, str(tmp_path), random.Random(0), train=False)
    hi = [i for i, o in enumerate(objs) if o["typ"] == H.TYP_HEAD]
    assert sorted(int(x) for x in it[4][hi, 11]) == [1, 1, 2]
    # a record written before round 4: its notes and rests are of class 0
    old = dict(rec, tg=[None if t is None else t[:11] for t in rec["tg"]])
    del old["tgv"]
    it0 = HM.make_item(old, str(tmp_path), random.Random(0), train=False)
    assert [int(x) for x in it0[4][hi, 11]] == [0, 0, 0]
    torch.manual_seed(0)
    x, ox, oy, og, om, t, nx = HM.collate([it])
    net = HM.HeadReader(layers=1, kinds=6, tiep=True, voices=True)
    out = net(x, ox, oy, og, om, nx)
    assert out["vce"].shape[-1] == 4 and "vce" in HM.losses(out, t, ox, om)
    assert net.cfg["voices"] is True
    # a model without the output (round 3) keeps its losses
    net3 = HM.HeadReader(layers=1, kinds=6, tiep=True)
    assert "vce" not in HM.losses(net3(x, ox, oy, og, om, nx), t, ox, om) and "voices" not in net3.cfg
