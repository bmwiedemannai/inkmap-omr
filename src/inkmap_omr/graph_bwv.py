#!/usr/bin/env python3
"""Learned notation graph on the BWV 248 held-out gate (bga + sibley, movements 1/5/12/23, SATB),
next to M9 and homr.  Same truth and bar mapping as work/reader-v4/tools/bwv_score.py: the
offline v3 rows (reader_rows_v3_bwvscan.json: truth per edition, homr_right), the merged maps
from homr's bar numbers to the corpus bars; a reading is right when it equals the truth up to
one whole-octave shift of the bar.

Inputs: two reader_job output directories (m<mvt>-<src>-<voice>.reader.json): the graph reader
(reader_job --model graph:PATH --confirm none) and M9 as read in production (confirmed by v4,
head / ledger checks, repairs).  Per bar with a truth:
  graph standalone   answered (has a reading, not open), right among answered
  vs M9              agreed (same reading), wrong among agreed; M9 wrong: caught / no answer;
                     M9 right: false alarms / no answer
  vs homr            graph agrees with homr (reader_job "agrees"): wrong among agreed (homr
                     wrong); M9 production agreed for comparison
  3-way              homr = M9 = graph: count, wrong; M9 production agreed AND graph agrees
                     with homr: count, wrong (the graph as an extra confirmer)
Usage: graph_bwv.py --work W --graph DIR --m9 DIR --out OUT.json [--overrides labelfix/apply_overrides.py]
(--overrides: agent A's corrected truth, Overrides().bwv_rows on the v3 rows; homr_right redone)
"""
import argparse
import collections
import json
import os
import sys
from fractions import Fraction

from .baralign import fmt_to_events


def ev_truth(t):
    if t is None:
        return None
    if t == "R":
        return frozenset()
    return frozenset((Fraction(o), p, Fraction(du)) for o, p, du, _t in fmt_to_events(t) if p is not None)


def ev_read(s):
    out = set()
    for tok in (s or "").split():
        if tok == "R":
            continue
        on, rest = tok.split(":")
        p, du = rest.split("/")
        out.add((Fraction(on), int(p), Fraction(du)))
    return frozenset(out)


def same(r, t):
    if r == t:
        return True
    if t is None or len(r) != len(t) or not r:
        return False
    for k in (-24, -12, 12, 24):
        if frozenset((o, p + k, du) for o, p, du in r) == t:
            return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", default="/home/tester/git/music/work")
    ap.add_argument("--graph", required=True)
    ap.add_argument("--m9", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides", default=None)
    a = ap.parse_args()
    W = a.work
    v3 = json.load(open(f"{W}/synth/e11c/model_v3/reader_rows_v3_bwvscan.json"))
    if a.overrides:
        from .graph_eval import load_overrides
        ov = load_overrides(a.overrides).Overrides()
        v3 = ov.bwv_rows(v3)
        print("overrides applied:", dict(ov.applied), file=sys.stderr)
    off = {(r["source"], r["movement"], r["part"], r["bar"]): r for r in v3}
    per = collections.defaultdict(collections.Counter)
    for mvt in (1, 5, 12, 23):
        mdir = W if mvt == 1 else f"{W}/mvt/{mvt}"
        for src in ("bga", "sibley"):
            for v in "SATB":
                b = f"m{mvt}-{src}-{v}.reader.json"
                fg, fm = os.path.join(a.graph, b), os.path.join(a.m9, b)
                if not os.path.exists(fm):
                    continue
                gb = json.load(open(fg))["bars"] if os.path.exists(fg) else {}
                mb = json.load(open(fm))["bars"]
                maps = json.load(open(f"{mdir}/merged/{v}.json"))["maps"].get(f"{src}-homr-{v}", [])
                back = {i: k + 1 for k, i in enumerate(maps) if i is not None}
                for key in sorted(set(mb) | set(gb)):
                    bar = back.get(int(key.rsplit("/b", 1)[1]) - 1)
                    o = off.get((f"bwv248/{src}", mvt, v, bar)) if bar else None
                    if o is None or o.get("truth") is None or o["homr_right"] is None:
                        continue
                    t = ev_truth(o["truth"])
                    g, m = gb.get(key), mb.get(key)
                    hr = bool(o["homr_right"])
                    g_ans = g is not None and not g.get("open")
                    g_ok = g_ans and same(ev_read(g["reading"]), t)
                    m_ok = m is not None and same(ev_read(m["reading"]), t)
                    m_raw_agree = m is not None and (m["agrees"] or m.get("why") is not None)
                    for c in (per[src], per["all"]):
                        c["bars"] += 1
                        c["homr_right"] += hr
                        c["graph_reading"] += g is not None
                        c["graph_answered"] += g_ans
                        c["graph_right"] += g_ok
                        if g is not None and g.get("open"):
                            c[f"graph_open_{g['open']}"] += 1
                        c["m9_reading"] += m is not None
                        c["m9_right"] += m_ok
                        c["m9_agreed"] += m is not None and m["agrees"]
                        c["m9_agreed_wrong"] += m is not None and m["agrees"] and not hr
                        if m is not None and g_ans:
                            c["both"] += 1
                            ag = same(ev_read(g["reading"]), ev_read(m["reading"]))
                            c["g_m9_agreed"] += ag
                            c["g_m9_agreed_wrong"] += ag and not m_ok
                            if not m_ok:
                                c["m9_wrong_caught" if not ag else "m9_wrong_missed"] += 1
                            else:
                                c["m9_right_false_alarm" if not ag else "m9_right_agreed"] += 1
                        elif m is not None:
                            c["m9_wrong_no_answer" if not m_ok else "m9_right_no_answer"] += 1
                        if g_ans:
                            c["g_homr_agreed"] += g["agrees"]
                            c["g_homr_agreed_wrong"] += g["agrees"] and not hr
                            c["homr_wrong_g_answered"] += not hr
                            c["homr_wrong_g_disagrees"] += (not hr) and not g["agrees"]
                            if m is not None:
                                three = g["agrees"] and m_raw_agree and \
                                    same(ev_read(g["reading"]), ev_read(m["reading"]))
                                c["three_agree"] += three
                                c["three_agree_wrong"] += three and not hr
                                conf2 = m["agrees"] and g["agrees"]
                                c["m9prod_and_graph_agree"] += conf2
                                c["m9prod_and_graph_agree_wrong"] += conf2 and not hr
                        c["homr_wrong"] += not hr
                        c["homr_wrong_m9_marked"] += (not hr) and m is not None and not m["agrees"]
    res = {k: dict(sorted(v.items())) for k, v in sorted(per.items())}
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    c = res.get("all", {})
    if c:
        print(f"bars {c['bars']}: graph answered {c.get('graph_answered', 0)}, right {c.get('graph_right', 0)}; "
              f"M9 right {c.get('m9_right', 0)}, M9 agreed {c.get('m9_agreed', 0)} wrong {c.get('m9_agreed_wrong', 0)}; "
              f"graph=M9 {c.get('g_m9_agreed', 0)} wrong {c.get('g_m9_agreed_wrong', 0)}; graph=homr "
              f"{c.get('g_homr_agreed', 0)} wrong {c.get('g_homr_agreed_wrong', 0)}; three {c.get('three_agree', 0)} "
              f"wrong {c.get('three_agree_wrong', 0)}; M9prod+graph {c.get('m9prod_and_graph_agree', 0)} wrong "
              f"{c.get('m9prod_and_graph_agree_wrong', 0)}")


if __name__ == "__main__":
    sys.exit(main())
