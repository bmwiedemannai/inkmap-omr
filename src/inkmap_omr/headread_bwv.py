#!/usr/bin/env python3
"""BWV 248 held-out (bga, sibley; movements 1/5/12/23): the head reader next to M9 and homr
(20 Dec 2026).  Two reader_job runs over the risk-reader bwv_gate manifests: M9 alone
(--confirm none) and the head reader (--headread: M9's clef/key/time, the head reader's bars).
Truth, homr's reading and homr_right per bar come from the offline v3 rows
(reader_rows_v3_bwvscan.json), as in bwv_score.py, and a reading is right when it equals the truth
up to one octave shift of the bar (bwv_score.same).

Per bar with a truth: M9 right, head reader right (answered = not open: hr_open empty and conf
>= --conf-min), agreement between any two of homr / M9 / head reader (bwv_score.same), and the
3-way vote.

usage: headread_bwv.py --m9 DIR --new DIR --rows ROWS.json --merged-root W --editions DIR --out OUT.json
"""
import argparse
import collections
import json
import os
import sys
from fractions import Fraction


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--m9", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--merged-root", required=True,
                    help="W with W/merged/<v>.json (mvt 1) and W/mvt/<m>/merged/<v>.json")
    ap.add_argument("--editions", required=True, help="directory of editions.py (fmt_to_events)")
    ap.add_argument("--prod", default=None,
                    help="a production reader_job run (M9 confirmed by v4, head and ledger checks): its "
                    "'agrees' is the production decision; counted: production-agreed bars the head reader "
                    "confirms (agrees with M9) and their wrong ones")
    ap.add_argument("--conf-min", type=float, default=0.0)
    ap.add_argument("--overrides", default=None,
                    help="labelfix overrides.jsonl (round 2, part A): corrected truths")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()
    sys.path.insert(0, a.editions)
    from editions import fmt_to_events

    def ev_truth(t):
        if t is None:
            return None
        if t == "R":
            return frozenset()
        return frozenset((Fraction(o), p, Fraction(du)) for o, p, du, _t in fmt_to_events(t)
                         if p is not None)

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
        if t is None or r is None or len(r) != len(t) or not r:
            return False
        for k in (-24, -12, 12, 24):
            if frozenset((o, p + k, du) for o, p, du in r) == t:
                return True
        return False

    rows = json.load(open(a.rows))
    ov = None
    if a.overrides:
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.overrides)))
        from apply_overrides import Overrides
        ov = Overrides(a.overrides)
        rows = ov.bwv_rows(rows)
    off = {(r["source"], r["movement"], r["part"], r["bar"]): r for r in rows}
    st = collections.Counter()
    per = collections.defaultdict(collections.Counter)
    calib = []
    dump = open(a.dump, "w") if a.dump else None
    for mvt in (1, 5, 12, 23):
        mdir = a.merged_root if mvt == 1 else os.path.join(a.merged_root, "mvt", str(mvt))
        for src in ("bga", "sibley"):
            for v in "SATB":
                b = f"m{mvt}-{src}-{v}.reader.json"
                fm, fn = os.path.join(a.m9, b), os.path.join(a.new, b)
                if not os.path.exists(fm):
                    continue
                m9 = json.load(open(fm))["bars"]
                prod = {}
                if a.prod and os.path.exists(os.path.join(a.prod, b)):
                    prod = json.load(open(os.path.join(a.prod, b)))["bars"]
                new = json.load(open(fn))["bars"] if os.path.exists(fn) else {}
                maps = json.load(open(os.path.join(mdir, "merged", f"{v}.json")))["maps"].get(
                    f"{src}-homr-{v}", [])
                back = {i: k + 1 for k, i in enumerate(maps) if i is not None}
                for key in sorted(set(m9) | set(new)):
                    bar = back.get(int(key.rsplit("/b", 1)[1]) - 1)
                    o = off.get((f"bwv248/{src}", mvt, v, bar)) if bar else None
                    if o is None or o.get("truth") is None or o["homr_right"] is None:
                        continue
                    t = ev_truth(o["truth"])
                    h = ev_truth(o["homr"]) if o.get("homr") is not None else None
                    hr = bool(o["homr_right"])
                    xm, xn = m9.get(key), new.get(key)
                    rm = ev_read(xm["reading"]) if xm else None
                    rn = ev_read(xn["reading"]) if xn else None
                    op = None
                    if xn is not None:
                        op = xn.get("hr_open") or ("conf" if xn["conf"] < a.conf_min else None)
                    ans = xn is not None and not op
                    m_ok = rm is not None and same(rm, t)
                    n_ok = ans and same(rn, t)
                    for c in (per[src], st):
                        c["bars"] += 1
                        c["homr_right"] += hr
                        c["m9_has"] += xm is not None
                        c["m9_right"] += m_ok
                        c["new_has"] += xn is not None
                        c["new_open"] += xn is not None and bool(op)
                        c["new_answered"] += ans
                        c["new_right"] += n_ok
                        c["new_right_forced"] += xn is not None and same(rn, t)
                    if xn is not None and op:
                        st["new_open_" + op.split(",")[0]] += 1
                    if ans:
                        calib.append((xn["conf"], n_ok))
                    hm = xm is not None and h is not None and same(rm, h)
                    hn = ans and h is not None and same(rn, h)
                    mn = ans and xm is not None and same(rn, rm)
                    state = "nobar" if xn is None else ("open" if op else ("agree" if mn else "disagree"))
                    if xm is not None:
                        st[f"x_{state}_m9{'right' if m_ok else 'wrong'}"] += 1
                    st["h_agree_m9"] += hm
                    st["h_agree_m9_wrong"] += hm and not m_ok
                    st["h_agree_new"] += hn
                    st["h_agree_new_wrong"] += hn and not n_ok
                    if hm:
                        st[f"h2_{state}_m9{'right' if m_ok else 'wrong'}"] += 1
                    if hm and mn:
                        st["vote3_agree"] += 1
                        st["vote3_agree_wrong"] += not m_ok
                    xp = prod.get(key)
                    if xp is not None:
                        # production: agrees = homr and M9 (confirmed by v4, checks) agree; its
                        # reading is M9's; right/wrong as homr_right (the agreed reading is homr's)
                        st["prod_bars"] += 1
                        st["prod_agreed"] += bool(xp["agrees"])
                        st["prod_agreed_wrong"] += bool(xp["agrees"]) and not hr
                        st["prod_homr_wrong"] += not hr
                        st["prod_homr_wrong_marked"] += not hr and not xp["agrees"]
                        if xp["agrees"]:
                            st[f"prod_{state}_{'right' if hr else 'wrong'}"] += 1
                        pn = bool(xp["agrees"]) and mn
                        st["prod_new_agreed"] += pn
                        st["prod_new_agreed_wrong"] += pn and not hr
                    if dump:
                        dump.write(json.dumps({"mvt": mvt, "src": src, "v": v, "key": key, "bar": bar,
                                               "truth": o["truth"], "homr": o.get("homr"),
                                               "homr_right": hr,
                                               "m9": xm["reading"] if xm else None, "m9_right": m_ok,
                                               "new": xn["reading"] if xn else None,
                                               "new_right": n_ok, "open": op,
                                               "conf": xn["conf"] if xn else None,
                                               "state": state}) + "\n")
    if dump:
        dump.close()
    pct = lambda x, y: round(100 * x / y, 2) if y else None
    from .headread_score import ece
    s = st
    m9w = sum(s[f"x_{k}_m9wrong"] for k in ("agree", "disagree", "open", "nobar"))
    m9r = sum(s[f"x_{k}_m9right"] for k in ("agree", "disagree", "open", "nobar"))
    e, tab = ece(calib)
    out = {"counts": dict(sorted(st.items())), "per_src": {k: dict(v) for k, v in per.items()},
           "standalone": {"m9_right": [s["m9_right"], s["m9_has"]],
                          "new_right_forced": [s["new_right_forced"], s["new_has"]],
                          "new_answered": [s["new_answered"], s["bars"]],
                          "new_right_answered": [s["new_right"], s["new_answered"],
                                                 pct(s["new_right"], s["new_answered"])],
                          "homr_right": [s["homr_right"], s["bars"]]},
           "extra_signal": {"m9_wrong": m9w, "m9_right": m9r,
                            "agreed": s["x_agree_m9right"] + s["x_agree_m9wrong"],
                            "wrong_among_agreed": s["x_agree_m9wrong"],
                            "caught": m9w - s["x_agree_m9wrong"],
                            "caught_disagree": s["x_disagree_m9wrong"], "caught_open": s["x_open_m9wrong"],
                            "caught_nobar": s["x_nobar_m9wrong"],
                            "false_alarm": m9r - s["x_agree_m9right"],
                            "false_alarm_disagree": s["x_disagree_m9right"],
                            "false_alarm_open": s["x_open_m9right"], "false_alarm_nobar": s["x_nobar_m9right"]},
           "homr": {"homr_m9_agreed": s["h_agree_m9"], "homr_m9_agreed_wrong": s["h_agree_m9_wrong"],
                    "homr_new_agreed": s["h_agree_new"], "homr_new_agreed_wrong": s["h_agree_new_wrong"],
                    "vote3_agreed": s["vote3_agree"], "vote3_agreed_wrong": s["vote3_agree_wrong"],
                    "homr_m9_agreed_by_new_state": {k[3:]: v for k, v in sorted(s.items())
                                                    if k.startswith("h2_")}},
           "calibration": {"ece": e, "bins": tab, "n": len(calib)}, "conf_min": a.conf_min}
    if a.prod:
        out["production"] = {k: s[k] for k in sorted(s) if k.startswith("prod_")}
    if ov is not None:
        out["overrides"] = {"file": a.overrides, "applied": dict(sorted(ov.applied.items()))}
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k not in ("counts", "per_src")}, indent=1,
                     sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
