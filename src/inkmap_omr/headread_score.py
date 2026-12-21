#!/usr/bin/env python3
"""Head reader evaluation (20 Dec 2026): standalone and as an extra signal next to M9 (and homr).

Bars are the label rows' scored bars (forced, with a truth: reader_markeval.label_bars).  A
reading has a bar only where its staff has the label's bar count (as reader_markeval compares).
"right" = all right, marks-agnostic (reader_markeval.strip_marks + norm_bar: ties, fermatas,
accidentals, values count; articulations, dynamics, cue marks and grace notes do not); "notes
right" = the events (rest / heads / value / dots / triplet) equal.

The head reader's bar is OPEN when its staves file says so (fill, empty, position clash) or its
confidence is under --conf-min: an open bar is no answer, neither right nor wrong.

Extra signal: per bar M9 reads (its staff has the label's bar count), the head reader agrees
(answered, same marks-agnostic tokens), disagrees (answered, other tokens), is open, or has no
bar (its staff has another bar count).  "caught" = M9 wrong and the head reader does not agree;
"false alarm" = M9 right and the head reader does not agree.  With --homr (per bar homr's tokens
or its right/wrong), the 3-way vote: bars where homr, M9 and the head reader all agree.

Usage:
  headread_score.py --labels DIR[,DIR] --m9 M9.staves.jsonl --new HR.staves.jsonl --out OUT.json
                    [--pages-mod 4:1] [--conf-min 0.5] [--dump BARS.jsonl] [--homr HOMR.jsonl]
"""
import argparse
import json
import sys
from collections import Counter

from . import reader_markeval as ME
from . import reader_tokens as T
from .headread import page_index

ME.MARKS_AGNOSTIC = True


def norm(toks):
    return ME.norm_bar(ME.strip_marks(toks))


def notes_of(toks):
    ev = (T.parse(["<bos>"] + list(toks))[3] or [[]])[0]
    return [ME.ev_notes(e) for e in ev]


def pitch_set(toks, clef, key, bar_q=None):
    """a bar's tokens -> frozenset of (onset, midi, duration) of its notes (reader_job's bar:
    ties not compared, rests left out), or None when the clef cannot be written."""
    from fractions import Fraction
    if clef not in T.CLEF_BOTTOM:
        return None
    bars = T.parse(["<bos>"] + list(toks))[3]
    if not bars:
        return frozenset()
    mm, _t = T.to_measures(bars[:1], clef, key, bar_q=bar_q)
    return frozenset((Fraction(o), m, Fraction(d)) for o, m, d, *_x in mm[0] if m is not None)


class HomrNBA:
    """homr's reading of the NBA / NBA2 score per (src, mvt, part, bar): work/orch/<mvt>/norm/
    <src>-homr-<part>.json measures through the merged bar map (merged/<part>.json maps)."""

    def __init__(self, root):
        self.root = root
        self.memo = {}

    def bar(self, src, mvt, part, bar):
        import os
        from fractions import Fraction
        k = (src, mvt, part)
        if k not in self.memo:
            nf = os.path.join(self.root, str(mvt), "norm", f"{src}-homr-{part}.json")
            mf = os.path.join(self.root, str(mvt), "merged", f"{part}.json")
            if not (os.path.exists(nf) and os.path.exists(mf)):
                self.memo[k] = None
            else:
                ms = json.load(open(nf))["measures"]
                mp = json.load(open(mf))["maps"].get(f"{src}-homr-{part}")
                self.memo[k] = (ms, mp)
        v = self.memo[k]
        if v is None or v[1] is None or not 0 < bar <= len(v[1]) or v[1][bar - 1] is None:
            return None
        i = v[1][bar - 1]
        if i >= len(v[0]):
            return None
        return frozenset((Fraction(o), m, Fraction(d)) for o, m, d, *_x in v[0][i] if m is not None)


def calibrate(conf, cal):
    import math
    z = cal["a"] * math.log(max(conf, 1e-9)) + cal["b"]
    return 1 / (1 + math.exp(-z))


def fit_platt(pairs, iters=2000):
    """logistic fit of right ~ a * log(conf) + b (gradient descent, deterministic)."""
    import math
    xs = [math.log(max(c, 1e-9)) for c, _r in pairs]
    ys = [1.0 if r else 0.0 for _c, r in pairs]
    a, b = 1.0, 0.0
    n = len(xs)
    for _ in range(iters):
        ga = gb = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a * x + b)))
            ga += (p - y) * x
            gb += p - y
        a -= 0.5 * ga / n
        b -= 0.5 * gb / n
    return {"a": round(a, 5), "b": round(b, 5), "n": n}


def load_staves(path):
    d = {}
    for line in open(path):
        x = json.loads(line)
        d[(x.get("src"), x["id"], x["j"])] = x
    return d


def ece(pairs, nb=10):
    """expected calibration error of [(conf, right)] in nb equal-width bins."""
    if not pairs:
        return None, []
    bins = [[] for _ in range(nb)]
    for c, r in pairs:
        bins[min(nb - 1, int(c * nb))].append((c, r))
    e, tab = 0.0, []
    for k, b in enumerate(bins):
        if not b:
            continue
        mc = sum(c for c, _r in b) / len(b)
        acc = sum(r for _c, r in b) / len(b)
        e += len(b) / len(pairs) * abs(mc - acc)
        tab.append([round(k / nb, 2), len(b), round(mc, 4), round(acc, 4)])
    return round(e, 4), tab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--m9", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--homr", default=None,
                    help="jsonl {src, id, j, bar, tokens | right}: homr's reading per label bar")
    ap.add_argument("--homr-nba", default=None,
                    help="work/orch directory: homr's NBA / NBA2 readings (HomrNBA) for the 3-way vote")
    ap.add_argument("--pages-mod", default="")
    ap.add_argument("--conf-min", type=float, default=0.0)
    ap.add_argument("--calib", default=None,
                    help="JSON {a, b}: calibrated bar confidence = sigmoid(a * log(conf) + b) "
                    "(fitted on validation staves with --fit-calib)")
    ap.add_argument("--fit-calib", default=None, help="write the Platt fit of this run to FILE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--tie-text", default=None,
                    help="the checked BWV 248 text (headread_text): the NBA label bars' ties replaced by "
                    "the text's (applied after --overrides); the NBA labels leave out most ties over a barline")
    ap.add_argument("--carry", action="store_true",
                    help="carry a tie on a staff's last note to the next system's first note "
                    "(headread.carry_ties): dropped when that note is not on the tied pitch step")
    ap.add_argument("--overrides", default=None,
                    help="labelfix overrides.jsonl (round 2, part A): corrected labels; the "
                    "apply_overrides.py next to it is used")
    a = ap.parse_args()
    rows = ME.load_rows(a.labels)
    ov = None
    if a.overrides:
        import os
        sys.path.insert(0, os.path.dirname(os.path.abspath(a.overrides)))
        from apply_overrides import Overrides
        ov = Overrides(a.overrides)
        ov.apply_rows(rows)
    if a.pages_mod:
        m_, v_ = (int(x) for x in a.pages_mod.split(":"))
        rows = [r for r in rows if page_index(r["id"]) is not None and page_index(r["id"]) % m_ == v_]
    m9, new = load_staves(a.m9), load_staves(a.new)
    carry = None
    if a.carry:
        # ties on a staff's last note checked against the next system's first note (headread.
        # carry_ties); the clefs from M9's reading (as reader_job --headread takes them)
        from .headread import carry_ties, next_staff
        clefs = {}
        for k, x in m9.items():
            c = next((t[5:] for t in x["rd"] if t.startswith("clef:")), None)
            if c:
                clefs[k] = c
        carry = carry_ties(new, next_staff(ME.load_rows(a.labels)), clefs)
    homr = {}
    if a.homr:
        for line in open(a.homr):
            x = json.loads(line)
            homr[(x.get("src"), x["id"], x["j"], x["bar"])] = x
    hn = HomrNBA(a.homr_nba) if a.homr_nba else None
    btext = None
    if a.tie_text:
        from .headread_text import BwvText, retie_row_bars
        btext = BwvText(a.tie_text)
    cal = json.load(open(a.calib)) if a.calib else None
    st = Counter()
    calib = []
    dump = open(a.dump, "w") if a.dump else None
    for r in rows:
        key = (r.get("src"), r["id"], r["j"])
        lab_bars, truth = ME.label_bars(r)
        if btext is not None and r.get("src") in ("nba", "nba2"):
            lab_bars, nch = retie_row_bars(r, lab_bars, btext, only=[t is not None for t in truth])
            st["tie_text_bars_changed"] += nch
        xm, xn = m9.get(key), new.get(key)
        st["staves"] += 1
        mb = ME.split_bars(xm["rd"]) if xm else None
        nb = ME.split_bars(xn["rd"]) if xn else None
        m_ok = mb is not None and len(mb) == len(lab_bars)
        n_ok = nb is not None and len(nb) == len(lab_bars)
        st["staves_m9_compared"] += m_ok
        st["staves_new_compared"] += n_ok
        st["staves_both_compared"] += m_ok and n_ok
        for bi, (lb, tr) in enumerate(zip(lab_bars, truth)):
            if tr is None:
                continue
            st["bars"] += 1
            L, Ln = norm(lb), notes_of(lb)
            rec = {"src": key[0], "id": key[1], "j": key[2], "bar": bi, "lab": lb}
            mr = mn = None
            if m_ok:
                M = norm(mb[bi])
                mr, mn = M == L, notes_of(mb[bi]) == Ln
                st["m9_bars"] += 1
                st["m9_right"] += mr
                st["m9_notes_right"] += mn
                rec.update(m9=mb[bi], m9_right=mr)
            ns = "nobar"
            if n_ok:
                N = norm(nb[bi])
                nr, nn = N == L, notes_of(nb[bi]) == Ln
                conf = xn["conf"][bi] if "conf" in xn else 1.0
                if cal:
                    conf = calibrate(conf, cal)
                op = (xn["open"][bi] if "open" in xn else None) or ("conf" if conf < a.conf_min else None)
                st["new_bars"] += 1
                st["new_right_forced"] += nr
                st["new_notes_right_forced"] += nn
                rec.update(new=nb[bi], new_right=nr, conf=conf, open=op)
                if op:
                    st["new_open"] += 1
                    st["new_open_" + op.split(",")[0]] += 1
                    ns = "open"
                else:
                    st["new_answered"] += 1
                    st["new_answered_right"] += nr
                    st["new_answered_notes_right"] += nn
                    calib.append((conf, nr))
                    if m_ok:
                        ns = "agree" if N == M else "disagree"
                if m_ok and not op:
                    pass
            if m_ok:
                st[f"x_{ns}_m9{'right' if mr else 'wrong'}"] += 1
                if ns == "agree" and not mn:
                    st["x_agree_m9notes_wrong"] += 1
            if m_ok and n_ok:
                st["pair_bars"] += 1
                st["pair_m9_right"] += mr
                st["pair_new_right_forced"] += nr
                st["pair_m9_notes_right"] += mn
                st["pair_new_notes_right_forced"] += nn
            hk = (key[0], key[1], key[2], bi)
            if hn is not None and m_ok:
                hb = hn.bar(r["src"], r["mvt"], r["voice"], r["bars"][bi]["bar"])
                if hb is not None:
                    lp = pitch_set(lb, r["clef"], r["key"])
                    mp_ = pitch_set(mb[bi], r["clef"], r["key"])
                    np_ = pitch_set(nb[bi], r["clef"], r["key"]) if n_ok and ns != "open" else None
                    homr[hk] = {"right": hb == lp, "agree_m9": hb == mp_,
                                "agree_new": np_ is not None and hb == np_,
                                # pitch-level right (the bar as a set of (onset, midi, duration),
                                # as homr is compared): the vote's wrong counts use these
                                "m9_pright": mp_ == lp, "new_pright": np_ is not None and np_ == lp,
                                "agree_m9_new": np_ is not None and np_ == mp_}
            if hk in homr and m_ok:
                h = homr[hk]
                hr = h.get("right")
                ha_m9 = h.get("agree_m9")
                ha_new = h.get("agree_new")
                mpr, npr = h.get("m9_pright", mr), h.get("new_pright", nr if n_ok else False)
                st["h_bars"] += 1
                st["h_m9_pwrong"] += not mpr
                if ha_m9:
                    st["h_agree_m9"] += 1
                    st["h_agree_m9_wrong"] += not mpr
                if ns in ("agree", "disagree") and ha_new:
                    st["h_agree_new"] += 1
                    st["h_agree_new_wrong"] += not npr
                st["h_right"] += bool(hr)
                if ha_m9 and h.get("agree_m9_new", ns == "agree"):
                    st["vote3_agree"] += 1
                    st["vote3_agree_wrong"] += not mpr
                if ha_m9:
                    # M9 + homr agree: does the head reader confirm (pitch level), or catch?
                    hs = "open" if ns in ("open", "nobar") and ns == "open" else ns
                    if ns in ("agree", "disagree"):
                        hs = "agree" if h.get("agree_m9_new") else "disagree"
                    st[f"h2_{hs}_m9{'right' if mpr else 'wrong'}"] += 1
                rec.update(homr_right=hr, homr_agree_m9=ha_m9, homr_agree_new=ha_new)
            rec["state"] = ns
            if dump:
                dump.write(json.dumps(rec) + "\n")
    if dump:
        dump.close()
    pct = lambda x, y: round(100 * x / y, 2) if y else None
    out = {"counts": dict(sorted(st.items())), "conf_min": a.conf_min}
    if ov is not None:
        out["overrides"] = {"file": a.overrides, "applied": dict(sorted(ov.applied.items()))}
    if carry is not None:
        out["carry"] = dict(sorted(carry.items()))
    s = st
    out["standalone"] = {
        "m9": {"staves_compared": s["staves_m9_compared"], "bars": s["m9_bars"],
               "notes_right": pct(s["m9_notes_right"], s["m9_bars"]),
               "all_right": pct(s["m9_right"], s["m9_bars"])},
        "new_forced": {"staves_compared": s["staves_new_compared"], "bars": s["new_bars"],
                       "notes_right": pct(s["new_notes_right_forced"], s["new_bars"]),
                       "all_right": pct(s["new_right_forced"], s["new_bars"])},
        "new_answered": {"answered": s["new_answered"], "open": s["new_open"],
                         "share_answered_of_all_bars": pct(s["new_answered"], s["bars"]),
                         "notes_right": pct(s["new_answered_notes_right"], s["new_answered"]),
                         "all_right": pct(s["new_answered_right"], s["new_answered"])},
        "paired_forced": {"bars": s["pair_bars"], "m9_all_right": pct(s["pair_m9_right"], s["pair_bars"]),
                          "new_all_right": pct(s["pair_new_right_forced"], s["pair_bars"]),
                          "m9_notes_right": pct(s["pair_m9_notes_right"], s["pair_bars"]),
                          "new_notes_right": pct(s["pair_new_notes_right_forced"], s["pair_bars"])}}
    m9w = sum(s[f"x_{k}_m9wrong"] for k in ("agree", "disagree", "open", "nobar"))
    m9r = sum(s[f"x_{k}_m9right"] for k in ("agree", "disagree", "open", "nobar"))
    ag = s["x_agree_m9right"] + s["x_agree_m9wrong"]
    out["extra_signal"] = {
        "m9_bars": m9w + m9r, "m9_wrong": m9w, "m9_right": m9r,
        "agreed": ag, "wrong_among_agreed": s["x_agree_m9wrong"],
        "wrong_among_agreed_pct": pct(s["x_agree_m9wrong"], ag),
        "m9_wrong_among_all_m9_bars_pct": pct(m9w, m9w + m9r),
        "caught_disagree": s["x_disagree_m9wrong"], "caught_open": s["x_open_m9wrong"],
        "caught_nobar": s["x_nobar_m9wrong"],
        "caught_pct": pct(m9w - s["x_agree_m9wrong"], m9w),
        "false_alarm_disagree": s["x_disagree_m9right"], "false_alarm_open": s["x_open_m9right"],
        "false_alarm_nobar": s["x_nobar_m9right"],
        "false_alarm_pct": pct(m9r - s["x_agree_m9right"], m9r)}
    if homr or hn is not None:
        out["homr"] = {k: s[k] for k in ("h_bars", "h_right", "h_m9_pwrong", "h_agree_m9", "h_agree_m9_wrong", "h_agree_new",
                                          "h_agree_new_wrong", "vote3_agree", "vote3_agree_wrong")}
        out["homr"]["m9_homr_agreed_by_new_state"] = {k[3:]: v for k, v in sorted(s.items())
                                                      if k.startswith("h2_")}
    e, tab = ece(calib)
    out["calibration"] = {"ece": e, "bins": tab, "n": len(calib), "calib": cal}
    if a.fit_calib:
        json.dump(fit_platt(calib), open(a.fit_calib, "w"), indent=1, sort_keys=True)
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "counts"}, indent=1, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
