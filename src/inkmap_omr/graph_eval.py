#!/usr/bin/env python3
"""Learned notation graph, part 5: scoring, standalone and as an extra signal next to M9.

Per labelled staff (reader_markeval rows; a bar is scored where it is trained, as markeval)
the graph reading (graph_read eval staves file) and M9's (reader_markeval --staves file, the
same rows) are split into bars.  A staff whose reading has another bar count than the label
is not compared (no answer for any of its bars); a graph bar marked open has no answer either.
Equality is markeval's, marks-agnostic: notes_right = the events (rest / heads / value / dots /
triplet), all_right = the bar's tokens without marks (ties, fermatas, voices, flags count).

Figures (JSON + a markdown table on stdout):
  standalone      bars, answered (share), open by reason, notes right / all right among the
                  answered, all right over all bars
  m9              M9 on the same bars: compared, notes / all right
  signal          bars where graph and M9 both answer: agreed, wrong among agreed; of M9's
                  wrong bars: graph disagrees (caught), open / no answer, agrees (missed); of
                  M9's right bars: graph disagrees (false alarm), open / no answer
  calibration     ECE (10 equal-width bins) of the graph's per-bar confidence against all right,
                  over the answered bars and over every bar of a compared staff
Usage:
  graph_eval.py --labels DIR[,DIR] --graph G.jsonl --m9 M.jsonl --out OUT.json
                [--split all|hparts-test|hparts-fresh] [--name NAME] [--sample N --sample-out S.jsonl]
                [--overrides labelfix/apply_overrides.py]
  graph_eval.py --syn S.jsonl --out OUT.json     (graph_read evalsyn output: per kind of bar
                (two voices = the label has v1 / v2 marks, the rest): bars, staves with the
                label's bar count, answered, all right among answered)
"""
import argparse
import json
import sys
import zlib
from collections import Counter

import numpy as np

from . import reader_tokens as T
from .reader_markeval import label_bars, load_rows, norm_bar, split_bars, strip_marks, ev_notes


def OVERRIDE_HOOK(mod, rows):
    """agent A's corrected labels (work/readerx/labelfix): Overrides().apply_rows(rows) in place
    (replaced bars get the fixed tokens, dropped / unclear bars are not scored)."""
    ov = mod.Overrides()
    ov.apply_rows(rows)
    print("overrides applied:", dict(ov.applied), file=sys.stderr)
    return rows


def retie_tokens(toks, tt):
    """a bar's tokens with the ties of tt ({event index: tied}) set: "~" after the k-th event's
    value, dots and t3 inserted or removed (grace values skipped)."""
    out, k, i, grace = [], -1, 0, False
    while i < len(toks):
        t = toks[i]
        out.append(t)
        i += 1
        if t == "g":
            grace = True
            continue
        if t[0] == "d" and t[1:].isdigit():
            if grace:
                grace = False
                continue
            k += 1
            while i < len(toks) and toks[i] in (".", "..", "t3"):
                out.append(toks[i])
                i += 1
            has = i < len(toks) and toks[i] == "~"
            want = tt.get(k, has)
            if has:
                i += 1
            if want:
                out.append("~")
    return out


def bar_eq(a, b):
    return norm_bar(strip_marks(a)) == norm_bar(strip_marks(b))


def notes_eq(a, b):
    ea = (T.parse(a)[3] or [[]])[0]
    eb = (T.parse(b)[3] or [[]])[0]
    return [ev_notes(e) for e in ea] == [ev_notes(e) for e in eb]


def load_staves(path):
    """staves files -> {(src, id, j): row}; a row without per-bar "bars" (another reader's
    reader_markeval staves file, e.g. v4 as the confirmer baseline) answers every bar with
    confidence 1."""
    d = {}
    for f in path.split(","):
        for line in open(f):
            x = json.loads(line)
            if "bars" not in x:
                x["bars"] = [{"open": None, "conf": 1.0} for _ in range(x["n_rd"])]
            d[(x.get("src"), x["id"], x["j"])] = x
    return d


def ece(conf, ok, bins=10):
    conf, ok = np.asarray(conf, float), np.asarray(ok, float)
    if not len(conf):
        return None, []
    e, tab = 0.0, []
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        m = (conf >= lo) & ((conf < hi) if k < bins - 1 else (conf <= hi))
        if m.any():
            e += m.sum() / len(conf) * abs(conf[m].mean() - ok[m].mean())
            tab.append([round(lo, 1), int(m.sum()), round(float(conf[m].mean()), 4), round(float(ok[m].mean()), 4)])
    return round(float(e), 4), tab


def staff_sets(tokens, head=None):
    """a staff's tokens -> per bar (sorted [(onset, midi, length)] of its notes, the same with the
    tie flag, voice class): the reading the vote compares (reader_tokens.to_voices; unmarked
    events move both voices).  head: the clef / key tokens to read the positions with (the
    label's, for both sides).  Voice class of a bar: "one" (no voice marks), "same" (two voices
    with the same onsets and lengths, rests included), "own" (two voices, different rhythms)."""
    toks = list(tokens)
    if toks and toks[-1] != "<eos>":
        toks.append("<eos>")
    clef, key, _time, bars = T.parse(toks)
    if head is not None:
        clef, key = T.parse(list(head) + ["<eos>"])[:2]
    vv, _tied = T.to_voices(bars, clef, key)
    out = []
    for mm in vv:
        notes = sorted((str(m[0]), m[1], str(m[2])) for m in mm if m[1] is not None)
        ties = sorted((str(m[0]), m[1], str(m[2]), bool(m[3])) for m in mm if m[1] is not None)
        r = {v: sorted({(str(m[0]), str(m[2]), m[1] is None) for m in mm if m[6] in (v, 0)}) for v in (1, 2)}
        kind = "one" if not any(m[6] for m in mm) else "same" if r[1] == r[2] else "own"
        out.append((notes, ties, kind))
    return out


def syn_summary_sets(path):
    """round 5: the generated test staves scored as sets of (onset, pitch, length) per bar, by the
    label bar's voice class (staff_sets) -> {class: {bars, answered, right (set), right_tie (set +
    tie flags), exact (tokens, as before), open reasons}}."""
    c = {}
    for line in open(path):
        x = json.loads(line)
        head = x.get("lab_head") or ["<bos>", "ctx:?", "clef:treble", "key:0"]
        lab = staff_sets(head + [t for b in x["lab"] for t in b], head)
        cmp_ = x["n_rd"] == x["n_lab"]
        rd = staff_sets(x["rd"], head) if cmp_ else None
        rdb = split_bars(x["rd"]) if cmp_ else None
        if len(lab) != len(x["lab"]) or (cmp_ and len(rd) != len(lab)):
            c.setdefault("staves_not_parsed", Counter())["bars"] += len(x["lab"])
            continue
        for b, lb in enumerate(x["lab"]):
            if any(t.startswith("?") or t == "sm" for t in lb):
                continue
            d = c.setdefault(lab[b][2], Counter())
            d["bars"] += 1
            if not cmp_:
                d["open_bar_count"] += 1
                continue
            g = x["bars"][b]
            if g["open"] is not None:
                d[f"open_{g['open']}"] += 1
                continue
            d["answered"] += 1
            d["right"] += lab[b][0] == rd[b][0]
            d["right_tie"] += lab[b][1] == rd[b][1]
            d["exact"] += bar_eq(lb, rdb[b])
    res = {}
    for k, d in sorted(c.items()):
        n, a = d["bars"], d["answered"]
        res[k] = dict(sorted(d.items()), answered_pct=round(100 * a / n, 2) if n else None,
                      right_pct_of_answered=round(100 * d["right"] / a, 2) if a else None,
                      wrong=a - d["right"])
    return res


def syn_summary(path, out):
    c = Counter()
    conf, ok = [], []
    for line in open(path):
        x = json.loads(line)
        rd = split_bars(x["rd"])
        cmp_ = x["n_rd"] == x["n_lab"]
        for b, lb in enumerate(x["lab"]):
            kind = "two_voice" if any(t in ("v1", "v2") for t in lb) else "one_voice"
            if any(t.startswith("?") or t == "sm" for t in lb):
                kind += "_flagged"
            c[f"{kind}_bars"] += 1
            if not cmp_:
                c[f"{kind}_staff_bar_count"] += 1
                continue
            g = x["bars"][b]
            if g["open"] is not None:
                c[f"{kind}_open_{g['open']}"] += 1
                continue
            right = bar_eq(lb, rd[b])
            c[f"{kind}_answered"] += 1
            c[f"{kind}_all_right"] += right
            conf.append(g["conf"])
            ok.append(right)
    res = {"counts": dict(sorted(c.items())), "ece_answered": ece(conf, ok)[0]}
    for k in ("two_voice", "one_voice"):
        n, a, r = c[f"{k}_bars"], c[f"{k}_answered"], c[f"{k}_all_right"]
        res[k] = {"bars": n, "answered": a, "answered_pct": round(100 * a / n, 2) if n else None,
                  "all_right_pct_of_answered": round(100 * r / a, 2) if a else None}
    res["sets"] = syn_summary_sets(path)
    json.dump(res, open(out, "w"), indent=1, sort_keys=True)
    print(json.dumps({k: res[k] for k in ("two_voice", "one_voice", "sets")}))


def load_overrides(path):
    """labelfix/apply_overrides.py (agent A, round 2): its function that every scorer calls
    on its label rows; None without --overrides."""
    if not path:
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("apply_overrides", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--syn", default=None)
    ap.add_argument("--labels")
    ap.add_argument("--graph")
    ap.add_argument("--m9")
    ap.add_argument("--overrides", default=None)
    ap.add_argument("--tie-text", default=None,
                    help="checked BWV 248 text dir: NBA label ties replaced by the text's (diagnostic: the NBA "
                    "labels leave out most ties over a barline)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=("all", "hparts-test", "hparts-fresh"), default="all")
    ap.add_argument("--name", default="")
    ap.add_argument("--third", default=None,
                    help="a third reader's staves file (e.g. reader v4, or homr where readings exist): "
                    "3-way vote counts (all three agree, and wrong among them)")
    ap.add_argument("--sample", type=int, default=0, help="seeded sample of N graph-wrong answered bars")
    ap.add_argument("--sample-out", default=None)
    a = ap.parse_args()
    if a.syn:
        return syn_summary(a.syn, a.out)
    from .graph_labels import hparts_test, hparts_fresh
    sel = {"all": lambda r: True, "hparts-test": hparts_test, "hparts-fresh": hparts_fresh}[a.split]
    rows = [r for r in load_rows(a.labels) if sel(r)]
    ov = load_overrides(a.overrides)
    if ov is not None:
        rows = OVERRIDE_HOOK(ov, rows)
    gs, ms = load_staves(a.graph), load_staves(a.m9)
    ts = load_staves(a.third) if a.third else None
    c = Counter()
    conf_ans, ok_ans, conf_all, ok_all = [], [], [], []
    wrong_bars = []
    if a.tie_text:
        from .graph_labels import BwvText, text_ties
        btext = BwvText(a.tie_text)
    for r in rows:
        k = (r.get("src"), r["id"], r["j"])
        lab, truth = label_bars(r)
        if a.tie_text:
            new = []
            for b, lb in enumerate(lab):
                tb = r["bars"][b].get("bar") if b < len(r["bars"]) else None
                tt = text_ties((T.parse(lb)[3] or [[]])[0], btext.bar(int(r.get("mvt") or 0), r.get("voice") or "", tb,
                                                                       r["bars"][b].get("truth"))) \
                    if tb is not None and truth[b] is not None else {}
                nb = retie_tokens(lb, tt) if tt else lb
                c["tie_text_bars_changed"] += nb != lb
                new.append(nb)
            lab = new
        g, m = gs.get(k), ms.get(k)
        c["staves"] += 1
        g_cmp = g is not None and g["n_rd"] == len(lab)
        m_cmp = m is not None and m["n_rd"] == len(lab)
        c["staves_graph_compared"] += g_cmp
        c["staves_m9_compared"] += m_cmp
        gb = split_bars(g["rd"]) if g_cmp else None
        mb = split_bars(m["rd"]) if m_cmp else None
        for b, (lb, tr) in enumerate(zip(lab, truth)):
            if tr is None:
                continue
            c["bars"] += 1
            g_ans = g_cmp and g["bars"][b]["open"] is None
            if g_cmp:
                c["bars_graph_compared"] += 1
                if not g_ans:
                    c[f"open_{g['bars'][b]['open']}"] += 1
            else:
                c["open_staff_bar_count"] += 1
            g_ok = g_cmp and bar_eq(lb, gb[b])
            g_nok = g_cmp and notes_eq(lb, gb[b])
            if g_cmp:
                conf_all.append(g["bars"][b]["conf"])
                ok_all.append(g_ok)
            if g_ans:
                c["graph_answered"] += 1
                c["graph_all_right"] += g_ok
                c["graph_notes_right"] += g_nok
                conf_ans.append(g["bars"][b]["conf"])
                ok_ans.append(g_ok)
                if not g_ok:
                    wrong_bars.append({"src": k[0], "id": k[1], "j": k[2], "bar": b, "lab": lb, "graph": gb[b],
                                       "m9": mb[b] if m_cmp else None, "conf": g["bars"][b]["conf"],
                                       "mvt": r.get("mvt"), "voice": r.get("voice")})
            if ts is not None:
                t = ts.get(k)
                t_cmp = t is not None and t["n_rd"] == len(lab)
                if t_cmp and m_cmp:
                    tb_ = split_bars(t["rd"])[b]
                    m_b = split_bars(m["rd"])[b]
                    c["third_m9_agree"] += bar_eq(tb_, m_b)
                    c["third_m9_agree_wrong"] += bar_eq(tb_, m_b) and not bar_eq(lb, m_b)
                    if g_ans:
                        three = bar_eq(tb_, m_b) and bar_eq(gb[b], m_b)
                        c["three_agree"] += three
                        c["three_agree_wrong"] += three and not bar_eq(lb, m_b)
                        two_of_three = bar_eq(tb_, m_b) or bar_eq(gb[b], m_b)
                        c["m9_and_any_agree"] += two_of_three
                        c["m9_and_any_agree_wrong"] += two_of_three and not bar_eq(lb, m_b)
            if m_cmp:
                m_ok = bar_eq(lb, mb[b])
                c["m9_compared"] += 1
                c["m9_all_right"] += m_ok
                c["m9_notes_right"] += notes_eq(lb, mb[b])
                if g_ans:
                    c["both_answer"] += 1
                    c["both_graph_right"] += g_ok
                    c["both_m9_right"] += m_ok
                    c["both_graph_notes_right"] += g_nok
                    c["both_m9_notes_right"] += notes_eq(lb, mb[b])
                    agree = bar_eq(gb[b], mb[b])
                    c["agreed"] += agree
                    c["agreed_wrong"] += agree and not m_ok
                    c["agreed_m9_right_graph_wrong"] += agree and m_ok and not g_ok
                if not m_ok:
                    c["m9_wrong"] += 1
                    if g_ans:
                        if bar_eq(gb[b], mb[b]):
                            c["m9_wrong_graph_agrees"] += 1
                        else:
                            c["m9_wrong_caught"] += 1
                            c["m9_wrong_caught_graph_right"] += g_ok
                    else:
                        c["m9_wrong_graph_no_answer"] += 1
                else:
                    c["m9_right"] += 1
                    if g_ans:
                        if bar_eq(gb[b], mb[b]):
                            c["m9_right_graph_agrees"] += 1
                        else:
                            c["m9_right_false_alarm"] += 1
                    else:
                        c["m9_right_graph_no_answer"] += 1
            else:
                c["m9_no_answer"] += 1
    e_ans, tab_ans = ece(conf_ans, ok_ans)
    e_all, tab_all = ece(conf_all, ok_all)

    def pct(x, y):
        return round(100 * x / y, 2) if y else None
    res = {"name": a.name, "counts": dict(sorted(c.items())),
           "standalone": {"bars": c["bars"], "answered": c["graph_answered"],
                          "answered_pct": pct(c["graph_answered"], c["bars"]),
                          "notes_right_pct_of_answered": pct(c["graph_notes_right"], c["graph_answered"]),
                          "all_right_pct_of_answered": pct(c["graph_all_right"], c["graph_answered"]),
                          "all_right_pct_of_all": pct(c["graph_all_right"], c["bars"]),
                          "open": {k[5:]: v for k, v in c.items() if k.startswith("open_")}},
           "m9": {"compared": c["m9_compared"], "notes_right_pct": pct(c["m9_notes_right"], c["m9_compared"]),
                  "all_right_pct": pct(c["m9_all_right"], c["m9_compared"])},
           "same_bars": {"bars": c["both_answer"],
                         "graph_all_right_pct": pct(c["both_graph_right"], c["both_answer"]),
                         "m9_all_right_pct": pct(c["both_m9_right"], c["both_answer"]),
                         "graph_notes_right_pct": pct(c["both_graph_notes_right"], c["both_answer"]),
                         "m9_notes_right_pct": pct(c["both_m9_notes_right"], c["both_answer"])},
           "signal": {"both_answer": c["both_answer"], "agreed": c["agreed"], "agreed_wrong": c["agreed_wrong"],
                      "agreed_wrong_pct": pct(c["agreed_wrong"], c["agreed"]),
                      "m9_wrong": c["m9_wrong"], "caught": c["m9_wrong_caught"],
                      "caught_graph_right": c["m9_wrong_caught_graph_right"],
                      "m9_wrong_no_answer": c["m9_wrong_graph_no_answer"],
                      "m9_wrong_agreed": c["m9_wrong_graph_agrees"],
                      "m9_right": c["m9_right"], "false_alarms": c["m9_right_false_alarm"],
                      "m9_right_no_answer": c["m9_right_graph_no_answer"]},
           "vote3": {k: c[k] for k in ("third_m9_agree", "third_m9_agree_wrong", "three_agree", "three_agree_wrong",
                                       "m9_and_any_agree", "m9_and_any_agree_wrong")} if ts is not None else None,
           "calibration": {"ece_answered": e_ans, "ece_compared": e_all, "bins_answered": tab_ans,
                           "bins_compared": tab_all}}
    if a.sample and a.sample_out:
        wrong_bars.sort(key=lambda w: zlib.crc32(f"{w['src']}/{w['id']}/{w['j']}/{w['bar']}".encode()))
        with open(a.sample_out, "w") as f:
            for w in wrong_bars[:a.sample]:
                f.write(json.dumps(w) + "\n")
    json.dump(res, open(a.out, "w"), indent=1, sort_keys=True)
    s, m, g = res["standalone"], res["m9"], res["signal"]
    print(f"| {a.name} | {s['bars']} | {s['answered']} ({s['answered_pct']} %) | {s['notes_right_pct_of_answered']} % "
          f"| {s['all_right_pct_of_answered']} % | {m['compared']} | {m['all_right_pct']} % | {g['agreed']} | "
          f"{g['agreed_wrong']} ({g['agreed_wrong_pct']} %) | {g['caught']}+{g['m9_wrong_no_answer']} open / {g['m9_wrong']} | "
          f"{g['false_alarms']}+{g['m9_right_no_answer']} open / {g['m9_right']} | {e_ans} |")


if __name__ == "__main__":
    sys.exit(main())
