#!/usr/bin/env python3
"""Gate of the vote rules (reader_vote.py) on labelled sets (round 2, 20 Dec 2026).

Two steps: a per-bar dump per set (every reader's opinion and the truth), then the rules scored
on the dumps.  The rules are applied by reader_vote.decide, the same function reader_job --vote
uses.

  staves   labelled staves (reader_markeval rows: NBA heldout4, Haydn parts), the readers'
           staves files (M9 / v4: reader_markeval --staves; head reader: headread_model read;
           graph: graph_read eval).  A reader has a bar only where its staff has the label's
           bar count (as markeval); reading = the bar's marks-agnostic tokens (strip_marks +
           norm_bar: headread_score / graph_eval equality); conf / open: the head reader's
           per-bar conf and open, the graph's bars[b]; M9 and v4 have none.  No homr.
  job      reader_job --vote outputs (or reader_vote combine) of the BWV 248 held-out gate:
           truth and homr_right from the offline v3 rows and the merged bar maps (as
           work/reader-v4/tools/bwv_score.py); readings compared with the truth up to one
           whole-octave shift of the bar (bwv_score.same).
  rows     Ricordi Gloria (eval_adapt.py: numbers only, gpuai): eval_adapt rows per reader
           (reader_right of each reader's reading, homr_right) joined with the vote outputs.
  score    dumps x rules -> per set and rule: bars, agreed, wrong among agreed, marked share,
           right bars marked.  Wrong: a rule anchored on homr accepts homr's bar, wrong when
           homr is wrong (bwv_score); anchored on M9, wrong when M9's reading is wrong.
           Right bars marked: homr-right marked (homr sets) / anchor-right marked.
  sweep    thresholds of the head and graph readers for a rule template (tuning sets only).

Labels: --overrides FILE (agent A's labelfix/overrides.jsonl through its apply_overrides.py,
variants "print") gives the corrected truth next to the old one (truth_fix, None = dropped;
BWV also homr_right_fix); score --labels fix uses it and leaves dropped bars out.

Usage:
  reader_vote_eval.py staves --set NAME --labels DIR[,DIR] [--pages-mod 4:1] --m9 F [--v4 F]
                       [--head F] [--graph F] --dump OUT.jsonl
  reader_vote_eval.py job --set bwv --dir VOTEDIR --dump OUT.jsonl [--work W]
  reader_vote_eval.py as-reader VOTE.json --reader head --out V.json   (for eval_adapt)
  reader_vote_eval.py rows --set ric --rows m9=A.json,... --votes ricordi/m01=V.json,... --dump D
  reader_vote_eval.py score --dump F[,F] --rules 'r0 r1 homr,m9;1:v4,head' [--labels old|fix] --out OUT.json
  reader_vote_eval.py sweep --dump F[,F] --template 'm9;1:head@{h},graph@{g}' --grid 0,0.5,0.9
"""
import argparse
import collections
import json
import os
import sys
from fractions import Fraction

from . import reader_vote as V


def _key_str(toks):
    return " ".join(toks)


# ---------------------------------------------------------------------------------------------
# staves sets

def staves_dump(a):
    from . import reader_markeval as ME
    rows = ME.load_rows(a.labels)
    if a.pages_mod:
        m_, v_ = (int(x) for x in a.pages_mod.split(":"))

        def pidx(r):
            tail = r["id"].rsplit("-", 1)[-1]
            return int(tail) if tail.isdigit() else None
        rows = [r for r in rows if pidx(r) is not None and pidx(r) % m_ == v_]
    ov = load_overrides(a.overrides) if a.overrides else None
    staves = {}
    for name in ("m9", "v4", "head", "graph"):
        path = getattr(a, name)
        if not path:
            continue
        d = {}
        for f in path.split(","):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    x = json.loads(line)
                    d[(x.get("src"), x["id"], x["j"])] = x
        staves[name] = d

    def norm(toks):
        return _key_str(ME.norm_bar(ME.strip_marks(toks)))
    n = 0
    with open(a.dump + ".tmp", "w", encoding="utf-8") as out:
        for r in rows:
            key = (r.get("src"), r["id"], r["j"])
            lab, truth = ME.label_bars(r)
            # corrected labels: a replaced bar gets the fixed tokens, a dropped one no truth
            lab_fix, truth_fix = ov.label_bars(r) if ov else (None, None)
            per = {}
            for name, d in staves.items():
                x = d.get(key)
                if x is None:
                    continue
                bars = ME.split_bars(x["rd"])
                if len(bars) != len(lab):
                    continue
                per[name] = (x, bars)
            for b, (lb, tr) in enumerate(zip(lab, truth)):
                if tr is None:
                    continue
                ops = {}
                for name, (x, bars) in per.items():
                    op = {"reading": norm(bars[b]), "conf": None, "open": None}
                    if "bars" in x:                        # graph_read eval
                        op["conf"] = x["bars"][b].get("conf")
                        op["open"] = x["bars"][b].get("open")
                    elif "conf" in x:                      # headread_model read
                        op["conf"] = x["conf"][b]
                        op["open"] = (x.get("open") or [None] * len(bars))[b]
                    ops[name] = op
                rec = {"set": a.set, "bar": f"{key[0]}/{key[1]}/{key[2]}/{b}", "truth": norm(lb),
                       "ops": ops}
                if ov is not None:
                    rec["truth_fix"] = norm(lab_fix[b]) if truth_fix[b] is not None else None
                out.write(json.dumps(rec, sort_keys=True) + "\n")
                n += 1
    os.replace(a.dump + ".tmp", a.dump)
    print(f"{a.set}: {len(rows)} staves, {n} scored bars -> {a.dump}"
          + (f"; overrides {dict(sorted(ov.applied.items()))}" if ov else ""))


def load_overrides(path):
    """agent A's label check (work/readerx/labelfix): apply_overrides.Overrides next to the
    overrides file (variants "print": readers are scored against what is printed)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    from apply_overrides import Overrides
    return Overrides(path)


# ---------------------------------------------------------------------------------------------
# reader_job sets (BWV 248 held-out)

def ev_read(s):
    out = set()
    for tok in (s or "").split():
        if tok == "R":
            continue
        on, rest = tok.split(":")
        p, du = rest.split("/")
        out.add((Fraction(on), int(p), Fraction(du)))
    return frozenset(out)


def ev_truth(t):
    from .baralign import fmt_to_events
    if t is None:
        return None
    if t == "R":
        return frozenset()
    return frozenset((Fraction(o), p, Fraction(du)) for o, p, du, _t in fmt_to_events(t)
                     if p is not None)


def same(r, t):
    """bwv_score.same: equal up to one whole-octave shift of the bar."""
    if r == t:
        return True
    if t is None or len(r) != len(t) or not r:
        return False
    for k in (-24, -12, 12, 24):
        if frozenset((o, p + k, du) for o, p, du in r) == t:
            return True
    return False


def job_dump(a):
    W = a.work
    v3 = json.load(open(f"{W}/synth/e11c/model_v3/reader_rows_v3_bwvscan.json"))
    off = {(r["source"], r["movement"], r["part"], r["bar"]): r for r in v3}
    ov = load_overrides(a.overrides) if a.overrides else None
    fix = {(r["source"], r["movement"], r["part"], r["bar"]): r for r in ov.bwv_rows(v3)} \
        if ov else None
    n = 0
    with open(a.dump + ".tmp", "w", encoding="utf-8") as out:
        for mvt in (1, 5, 12, 23):
            mdir = W if mvt == 1 else f"{W}/mvt/{mvt}"
            for src in ("bga", "sibley"):
                for v in "SATB":
                    f = os.path.join(a.dir, f"m{mvt}-{src}-{v}.reader.json")
                    if not os.path.exists(f):
                        continue
                    vo = json.load(open(f))
                    maps = json.load(open(f"{mdir}/merged/{v}.json"))["maps"].get(f"{src}-homr-{v}", [])
                    back = {i: b + 1 for b, i in enumerate(maps) if i is not None}
                    for key in sorted(vo["bars"]):
                        val = vo["bars"][key]
                        bar = back.get(int(key.rsplit("/b", 1)[1]) - 1)
                        o = off.get((f"bwv248/{src}", mvt, v, bar)) if bar else None
                        if o is None or o.get("truth") is None or o["homr_right"] is None:
                            continue
                        rec = {"set": a.set, "bar": f"m{mvt}-{src}-{v}/{key}", "truth": o["truth"],
                               "homr_right": bool(o["homr_right"]), "ops": val["readers"],
                               "checks": val.get("checks"), "src": src}
                        if fix is not None:
                            f_ = fix[(f"bwv248/{src}", mvt, v, bar)]
                            rec["truth_fix"] = f_.get("truth")
                            rec["homr_right_fix"] = bool(f_["homr_right"]) \
                                if f_.get("truth") is not None and f_.get("homr_right") is not None else None
                        out.write(json.dumps(rec, sort_keys=True) + "\n")
                        n += 1
    os.replace(a.dump + ".tmp", a.dump)
    print(f"{a.set}: {n} bars with a truth -> {a.dump}"
          + (f"; overrides {dict(sorted(ov.applied.items()))}" if ov else ""))


def rows_dump(a):
    """Ricordi (eval_adapt.py, numbers only): the vote outputs of the jobs and, per reader,
    eval_adapt --json rows of a copy of the vote output whose "reading" is that reader's
    (reader_right per bar) -> records with homr_right and right per reader."""
    right = {}
    for item in a.rows.split(","):
        name, path = item.split("=", 1)
        for row in json.load(open(path))["rows"]:
            if "homr_right" not in row:
                continue
            k = (row["src"], row["mvt"], row["id"])
            right.setdefault(k, {"homr_right": row["homr_right"], "right": {}})
            right[k]["right"][name] = bool(row.get("reader_right"))
    n = 0
    with open(a.dump + ".tmp", "w", encoding="utf-8") as out:
        for item in a.votes.split(","):
            src_mvt, path = item.split("=", 1)
            src, mvt = src_mvt.split("/")
            vo = json.load(open(path))
            for key in sorted(vo["bars"]):
                k = (src, int(mvt.lstrip("m")), key)
                if k not in right:
                    continue
                val = vo["bars"][key]
                rec = {"set": a.set, "bar": f"{src}/{mvt}/{key}", "homr_right": right[k]["homr_right"],
                       "right": right[k]["right"], "ops": val["readers"], "checks": val.get("checks")}
                out.write(json.dumps(rec, sort_keys=True) + "\n")
                n += 1
    os.replace(a.dump + ".tmp", a.dump)
    print(f"{a.set}: {n} bars with a truth -> {a.dump}")


def as_reader(a):
    """a vote output with "reading" = one reader's reading (for eval_adapt's reader_right)."""
    vo = json.load(open(a.vote))
    for b in vo["bars"].values():
        b["reading"] = (b["readers"].get(a.reader) or {}).get("reading") or ""
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(vo, f, indent=1, sort_keys=True)
    os.replace(a.out + ".tmp", a.out)


# ---------------------------------------------------------------------------------------------
# scoring

def right_of(rec, reader, labels="old"):
    """is the reader's reading of the bar right?  Precomputed flags (rec["right"], e.g. from
    eval_adapt rows) or the reading against the truth."""
    if "right" in rec:
        fl = rec.get("right_fix", rec["right"]) if labels == "fix" else rec["right"]
        return bool(fl.get(reader))
    reading = (rec["ops"].get(reader) or {}).get("reading")
    t = rec.get("truth_fix", rec["truth"]) if labels == "fix" else rec["truth"]
    if "homr_right" in rec:                       # reader_job sets: pitch-level events
        return reading is not None and same(ev_read(reading), ev_truth(t))
    return reading is not None and reading == t


def homr_right_of(rec, labels="old"):
    if labels == "fix" and "homr_right_fix" in rec:
        return rec["homr_right_fix"]
    return rec.get("homr_right")


CONF_BINS = ((0.99, "ge0.99"), (0.9, "0.9-0.99"), (0.5, "0.5-0.9"), (0.0, "lt0.5"))


def score_rule(recs, rule, labels="old"):
    """counts of one rule over one set's records."""
    rule = V.parse_rule(rule) if isinstance(rule, str) else rule
    anchor = rule["all"][0][0]
    c = collections.Counter()
    homr_set = any("homr_right" in r for r in recs)
    for rec in recs:
        if labels == "fix" and "truth_fix" in rec and rec["truth_fix"] is None:
            continue                               # dropped by the label check
        ops = dict(rec["ops"])
        if homr_set:
            ops["homr"] = {}
        d = V.decide(rule, ops, rec.get("checks"))
        c["bars"] += 1
        hr = homr_right_of(rec, labels)
        m9r = right_of(rec, "m9", labels)
        ok = bool(hr) if anchor == "homr" else right_of(rec, anchor, labels)
        c["anchor_right"] += ok
        c["m9_right"] += m9r
        if d["accepted"]:
            c["agreed"] += 1
            c["wrong_among_agreed"] += not ok
            # the vote's confidence on accepted bars: bars and wrong ones per bin
            cf = d["conf"]
            b = "none" if cf is None else next(lab for lo, lab in CONF_BINS if cf >= lo)
            c[f"conf_{b}_n"] += 1
            c[f"conf_{b}_wrong"] += not ok
        else:
            c["marked"] += 1
            c["right_marked"] += ok
            if hr is not None:
                c["homr_right_marked"] += bool(hr)
        if hr is not None:
            c["homr_right"] += bool(hr)
    c["marked_pct"] = round(100 * c["marked"] / c["bars"], 2) if c["bars"] else None
    c["wrong_pct"] = round(100 * c["wrong_among_agreed"] / c["agreed"], 3) if c["agreed"] else None
    return dict(sorted(c.items()))


def load_dumps(paths):
    by = collections.defaultdict(list)
    for p in paths.split(","):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                by[r["set"]].append(r)
    return dict(sorted(by.items()))


def cmd_score(a):
    sets = load_dumps(a.dump)
    rules = a.rules.split()                      # specs hold commas: space-separated
    if a.rules_file:
        rules += [line.strip() for line in open(a.rules_file) if line.strip()
                  and not line.startswith("#")]
    res = {"labels": a.labels, "rules": {r: V.PRESETS.get(r, r) for r in rules}, "sets": {}}
    for name, recs in sets.items():
        res["sets"][name] = {r: score_rule(recs, r, a.labels) for r in rules}
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    os.replace(a.out + ".tmp", a.out)
    print(f"labels: {a.labels}")
    print("| set | rule | bars | agreed | wrong among agreed | marked | right marked | homr-right marked |")
    print("|---|---|---|---|---|---|---|---|")
    for name, per in res["sets"].items():
        for r, c in per.items():
            print(f"| {name} | {r} | {c['bars']} | {c.get('agreed', 0)} | {c.get('wrong_among_agreed', 0)}"
                  f" ({c['wrong_pct']} %) | {c['marked_pct']} % | {c.get('right_marked', 0)} | "
                  f"{c.get('homr_right_marked', '-') if 'homr_right' in c else '-'} |")


def cmd_sweep(a):
    sets = load_dumps(a.dump)
    grid = [float(x) for x in a.grid.split(",")]
    res = []
    for h in grid:
        for g in grid:
            rule = a.template.format(h=h, g=g)
            row = {"rule": rule, "h": h, "g": g}
            for name, recs in sets.items():
                c = score_rule(recs, rule, a.labels)
                row[name] = [c.get("agreed", 0), c.get("wrong_among_agreed", 0)]
            res.append(row)
            if "{g}" not in a.template:
                break
        if "{h}" not in a.template:
            break
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    os.replace(a.out + ".tmp", a.out)
    for row in res:
        print(row["rule"], " ".join(f"{k}={v[0]}/{v[1]}" for k, v in row.items()
                                    if isinstance(v, list)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("staves")
    s.add_argument("--set", required=True)
    s.add_argument("--labels", required=True)
    s.add_argument("--pages-mod", default=None)
    for r in ("m9", "v4", "head", "graph"):
        s.add_argument(f"--{r}", default=None, required=(r == "m9"))
    s.add_argument("--overrides", default=None)
    s.add_argument("--dump", required=True)
    j = sub.add_parser("job")
    j.add_argument("--set", default="bwv")
    j.add_argument("--dir", required=True)
    j.add_argument("--work", default="/home/tester/git/music/work")
    j.add_argument("--overrides", default=None)
    j.add_argument("--dump", required=True)
    o = sub.add_parser("rows")
    o.add_argument("--set", default="ric")
    o.add_argument("--rows", required=True, help="READER=eval_adapt.json,...")
    o.add_argument("--votes", required=True, help="SRC/mNN=vote.json,...")
    o.add_argument("--dump", required=True)
    x = sub.add_parser("as-reader")
    x.add_argument("vote")
    x.add_argument("--reader", required=True)
    x.add_argument("--out", required=True)
    c = sub.add_parser("score")
    c.add_argument("--dump", required=True)
    c.add_argument("--rules", required=True)
    c.add_argument("--rules-file", default=None)
    c.add_argument("--labels", choices=("old", "fix"), default="old")
    c.add_argument("--out", required=True)
    w = sub.add_parser("sweep")
    w.add_argument("--dump", required=True)
    w.add_argument("--template", required=True)
    w.add_argument("--grid", default="0,0.5,0.8,0.9,0.95,0.98,0.99")
    w.add_argument("--labels", choices=("old", "fix"), default="old")
    w.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"staves": staves_dump, "job": job_dump, "rows": rows_dump, "as-reader": as_reader,
     "score": cmd_score, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
