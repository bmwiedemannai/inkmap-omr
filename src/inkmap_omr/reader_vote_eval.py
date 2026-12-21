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

Labellings (score --labels): old; fix = agent A's corrected labels; tt = NBA labels with the ties of
the checked BWV 248 text (agent C round 2: the v4-decoded NBA labels leave out 57 % of the ties
over a barline; staves --tie-text DIR), A's verdicts on top (a bar A replaced or dropped keeps
A's version); nt = A's labels with the ties left out of label and readings (tie-blind, as
reader_job's agreement and the BWV / Ricordi scorers).  NBA with --homr-nba: homr's readings give the production agreement (pitch level,
as reader_job) and homr right per labelling with its ties.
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
    from . import reader_tokens as T
    rows = ME.load_rows(a.labels)
    if a.pages_mod:
        m_, v_ = (int(x) for x in a.pages_mod.split(":"))

        def pidx(r):
            tail = r["id"].rsplit("-", 1)[-1]
            return int(tail) if tail.isdigit() else None
        rows = [r for r in rows if pidx(r) is not None and pidx(r) % m_ == v_]
    ov = load_overrides(a.overrides) if a.overrides else None
    btext = None
    if a.tie_text:
        # the checked BWV 248 text's ties (graph_labels.text_ties, agent C, round 2): the NBA
        # labels leave out most ties over a barline
        from .graph_labels import BwvText, text_ties
        from .graph_eval import retie_tokens
        btext = BwvText(a.tie_text)
    hn = HomrNBA(a.homr_nba) if a.homr_nba else None
    tstat = collections.Counter()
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
            lab_tt = None
            if btext is not None:
                # text ties on the label; agent A's verdicts (from the print) on top: a bar A
                # replaced or dropped keeps A's version
                lab_tt = []
                for b, lb in enumerate(lab):
                    tb = r["bars"][b].get("bar") if b < len(r["bars"]) else None
                    tt = text_ties((T.parse(lb)[3] or [[]])[0],
                                   btext.bar(int(r.get("mvt") or 0), r.get("voice") or "", tb,
                                             r["bars"][b].get("truth"))) \
                        if tb is not None and truth[b] is not None else {}
                    nb = retie_tokens(lb, tt) if tt else lb
                    if truth[b] is not None:
                        tstat["tt_bars_changed"] += nb != lb
                    if ov is not None and truth[b] is not None and \
                            (truth_fix[b] is None or lab_fix[b] != lb):
                        tstat["tt_bars_A_on_top"] += 1
                        # agent C's order (A first, then the text's ties) for comparison
                        if truth_fix[b] is not None:
                            tc = text_ties((T.parse(lab_fix[b])[3] or [[]])[0],
                                           btext.bar(int(r.get("mvt") or 0), r.get("voice") or "",
                                                     tb, r["bars"][b].get("truth"))) if tb else {}
                            nc = retie_tokens(lab_fix[b], tc) if tc else lab_fix[b]
                            tstat["tt_bars_order_differs"] += nc != lab_fix[b]
                        nb = lab_fix[b] if truth_fix[b] is not None else None
                    lab_tt.append(nb)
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
                rec = {"set": a.set, "kind": "staves", "bar": f"{key[0]}/{key[1]}/{key[2]}/{b}",
                       "truth": norm(lb), "ops": ops}
                if ov is not None:
                    rec["truth_fix"] = norm(lab_fix[b]) if truth_fix[b] is not None else None
                if lab_tt is not None:
                    rec["truth_tt"] = norm(lab_tt[b]) if lab_tt[b] is not None else None
                if hn is not None:
                    he = hn.entries(r.get("src"), r.get("mvt"), r.get("voice"),
                                    r["bars"][b].get("bar") if b < len(r["bars"]) else None)
                    if he is not None:
                        # homr's bar: the readers' production agreement (pitch level), and
                        # homr right per labelling (with its ties: what homr's score prints)
                        hp = note_set(he, False)
                        ht = note_set(he, True)
                        ops["homr"] = {}
                        for name, op in ops.items():
                            if name == "homr":
                                continue
                            te = tok_entries(per[name][1][b], r["clef"], r["key"])
                            # as reader_job --vote: homr = same notes, homr_t = same notes and
                            # ties (a note tied to the next one, into the next bar included)
                            op["homr"] = te is not None and note_set(te, False) == hp
                            op["homr_t"] = None if te is None else note_set(te, True) == ht

                        def hright(lb_):
                            if lb_ is None:
                                return None
                            le = tok_entries(lb_, r["clef"], r["key"])
                            return le is not None and note_set(le, True) == ht
                        rec["homr_right"] = hright(lb)
                        if ov is not None and truth_fix[b] is not None:
                            rec["homr_right_fix"] = hright(lab_fix[b])
                        if lab_tt is not None and lab_tt[b] is not None:
                            rec["homr_right_tt"] = hright(lab_tt[b])
                        lnt = lab_fix[b] if ov is not None else lb
                        if lnt is not None and (ov is None or truth_fix[b] is not None):
                            le = tok_entries(lnt, r["clef"], r["key"])
                            rec["homr_right_nt"] = le is not None and note_set(le, False) == hp
                out.write(json.dumps(rec, sort_keys=True) + "\n")
                n += 1
    os.replace(a.dump + ".tmp", a.dump)
    print(f"{a.set}: {len(rows)} staves, {n} scored bars -> {a.dump}"
          + (f"; overrides {dict(sorted(ov.applied.items()))}" if ov else "")
          + (f"; text ties {dict(sorted(tstat.items()))}" if btext else ""))


class HomrNBA:
    """homr's reading of the NBA / NBA2 score (work/orch/<mvt>/norm/<src>-homr-<part>.json
    measures through merged/<part>.json, as headread_score.HomrNBA): the raw entries [onset,
    midi, dur, tie, ...] of a row's bar, None where homr has no bar there."""

    def __init__(self, root):
        self.root, self.memo = root, {}

    def entries(self, src, mvt, part, bar):
        k = (src, mvt, part)
        if k not in self.memo:
            nf = os.path.join(self.root, str(mvt), "norm", f"{src}-homr-{part}.json")
            mf = os.path.join(self.root, str(mvt), "merged", f"{part}.json")
            self.memo[k] = None
            if os.path.exists(nf) and os.path.exists(mf):
                mp = json.load(open(mf))["maps"].get(f"{src}-homr-{part}")
                if mp is not None:
                    self.memo[k] = (json.load(open(nf))["measures"], mp)
        v = self.memo[k]
        if v is None or not bar or not 0 < bar <= len(v[1]) or v[1][bar - 1] is None \
                or v[1][bar - 1] >= len(v[0]):
            return None
        return v[0][v[1][bar - 1]]


def note_set(entries, ties):
    """norm measure entries -> frozenset of (onset, midi, dur[, tie]) of the notes (rests out):
    pitch level as reader_job compares with homr; ties=True also the tie to the next note."""
    return frozenset((Fraction(e[0]), e[1], Fraction(e[2])) + ((bool(e[3]),) if ties else ())
                     for e in entries if e[1] is not None)


def tok_entries(toks, clef, key):
    """a bar's tokens -> norm measure entries (reader_tokens.to_measures with the row's clef and
    key), None when the clef cannot be written."""
    from . import reader_tokens as T
    if clef not in T.CLEF_BOTTOM:
        return None
    bars = T.parse(["<bos>"] + list(toks))[3]
    if not bars:
        return []
    return T.to_measures(bars[:1], clef, key)[0][0]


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
    btext = None
    if a.tie_text:
        # approximate tie truth (round 2b): the BWV 248 text's ties on the v3 truth's notes, A's
        # verdicts on top; the held-out prints may tie differently from the text
        from .graph_labels import BwvText
        btext = BwvText(a.tie_text)
    tstat = collections.Counter()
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
                    man = {}
                    if a.manifests:
                        mj = json.load(open(os.path.join(a.manifests, f"m{mvt}-{src}-{v}.json")))
                        man = {b["id"]: b for pg in mj["pages"] + mj.get("empty", []) for b in pg["bars"]}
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
                        if btext is not None and key in man:
                            from .reader_job import homr_bar_ties, text_ties as tt_text
                            hk = homr_bar_ties(man[key]["notes"])
                            rec["homr_t"] = tt_text(hk)
                            tr = rec.get("truth_fix", o["truth"]) if fix is not None else o["truth"]
                            if tr is not None:          # (None: dropped by A, left out anyway)
                                tt = fmt_ties(tr, btext.bar(mvt, v, bar, tr))
                                tstat["tie_known" if tt is not None else "tie_unknown"] += 1
                                if tt is not None:
                                    rec["truth_tt"] = tt
                                    rec["homr_right_tt"] = same_t(ev_read_t(rec["homr_t"]), ev_read_t(tt))
                                else:                    # ties unknown: notes only (as fix)
                                    rec["homr_right_tt"] = rec.get("homr_right_fix", rec["homr_right"])
                        out.write(json.dumps(rec, sort_keys=True) + "\n")
                        n += 1
    os.replace(a.dump + ".tmp", a.dump)
    print(f"{a.set}: {n} bars with a truth -> {a.dump}"
          + (f"; overrides {dict(sorted(ov.applied.items()))}" if ov else "")
          + (f"; text ties {dict(sorted(tstat.items()))}" if btext else ""))


def fmt_ties(truth, tbar):
    """a v3 truth fmt string with the text bar's ties -> reader_job's tie-aware text ("~" after
    a note tied to the next one), or None where the text does not settle every note (no text
    bar, another bar length, not exactly one text note sounding at the note's onset)."""
    from .reader_job import text_ties as tt_text
    if tbar is None:
        return None
    ev = ev_truth_list(truth)
    if ev is None:
        return None
    notes = [x for x in tbar if x[1] is not None]
    out = []
    for on, p, du in ev:
        here = [x for x in notes if x[0] <= on < x[0] + x[2]]
        if len(here) != 1:
            return None
        o_n, _p, d_n, tie = here[0]
        end, ev_end = o_n + d_n, on + du
        out.append((on, p, du, end > ev_end or (end == ev_end and bool(tie))))
    fill = max((x[0] + x[2] for x in tbar), default=None)
    total = sum((du for _o, _p, du in ev_truth_list(truth, rests=True)), Fraction(0))
    if fill is not None and total and fill != total:
        return None
    return tt_text(tuple(sorted(set(out))) or ("R",))


def ev_truth_list(t, rests=False):
    """fmt string -> [(onset, midi, dur)] of the notes (rests too with rests=True)."""
    from .baralign import fmt_to_events
    if t is None:
        return None
    if t == "R":
        return []
    ev = fmt_to_events(t)
    if ev is None:
        return None
    return [(Fraction(o), p, Fraction(du)) for o, p, du, _t in ev if rests or p is not None]


def ev_read_t(s):
    """tie-aware reading text ("on:midi/dur" with "~" when tied) -> frozenset of (on, midi,
    dur, tie)."""
    out = set()
    for tok in (s or "").split():
        if tok == "R":
            continue
        tie = tok.endswith("~")
        on, rest = tok.rstrip("~").split(":")
        p, du = rest.split("/")
        out.add((Fraction(on), int(p), Fraction(du), tie))
    return frozenset(out)


def same_t(r, t):
    """same() with the ties: equal up to one whole-octave shift of the bar."""
    if r == t:
        return True
    if len(r) != len(t) or not r:
        return False
    return any(frozenset((o, p + k, du, ti) for o, p, du, ti in r) == t for k in (-24, -12, 12, 24))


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

def untie(reading):
    """a staves reading without its ties (labelling nt: tie-blind, as reader_job and bwv_score
    compare bars)."""
    return None if reading is None else " ".join(t for t in reading.split() if t != "~")


def truth_of(rec, labels):
    """the bar's truth under a labelling: old, fix (agent A), tt (text ties + A on top), nt (A,
    ties left out on both sides); a labelling the record lacks falls back to fix, then old."""
    if labels == "tt" and "truth_tt" in rec:
        return rec["truth_tt"]
    if labels in ("fix", "tt", "nt") and "truth_fix" in rec:
        t = rec["truth_fix"]
    else:
        t = rec["truth"]
    return untie(t) if labels == "nt" and rec.get("kind") == "staves" else t


def right_of(rec, reader, labels="old"):
    """is the reader's reading of the bar right?  Precomputed flags (rec["right"], e.g. from
    eval_adapt rows) or the reading against the truth."""
    if "right" in rec:
        fl = rec.get("right_fix", rec["right"]) if labels != "old" else rec["right"]
        return bool(fl.get(reader))
    reading = (rec["ops"].get(reader) or {}).get("reading")
    if labels == "nt" and rec.get("kind") == "staves":
        reading = untie(reading)
    if labels == "tt" and rec.get("kind") != "staves" and rec.get("truth_tt") is not None:
        # approximate BWV tie truth: the reader's tie-aware reading (reader_job --vote reading_t)
        rt = (rec["ops"].get(reader) or {}).get("reading_t")
        return rt is not None and same_t(ev_read_t(rt), ev_read_t(rec["truth_tt"]))
    t = truth_of(rec, labels)
    if rec.get("kind") != "staves" and "homr_right" in rec:     # reader_job sets: events
        return reading is not None and same(ev_read(reading), ev_truth(t))
    return reading is not None and reading == t


def homr_right_of(rec, labels="old"):
    if labels == "nt" and "homr_right_nt" in rec:
        return rec["homr_right_nt"]
    if labels == "tt" and "homr_right_tt" in rec:
        return rec["homr_right_tt"]
    if labels in ("fix", "tt") and "homr_right_fix" in rec:
        return rec["homr_right_fix"]
    return rec.get("homr_right")


CONF_BINS = ((0.99, "ge0.99"), (0.9, "0.9-0.99"), (0.5, "0.5-0.9"), (0.0, "lt0.5"))


def score_rule(recs, rule, labels="old"):
    """counts of one rule over one set's records."""
    rule = V.parse_rule(rule) if isinstance(rule, str) else rule
    anchor = rule["all"][0][0]
    c = collections.Counter()
    homr_set = any("homr_right" in r for r in recs)
    if not homr_set and anchor == "homr":
        return {"bars": len(recs), "na": "no homr"}
    for rec in recs:
        if labels != "old" and "truth_fix" in rec and rec["truth_fix"] is None:
            continue                               # dropped by the label check
        if labels == "tt" and "truth_tt" in rec and rec["truth_tt"] is None:
            continue
        ops = dict(rec["ops"])
        if labels == "nt" and rec.get("kind") == "staves":
            # tie-blind agreement between the readers too
            ops = {k: dict(v, reading=untie(v.get("reading"))) for k, v in ops.items()}
        if homr_set and "homr_right" in rec:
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
            if c.get("na"):
                print(f"| {name} | {r} | {c['bars']} | n/a ({c['na']}) | | | | |")
                continue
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
    s.add_argument("--tie-text", default=None,
                   help="checked BWV 248 text dir (graph_labels.BwvText): a third labelling, truth_tt")
    s.add_argument("--homr-nba", default=None,
                   help="work/orch: homr's NBA readings (production agreement, homr right per labelling)")
    s.add_argument("--dump", required=True)
    j = sub.add_parser("job")
    j.add_argument("--set", default="bwv")
    j.add_argument("--dir", required=True)
    j.add_argument("--work", default="/home/tester/git/music/work")
    j.add_argument("--overrides", default=None)
    j.add_argument("--manifests", default=None, help="the jobs' manifests (homr's ties)")
    j.add_argument("--tie-text", default=None, help="checked BWV 248 text dir: approximate tie truth (truth_tt)")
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
    c.add_argument("--labels", choices=("old", "fix", "tt", "nt"), default="old")
    c.add_argument("--out", required=True)
    w = sub.add_parser("sweep")
    w.add_argument("--dump", required=True)
    w.add_argument("--template", required=True)
    w.add_argument("--grid", default="0,0.5,0.8,0.9,0.95,0.98,0.99")
    w.add_argument("--labels", choices=("old", "fix", "tt", "nt"), default="old")
    w.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"staves": staves_dump, "job": job_dump, "rows": rows_dump, "as-reader": as_reader,
     "score": cmd_score, "sweep": cmd_sweep}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
