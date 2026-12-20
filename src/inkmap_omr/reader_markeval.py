#!/usr/bin/env python3
"""Marks on real labelled staves: free (greedy) reading of each strip
against its marks-aware labels (reader_lymarks / reader_orchlabels rows with
"marks" set), 15 Dec 2026.

Per staff the reading is split at its barlines; a staff whose reading has a
different number of bars than the label is counted as such and its bars are
not compared.  Per bar with a truth reading that is trained (forced; a
non-forced bar keeps the label model's own reading):
  notes_right  the events (rest / heads / value / dots / triplet) equal
  all_right    the bar's tokens equal (notes, ties, fermatas, marks)
Flags (vocabulary v6: ?clef ?key ?mr ?rep ?tup, "cannot read this") count
per bar in every compared bar, aligned notes or not (a real label without
flags makes every flag the reader writes a false positive: an upper bound
where the text does not record them).
Marks are compared per event (^, a:st, a:ac, a:te, a:tr, dyn:*, sm, and one
"g" per grace; sf and fz are one class, "dyn:sf/fz", in the marks and in
all_right: editions print the same accent either way, Peters fz where
Breitkopf has sf) where the notes are right, so an event index means the same
note in label and reading:
  tp / fp / fn per mark  -> precision, recall over the aligned bars
  missed_unaligned       label marks in bars whose notes are not right
                         (recall over all label marks counts them as missed)
Output OUT.json; deterministic (sorted rows, greedy decoding).
--staves S.jsonl also writes each staff's reading (id, j, bar counts, tokens),
so models can be compared on the same staves (--pair).

Usage:
  reader_markeval.py --labels DIR[,DIR] --model reader.pt --out OUT.json
                     [--movements movements.json] [--shard K/N] [--threads 1]
  reader_markeval.py --merge OUT.json PART.json ...
  reader_markeval.py --pair --labels DIR --out OUT.json A.jsonl B.jsonl ...
      (scores every model only on staves where all readings have the label's
       bar count)
"""
import argparse
import glob
import json
from fractions import Fraction
import os
import sys
from collections import Counter

from . import reader_tokens as T
from . import reader_real as R


DYN_CLASS = {"sf": "sf/fz", "fz": "sf/fz"}
MARKS_AGNOSTIC = False


def strip_marks(toks):
    """bar tokens without the mark tokens (a:*, dyn:*, sm) and grace notes (g [acc] pP dD)."""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == "g":
            i += 1
            while i < len(toks) and (toks[i] in T.ACCS or (toks[i][0] == "p" and toks[i][1:].lstrip("-").isdigit())):
                i += 1
            if i < len(toks) and toks[i][0] == "d" and toks[i][1:].isdigit():
                i += 1
            continue
        if t.startswith(("a:", "dyn:")) or t == "sm":
            i += 1
            continue
        out.append(t)
        i += 1
    return out



def dyn_class(d):
    return DYN_CLASS.get(d, d)


def norm_bar(toks):
    """bar tokens with sf/fz merged (for all_right)."""
    return [f"dyn:{dyn_class(t[4:])}" if t.startswith("dyn:") else t
            for t in toks]


def bar_flags(toks):
    """the "?" flags (vocabulary v6) among a bar's tokens, e.g. "?clef"."""
    return [t for t in toks if t in T.FLAG_TOKENS]


def ev_marks(e):
    out = []
    if e.get("ferm"):
        out.append("^")
    out += [f"a:{x}" for x in e.get("art") or []]
    if e.get("dyn"):
        out.append(f"dyn:{dyn_class(e['dyn'])}")
    if e.get("small"):
        out.append("sm")
    out += ["g"] * len(e.get("graces") or [])
    return out


def ev_notes(e):
    return (e["kind"], tuple(map(tuple, e.get("heads") or [])), e["value"],
            e.get("dots", 0), e.get("tup", 0))


def split_bars(toks):
    bars, cur = [], []
    for t in toks:
        if t in ("<bos>", "<pad>") or t.startswith(("ctx:", "clef:", "key:",
                                                    "time:")):
            continue
        if t == "<eos>":
            break
        cur.append(t)
        if t == "|":
            bars.append(cur)
            cur = []
    return bars


def compare(lab_bars, rd_bars, truth, st):
    if len(lab_bars) != len(rd_bars):
        st["staves_bar_count_differs"] += 1
        for lb, tr in zip(lab_bars, truth):
            if tr is not None:
                for e in T.parse(lb)[3][0] if T.parse(lb)[3] else []:
                    for m in ev_marks(e):
                        st[f"{m}|missed_unaligned"] += 1
        return
    st["staves_compared"] += 1
    for lb, rb, tr in zip(lab_bars, rd_bars, truth):
        if tr is None:
            continue
        st["bars"] += 1
        le = (T.parse(lb)[3] or [[]])[0]
        re_ = (T.parse(rb)[3] or [[]])[0]
        notes_ok = [ev_notes(e) for e in le] == [ev_notes(e) for e in re_]
        st["bars_notes_right"] += notes_ok
        st["bars_all_right_tokens"] += norm_bar(lb) == norm_bar(rb)
        if MARKS_AGNOSTIC:
            st["bars_all_right"] += norm_bar(strip_marks(lb)) == norm_bar(strip_marks(rb))
        else:
            st["bars_all_right"] += norm_bar(lb) == norm_bar(rb)
        lf, rf = Counter(bar_flags(lb)), Counter(bar_flags(rb))
        for m in set(lf) | set(rf):            # flags count per bar
            tp = min(lf[m], rf[m])
            st[f"{m}|tp"] += tp
            st[f"{m}|fn"] += lf[m] - tp
            st[f"{m}|fp"] += rf[m] - tp
        if not notes_ok:
            for e in le:
                for m in ev_marks(e):
                    st[f"{m}|missed_unaligned"] += 1
            continue
        for a, b in zip(le, re_):
            la, rb_ = Counter(ev_marks(a)), Counter(ev_marks(b))
            for m in set(la) | set(rb_):
                tp = min(la[m], rb_[m])
                st[f"{m}|tp"] += tp
                st[f"{m}|fn"] += la[m] - tp
                st[f"{m}|fp"] += rb_[m] - tp


def summary(st):
    kinds = sorted({k.split("|")[0] for k in st if "|" in k})
    out = {}
    for m in kinds:
        tp, fp, fn = st[f"{m}|tp"], st[f"{m}|fp"], st[f"{m}|fn"]
        mu = st[f"{m}|missed_unaligned"]
        out[m] = {"tp": tp, "fp": fp, "fn": fn, "missed_unaligned": mu,
                  "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                  "recall_aligned": round(tp / (tp + fn), 4) if tp + fn else None,
                  "recall_all": round(tp / (tp + fn + mu), 4)
                  if tp + fn + mu else None}
    b = st["bars"]
    return {"marks": out, "bars": b,
            "notes_right": round(st["bars_notes_right"] / b, 4) if b else None,
            "all_right": round(st["bars_all_right"] / b, 4) if b else None,
            "all_right_tokens": round(st["bars_all_right_tokens"] / b, 4) if b else None,
            "counts": dict(sorted((k, v) for k, v in st.items() if "|" not in k))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--labels")
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--movements", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--merge", nargs="*")
    ap.add_argument("--staves", default=None)
    ap.add_argument("--pair", nargs="*")
    ap.add_argument("--marks-agnostic", choices=("on", "off"), default="off",
                    help="on: all_right without mark tokens on both sides (labels that cannot hold marks, "
                    "e.g. marks-agnostic rows made by reader v4: every staccato or dynamic a marks reader "
                    "writes would make the bar wrong); the all-tokens figure stays as all_right_tokens")
    ap.add_argument("--no-flags", action="store_true",
                    help="decode with the flag tokens of vocabulary v6 "
                    "switched off (output bias -1e9): the notes and marks "
                    "a flag-trained reader reads without its flags")
    ap.add_argument("--fermata-arc", choices=("on", "off"), default="on",
                    help="ink_fermata arc check of the reading (17 Dec 2026): a ^ in a bar "
                    "with script ink but no fermata arc becomes ?^ (uncertain, not scored "
                    "as a fermata); the raw reading stays in the staves file as rd_raw")
    ap.add_argument("--ctx", choices=("given", "unknown"), default="given",
                    help="given: the movement's metre is the reader's first token (with "
                    "--movements); unknown: ctx:? as in read (reader_job), which never knows it")
    ap.add_argument("--repair-bar-q", choices=("movement", "label", "none"), default="movement",
                    help="with --ctx unknown: the bar length the repairs measure a bar by where the "
                    "reading names no metre: the movement's (as read's usual bar length of the "
                    "part), label (the metre the row's label forces: one movement holding a whole work) or "
                    "none (the repairs act only where a time signature is read)")
    ap.add_argument("--run-repair", choices=("on", "off"), default="on",
                    help="ink_heads.repair_runs and repair_32nds on the reading (17 Dec 2026): a "
                    "repeated run one note short (one more detector head, bar one run note short) "
                    "gets the missing note; an overfull bar that fills when exactly one choice of "
                    "16ths is halved gets them as 32nds; the raw reading stays as rd_raw")
    a = ap.parse_args()
    global MARKS_AGNOSTIC
    MARKS_AGNOSTIC = a.marks_agnostic == "on"
    if a.pair:
        return pair(a)
    if a.merge:
        st = Counter()
        for f in a.merge:
            st.update(json.load(open(f))["raw"])
        json.dump({"raw": dict(sorted(st.items())), **summary(st)},
                  open(a.out, "w"), indent=1, sort_keys=True)
        print(json.dumps(summary(st), indent=1, sort_keys=True))
        return
    import torch
    from .reader_model import load, strip_input
    from .reader_eval import read_strip
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    if a.no_flags:
        fid = [T.TOK[t] for t in T.FLAG_TOKENS
               if T.TOK[t] < model.out.bias.shape[0]]
        model.out.bias[fid] = -1e9
    movements = json.load(open(a.movements)) if a.movements else {}
    k, n = (int(x) for x in a.shard.split("/"))
    rows = load_rows(a.labels)
    st = Counter()
    sf = open(a.staves, "w") if a.staves else None
    import numpy as np
    for i, r in enumerate(rows):
        if i % n != k:
            continue
        z = np.load(R.strip_file(r["_dir"], r["id"]))
        x = strip_input(z[f"m{r['j']}"], z[f"g{r['j']}"], mode_in)
        prefix = R.ctx_prefix(model, movements, r["mvt"]) if movements \
            else None
        bar_q = None
        if a.repair_bar_q == "label":
            # the metre the labeller forced (reader_n9 --time-from-fill: per unit), standing in for
            # read's usual bar length of the part
            ct = next((T.VOCAB[t] for t in r["sets"]["truth"]["ids"]
                       if T.VOCAB[t].startswith("ctx:") and "/" in T.VOCAB[t]), None)
            if ct:
                num, den = (int(x) for x in ct[4:].split("/"))
                bar_q = Fraction(4 * num, den)
        if a.ctx == "unknown" and prefix is not None:
            # as read (reader_job): the reader is not told the metre; the repairs get the
            # movement's bar length, standing in for read's usual bar length of the part
            t_ = (movements.get(str(r["mvt"])) or {}).get("time", "?")
            if "/" in t_ and bar_q is None:
                num, den = (int(x) for x in t_.split("/"))
                bar_q = Fraction(4 * num, den)
            prefix = [T.TOK["ctx:?"]]
        rd = read_strip(model, x, "cpu", prefix=prefix)
        n_v = model.cfg.get("n_vocab", len(T.VOCAB))
        rt = [T.VOCAB[t] for t in rd["ids"] if t < n_v]
        raw, ferm, rep = rt, [], []
        if a.run_repair == "on":
            from .ink_heads import repair_runs, repair_32nds
            bq = bar_q if a.repair_bar_q in ("movement", "label") else None
            rt, rep = repair_runs(rt, z[f"m{r['j']}"], bar_q=bq)
            st["runs_repaired"] += len(rep)
            rt, rep32 = repair_32nds(rt, bar_q=bq)
            st["b32_repaired"] += len(rep32)
            rep = rep + [(e[0], None, None) for e in rep32]
        if a.fermata_arc == "on" and "^" in rt:
            from .ink_fermata import check
            rt, ferm = check(rt, z[f"m{r['j']}"])
            st["fermata_demoted"] += sum(1 for f_ in ferm if not f_["kept"])
        lab_bars, truth = label_bars(r)
        rb = split_bars(rt)
        compare(lab_bars, rb, truth, st)
        if sf:
            row = {"id": r["id"], "j": r["j"], "src": r.get("src"), "unit": r.get("unit"),
                   "n_lab": len(lab_bars),
                   "n_rd": len(rb), "rd": rt}
            if ferm:
                row["fermata_arc"] = ferm
            if rep:
                row["runs_repaired"] = [e[0] for e in rep]
            if raw != rt:
                row["rd_raw"] = raw
            sf.write(json.dumps(row) + "\n")
    if sf:
        sf.close()
    json.dump({"raw": dict(sorted(st.items())), **summary(st)},
              open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps(summary(st), sort_keys=True))


def label_bars(r):
    s = r["sets"]["truth"]
    lt = [T.VOCAB[t] for t in s["ids"]]
    fo = s.get("forced") or [True] * len(s["spans"])
    # a bar is scored only where it is trained (reader_real.bar_weight): a
    # non-forced bar keeps the label model's own reading, not a text
    return ([lt[lo:hi + 1] for lo, hi in s["spans"]],
            [b["truth"] if f else None for b, f in zip(r["bars"], fo)])


def load_rows(labels):
    rows = []
    for d in labels.split(","):
        for f in sorted(glob.glob(os.path.join(d, "labels-*of*.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                if r.get("marks"):
                    r["_dir"] = d
                    rows.append(r)
    rows.sort(key=lambda r: (r["id"], r["j"]))
    return rows


def pair(a):
    """Score each model's staves file on the staves every model reads with
    the label's bar count (same bars for all)."""
    # (src, id, j): with several prints in --labels the rows share page ids (p-001 ...)
    rows = {(r.get("src"), r["id"], r["j"]): r for r in load_rows(a.labels)}
    reads = []
    for f in a.pair:
        d = {}
        for line in open(f):
            x = json.loads(line)
            d[(x.get("src"), x["id"], x["j"])] = x
        reads.append(d)
    keys = sorted(k for k in rows
                  if all(k in d and d[k]["n_rd"] == d[k]["n_lab"]
                         for d in reads))
    out = {"staves_common": len(keys),
           "staves_all": len(rows),
           "bar_count_differs": {f: sum(1 for x in d.values()
                                        if x["n_rd"] != x["n_lab"])
                                 for f, d in zip(a.pair, reads)}}
    for f, d in zip(a.pair, reads):
        st = Counter()
        for k in keys:
            lb, tr = label_bars(rows[k])
            compare(lb, split_bars(d[k]["rd"]), tr, st)
        out[f] = summary(st)
    json.dump(out, open(a.out, "w"), indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
