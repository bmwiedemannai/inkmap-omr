#!/usr/bin/env python3
"""Marks-aware reader labels of the Peters full score (Die Schoepfung), 15 Dec 2026.

Input: reader_n9 labels of the Peters staves (notes from the Peters text, odd pages; rows marks-agnostic)
and the marks layer of that text (work/hay/rd/marks/marks.py OUT: marks.jsonl, witness-only.jsonl).
homr reads marks well where it reads one (seeded samples 15 Dec: agreed marks 14/14-15/15 right) but misses
many (staccato: 6 of 10 reader-only bars looked at were dots homr missed), so a bar's marks are taken as
known only where nothing says a mark is missing:

  every Peters mark of the bar (ties, slurs, voltas, repeats aside) has use "keep" (sampled kind/status)
  and a reader token: fermata -> ^, staccato -> a:st, trill -> a:tr, dynamic pp p mf f ff fz sf -> dyn:X;
  grace (homr gives no value), accent / turn / mordent (review), tenuto, tremolo, fp / sfz ... -> unknown
  no witness-only mark of a marks kind in the bar (Breitkopf has one Peters lacks: a possible homr miss)
  every mark onset hits one event of the label (one voice, no grace in the label)
  --reads: the free reading of a second reader (reader_markeval --staves) has no mark the bar lacks
           (a dot homr missed and the reader sees); a staff whose reading has another bar count is left
           marks-agnostic (no bar-wise check possible)

Only the forced bars (the labeller's targets, the bars reader_real.bar_weight trains) are looked at.
Known bars get the marks written into their tokens (reader_lymarks.rewrite_bar); unknown bars of a
marks-aware row get truth None (no loss; the strip is still read through them).  A row with no known bar
stays as it was (marks-agnostic).  Rows: "marks": "peters"; per bar "marks_why" = known | the reason.

--print bk (Breitkopf score staves, same text): a bar's marks are the score's own homr marks (its glyphs: sf
where Peters prints fz), known only where the score bar was read, its marks equal the Peters marks (kind,
onset; dynamics sf = fz) and the parts witness shows no other mark kind; the reader check as above.

usage: reader_petersmarks.py LABELS_DIR MARKS_DIR OUT_DIR [--reads STAVES.jsonl] [--print bk]
       (MARKS_DIR: marks.jsonl, witness-only.jsonl, and rows.jsonl for --print bk)
Deterministic (sorted files and keys).
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

from . import reader_tokens as T
from .reader_lymarks import rewrite_bar
from .reader_markeval import ev_marks, split_bars

KIND = {"fermata": "ferm", "staccato": "st", "trill": "tr"}
IGNORE = {"tie", "slur", "volta", "repeat", "breath"}
MARK_KINDS = {"fermata", "staccato", "accent", "tenuto", "trill", "tremolo", "mordent", "turn", "grace",
              "dynamic"}


def unit0(u):
    return u.split("#")[0]


def load_marks(md):
    """(part, text bar, unit) -> [mark]; witness-only (part, bar, unit) -> [kind]."""
    marks, wit = defaultdict(list), defaultdict(list)
    for line in open(os.path.join(md, "marks.jsonl")):
        m = json.loads(line)
        marks[(m["part"], m["bar"], unit0(m["unit"]))].append(m)
    p = os.path.join(md, "witness-only.jsonl")
    if os.path.exists(p):
        for line in open(p):
            m = json.loads(line)
            wit[(m["part"], m["bar"], unit0(m["unit"]))].append(m["k"].split(":")[0])
    return marks, wit


def bar_marks(ms, wk):
    """-> ([[onset, kind]], None) or (None, reason)."""
    out = []
    for k in sorted(wk):
        if k in MARK_KINDS:
            return None, f"witness_only:{k}"
    seen = set()
    for m in sorted(ms, key=lambda m: (m["k"], str(m.get("o")), str(m.get("v")), m.get("m") or 0)):
        k = m["k"]
        if k in IGNORE:
            continue
        if m.get("use") != "keep":
            return None, f"use:{k}:{m.get('use')}"
        if k == "dynamic":
            v = m.get("v")
            if v not in T.DYNS:
                return None, f"dyn_no_token:{v}"
            kk = f"dyn:{v}"
        elif k in KIND:
            kk = KIND[k]
        else:
            return None, f"no_token:{k}"
        x = (str(m.get("o")), kk, m.get("m") if m.get("scope") == "note" else None)
        if x in seen:             # the same mark on both halves of a split staff
            continue
        seen.add(x)
        out.append([str(m["o"]), kk])
    return out, None


DYN_SAME = {"sf": "fz", "sfz": "fz", "fz": "fz", "sffz": "fz"}


def load_rows_bk(md):
    """(part, text bar) -> the marks layer's row (Peters marks, witness marks per bar)."""
    out = {}
    for line in open(os.path.join(md, "rows.jsonl")):
        r = json.loads(line)
        out[(r["part"], r["bar"])] = r
    return out


def bar_marks_bk(row):
    """--print bk: the Breitkopf score's own marks of the bar, known only where homr read the score bar and its
    marks equal the Peters marks (kind and onset; dynamics as marks.py compares them, sf = fz) and the parts
    witness has no mark kind the score lacks -> ([[onset, kind]], None) or (None, reason)."""
    if row is None or row.get("peters") is None:
        return None, "no_peters_row"
    w0 = row["wit"]["0"]
    sc = w0.get("score")
    if sc is None:
        return None, "score_not_read"

    def sig(m):
        if m["k"] in IGNORE or m["k"] == "hairpin":
            return None
        if m["k"] == "dynamic":
            return ("dynamic", str(m.get("o")), DYN_SAME.get(m.get("v"), m.get("v")))
        return (m["k"], str(m.get("o")))
    ps = Counter(x for x in map(sig, row["peters"]) if x)
    ss = Counter(x for x in map(sig, sc) if x)
    if ps != ss:
        return None, "score_differs"
    pa = w0.get("parts")
    if pa is not None:
        extra = sorted({m["k"] for m in pa if sig(m)} - {m["k"] for m in sc})
        if extra:
            return None, f"parts_extra:{extra[0]}"
    out, seen = [], set()
    for m in sorted(sc, key=lambda m: (m["k"], str(m.get("o")), str(m.get("v")))):
        if not sig(m):
            continue
        if m["k"] == "dynamic":
            if m.get("v") not in T.DYNS:
                return None, f"dyn_no_token:{m.get('v')}"
            kk = f"dyn:{m['v']}"
        elif m["k"] in KIND:
            kk = KIND[m["k"]]
        else:
            return None, f"no_token:{m['k']}"
        if (str(m["o"]), kk) not in seen:
            seen.add((str(m["o"]), kk))
            out.append([str(m["o"]), kk])
    return out, None


def dyn_kind(m):
    return "dyn" if m.startswith("dyn:") else m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("marks")
    ap.add_argument("out")
    ap.add_argument("--reads", default=None)
    ap.add_argument("--print", dest="prt", default="pfs", choices=["pfs", "bk"],
                    help="bk: Breitkopf score staves, marks from the score's own reading (bar_marks_bk)")
    a = ap.parse_args()
    marks, wit = load_marks(a.marks)
    bkrows = load_rows_bk(a.marks) if a.prt == "bk" else None
    reads = {}
    if a.reads:
        for line in open(a.reads):
            x = json.loads(line)
            reads[(x["id"], x["j"])] = x
    os.makedirs(a.out, exist_ok=True)
    st, mk = Counter(), Counter()
    for f in sorted(glob.glob(os.path.join(a.labels, "labels-*of*.jsonl"))):
        fo = open(os.path.join(a.out, os.path.basename(f)), "w")
        for line in open(f):
            r = json.loads(line)
            r.pop("marks", None)
            s = r["sets"]["truth"]
            toks = [T.VOCAB[i] for i in s["ids"]]
            rd_bars = None
            if a.reads:
                x = reads.get((r["id"], r["j"]))
                if x is None:
                    st["rows_no_reading"] += 1
                else:
                    rd_bars = split_bars(x["rd"])
                    if len(rd_bars) != len(s["spans"]):
                        rd_bars = None
                        st["rows_reading_bar_count_differs"] += 1
                if rd_bars is None:
                    st["rows_agnostic"] += 1
                    fo.write(json.dumps(r, sort_keys=True) + "\n")
                    continue
            nt = list(toks[:s["spans"][0][0]]) if s["spans"] else []
            spans, nb_known, new_bars = [], 0, []
            for bi, (lo, hi) in enumerate(s["spans"]):
                b = dict(r["bars"][bi])
                bt = toks[lo:hi + 1]
                nb, why = bt, None
                if b["truth"] is None or not s["forced"][bi]:
                    why = "no_truth"          # context only (reader_real.bar_weight trains forced bars)
                else:
                    if bkrows is not None:
                        ml, why = bar_marks_bk(bkrows.get((r["voice"], b["bar"] - 1)))
                    else:
                        key = (r["voice"], b["bar"] - 1, unit0(r["unit"]))
                        ml, why = bar_marks(marks.get(key, []), wit.get(key, []))
                    if why is None:
                        nb = rewrite_bar(bt, ml)
                        if nb is None:
                            nb, why = bt, "onset_miss_or_voices"
                    if why is None and rd_bars is not None:
                        rb = rd_bars[bi]
                        le = (T.parse(nb)[3] or [[]])[0]
                        re_ = (T.parse(rb)[3] or [[]])[0]
                        # a dynamic counts by presence: the reader reading sf as p/f is its
                        # own error, not a mark the label lacks
                        lc = Counter(dyn_kind(m) for e in le for m in ev_marks(e))
                        rc = Counter(dyn_kind(m) for e in re_ for m in ev_marks(e))
                        extra = sorted(m for m in rc if rc[m] > lc[m])
                        if extra:
                            nb, why = bt, "reader_extra:" + extra[0]
                    if why is None:
                        why = "known"
                        nb_known += 1
                        for _o, k in ml:
                            mk[k] += 1
                        mk["bars_known"] += 1
                        mk["bars_known_no_mark"] += not ml
                    else:
                        b["truth"] = None
                st[f"bar:{why.split(':')[0]}"] += 1
                if why != "known" and why != "no_truth":
                    st[f"why:{why}"] += 1
                b["marks_why"] = why
                new_bars.append(b)
                spans.append([len(nt), len(nt) + len(nb) - 1])
                nt += nb
            if not nb_known:
                st["rows_no_known_bar"] += 1
                fo.write(json.dumps(r, sort_keys=True) + "\n")
                continue
            nt += toks[s["spans"][-1][1] + 1:] if s["spans"] else []
            ns = dict(s)
            ns["ids"] = [T.TOK[t] for t in nt]
            ns["spans"] = spans
            r["sets"] = {"truth": ns}
            r["bars"] = new_bars
            r["marks"] = "peters"
            st["rows_marks_aware"] += 1
            fo.write(json.dumps(r, sort_keys=True) + "\n")
        fo.close()
    o_ = os.path.join(a.out, "strips")
    s_ = os.path.join(a.labels, "strips")
    if os.path.isdir(s_) and not os.path.exists(o_):
        os.symlink(os.path.realpath(s_), o_)
    out = {"stat": dict(sorted(st.items())), "marks_known": dict(sorted(mk.items()))}
    json.dump(out, open(os.path.join(a.out, "petersmarks-stat.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
