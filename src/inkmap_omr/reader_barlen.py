#!/usr/bin/env python3
"""Bar-length check of real labels (reader_n9 / reader_petersmarks rows),
15 Dec 2026.

The Haydn labels carry text bars that do not fill the bar (mostly runs of
repeated notes miscounted by homr in both prints, so the witnesses agree on
the error).  This check does not depend on homr: per staff the reference
length is the most common length of its label bars (a strict majority over
the next length, at least two bars; a bar that is a single rest counts as
full and is not used for the reference).  A trained bar (truth set and
forced, as reader_real.bar_weight) is
  ok           its events add up to the reference
  edge_short   first or last bar of the strip and shorter (pickup / split bar)
  unchecked    voices or an unknown value: the check cannot tell
  len          anything else: truth -> None, bar["len_why"] = "LEN/REF"
Staves without a reference keep their bars (counted as rows_no_ref).
Rows, tokens and spans are otherwise unchanged, so a bar set to None is
simply not trained (reader_real.bar_weight) and not scored (reader_markeval).

Usage: reader_barlen.py LABELS_DIR OUT_DIR   (writes OUT_DIR/barlen-stat.json,
       links OUT_DIR/strips; deterministic)
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from fractions import Fraction as F

from . import reader_tokens as T


def bar_events(bar):
    return (T.parse(bar)[3] or [[]])[0]


def bar_len(bar):
    """Sum of the bar's event lengths (whole note = 1), "rest" for a bar that
    is one rest (any printed value fills the bar), None if not computable."""
    ev = bar_events(bar)
    if not ev:
        return None
    if len(ev) == 1 and ev[0]["kind"] == "rest":
        return "rest"
    s = F(0)
    for e in ev:
        if e.get("voice"):
            return None
        v = e.get("value")
        if not isinstance(v, int) or v <= 0:
            return None
        d = F(1, v) * (2 - F(1, 2 ** e.get("dots", 0)))
        if e.get("tup"):
            d *= F(2, 3)
        s += d
    return s


def reference(lens):
    c = Counter(x for x in lens if isinstance(x, F))
    if not c:
        return None
    top = c.most_common(2)
    if top[0][1] < 2 or (len(top) > 1 and top[1][1] == top[0][1]):
        return None
    return top[0][0]


def check_row(r, st):
    s = r["sets"]["truth"]
    toks = [T.VOCAB[i] for i in s["ids"]]
    bars = [toks[lo:hi + 1] for lo, hi in s["spans"]]
    lens = [bar_len(b) for b in bars]
    ref = reference(lens)
    fo = s.get("forced") or [True] * len(bars)
    trained = [i for i, b in enumerate(r["bars"])
               if b["truth"] is not None and fo[i]]
    if ref is None:
        st["rows_no_ref"] += 1
        st["bar:no_ref"] += len(trained)
        return
    n = len(bars)
    for i in trained:
        x = lens[i]
        if x is None:
            why = "unchecked"
        elif x == "rest" or x == ref:
            why = "ok"
        elif i in (0, n - 1) and x < ref:
            why = "edge_short"
        else:
            why = "len"
            r["bars"][i]["truth"] = None
            r["bars"][i]["len_why"] = f"{x}/{ref}"
        st[f"bar:{why}"] += 1
        if r.get("marks"):
            st[f"marks_bar:{why}"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st = Counter()
    for f in sorted(glob.glob(os.path.join(a.labels, "labels-*of*.jsonl"))):
        with open(os.path.join(a.out, os.path.basename(f)), "w") as fo:
            for line in open(f):
                r = json.loads(line)
                st["rows"] += 1
                check_row(r, st)
                fo.write(json.dumps(r, sort_keys=True) + "\n")
    o_ = os.path.join(a.out, "strips")
    s_ = os.path.join(a.labels, "strips")
    if os.path.isdir(s_) and not os.path.exists(o_):
        os.symlink(os.path.realpath(s_), o_)
    out = {"stat": dict(sorted(st.items()))}
    json.dump(out, open(os.path.join(a.out, "barlen-stat.json"), "w"),
              indent=1, sort_keys=True)
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
