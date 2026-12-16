#!/usr/bin/env python3
"""A second reader confirms the first one's agreement with homr (16 Dec 2026).

The reading and confidence stay the first reader's; a bar counts as agreed only
when the second reader, run on the same manifest and maps, agrees with homr as
well.  Errors the first reader shares with homr (one note or a rhythm slip
both make, a bar read a clef off) are caught where the second reader, trained
differently, does not make them too.

Measured (m7s0 first, reader v4 second, detector v9gen2):
  BWV 248 held-out (bga + sibley, m. 1/5/12/23): wrong among agreed
    m7 9/1113, v4 5/1086, confirmed 3/1064
  Vivaldi Gloria, Ricordi m. 1/2/12 (checked text, not used to make the
    rule): m7 5/595, v4 3/571, confirmed 2/553
  Both sets: 0.82 / 0.48 / 0.31 % wrong among agreed; the price is more
    review: homr-right bars marked m7 97, v4 137, confirmed 179 (of 1,791)
Every bar carries "confirm": the second reader's agrees (None where it has no
reading of the bar: then the bar is not agreed, reason "confirm_missing"), and
where it has one "confirm_fill_ok", its own fill check.  The risk model takes
its signs from these two (omr-service risk.load_reader "risk"): the confirmed
word as the sign left more wrong bars unmarked (Ricordi 13 vs 6 at the shipped
threshold, log of 16 Dec 2026).
A bar the first reader agrees on but whose own reading does not fill the metre
is not agreed either (reason "fill_bad"): on the held-out sets 6 Ricordi bars,
2 of them wrong (a missed augmentation dot, a breve read as a whole note, which
homr and both readers shared), and 16 BWV bars, none wrong (spot check of 16 Dec
2026).
Deterministic: a pure function of the two files.

Usage: reader_confirm.py FIRST.json SECOND.json --out OUT.json
"""
import argparse
import json
import os


def confirm(first, second):
    """first, second: reader_job outputs -> the first with confirmed agrees."""
    sb = second["bars"]
    bars = {}
    for k, b in first["bars"].items():
        s = sb.get(k)
        c = None if s is None else bool(s["agrees"])
        nb = dict(b, confirm=c)
        if s is not None:
            nb["confirm_fill_ok"] = s.get("fill_ok")   # the second reader's own fill check
        if b["agrees"] and not c:
            nb["agrees"] = False
            nb["why"] = "confirm_missing" if c is None else "confirm_differs"
        elif b["agrees"] and b.get("fill_ok") is False:
            # the readers agree with homr on a bar that does not fill the metre: a
            # length all three got wrong (a missed dot, a breve as a whole note)
            nb["agrees"] = False
            nb["why"] = "fill_bad"
        bars[k] = nb
    out = dict(first, bars=dict(sorted(bars.items())))
    out["confirm_model"] = second.get("model")
    out["confirm_model_sha256"] = second.get("model_sha256")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.first, encoding="utf-8") as f:
        first = json.load(f)
    with open(a.second, encoding="utf-8") as f:
        second = json.load(f)
    out = confirm(first, second)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
