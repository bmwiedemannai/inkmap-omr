#!/usr/bin/env python3
"""Unexplained ink on a staff strip (16 Dec 2026): layer 1 of "tell us when
there is a symbol we cannot read".  No training: the detector's maps (32
classes, labels v5) already sort every ink pixel into a class, and some
classes are catch-alls an unknown sign lands in (script, breathe, dynamic,
other structure, other accidental, text) or the detector calls it paper.
The reader's tokens say what it took from each bar; ink the reading does not
account for is reported with its place, size and reason, for a more capable
reader.

Per strip (staff centre at mid height, staff space = height / 16):
  bars       barline columns (classes 26-28 across the staff) cut the strip
             into bars; matched to the reading's bars only when the counts
             agree (else every item gets bar None and the staff the reason
             bars_mismatch)
  dynamic    letter groups of class 9 (components less than 0.6 space apart);
             a bar with more groups than dyn: tokens -> dynamic_extra, a
             group much wider than its token (fp read as f) -> dynamic_wider;
             wide thin groups are hairpins (no token, not reported)
  script     class 7/8 groups: more than the bar's a:*/^ tokens ->
             script_extra; breathe (8) has no token -> breathe
  structure  class 10 away from the staff start (brace, bracket) -> structure
  accidental class 4 (double sharp, other signs) -> accidental_other
  paper ink  dark pixels the detector calls paper with confidence ->
             unclassified (specks below the size floor are left out)
Text (class 11) is counted but not reported: words are the OCR layer's.
Not this staff's or not a sign (each rule from an eye check of flagged
items on the Peters / Breitkopf Haydn held-out strips):
  neighbours  dynamics between this staff and the one above are the upper
              staff's; other items go to the nearer staff; dynamics/text
              more than 2.5 spaces above the top line are the staff above's
  start       nothing in the first 3 spaces (system bracket hooks)
  words       dynamic/script next to text; a row of 4+ dynamic groups with
              one wider than 4 spaces (italic lyrics); lyric punctuation
              within 2 spaces of a word; thin dashes more than 3.5 spaces
              from the centre (hyphens); script touching a dynamic (fz)
  tuplets     one small dynamic or script group per tuplet of the reading
  at a note   script counts only with note ink (head, stem, beam, flag)
              within 1 space beside and 1.5 above/below it, outside the
              staff only on the staff's side (dots over the notes of the
              staff below are that staff's); script wider than 2.4 spaces
              is a line piece (hairpin, slur)
v0 (16 Dec 2026, m5s0 readings): bars with a sign without token flagged
19 of 24 (fp 13/17, grace 4/4, tremolo 2/2, turn 0/1); bars where the
reading misses a labelled mark 111 of 159; bars whose marks the label
knows and the reading has, flagged: Peters 23 %, Breitkopf 9 %; NBA (marks
not known per bar) 4 % of all bars.  An eye check of flagged scripts found
about a quarter real (staccatos, fermatas, tremolo slashes the reading
lacks), the rest lyrics, word pieces and hairpin fragments.
v10 (16 Dec 2026, rule "at a note", m7s0 readings; v8 rules on the same
readings in brackets): plain bars flagged Peters 12.8 % (23.2), Breitkopf
6.9 % (9.5), NBA 2.5 % (4.0) of all bars; script items in plain Peters bars
175 (599); targets 20/24 (21/24: the lost one, a grace bar, was a speck in
the staff, not the grace note); missed-mark bars 70/123 (82/123).  An eye
check of 24 remaining plain Peters scripts: about a third staccato dots at
this staff's notes that the label lacks (the label is not the truth for
staccatos), the rest clef, slur and letter pieces.
Every item carries kind, why, box (strip pixels) and area in space units.
Deterministic: fixed thresholds, no randomness, sorted output.

Usage:
  reader_unexplained.py --labels DIR[,DIR] --staves READ.jsonl --out OUT.json
                        [--items ITEMS.jsonl] [--shard K/N]
      READ.jsonl: reader_markeval --staves output (the reading of every
      labelled strip).  OUT.json: per bar, flagged or not against the label's
      marks_why: bars with a sign the vocabulary lacks ("no_token") are the
      targets; bars where the reading misses a labelled mark count apart;
      every other flagged bar is a false alarm.
"""
import argparse
import json
from collections import Counter

import cv2
import numpy as np

from . import reader_real as R
from . import reader_tokens as T
from .reader_markeval import load_rows, label_bars, split_bars

SCRIPT, BREATHE, DYNAMIC, STRUCT, ACC_OTHER, TEXT = 7, 8, 9, 10, 4, 11
BARLINES = (26, 27, 28)
CONF = 128                 # a class pixel: argmax with probability >= 0.5
INK = 128                  # grey below this is ink
PAPER_SURE = 200           # paper probability >= 0.78 on ink: unclassified
DYN_W = {"p": 1.3, "f": 1.3, "pp": 2.4, "ff": 2.4, "mf": 2.4, "mp": 2.4,
         "fz": 2.1, "sf": 2.1}
WIDER = 1.0                # spaces beyond the token's width: dynamic_wider
NOTE_INK = (2, 3, 13, 14, 16)   # notehead, stem, beam, flag, hollow head
ATTACH_X, ATTACH_Y = 1.0, 1.5   # script within this of note ink (spaces)
SCRIPT_W = 2.4             # wider script ink is a line piece


def components(mask, sp, gap):
    """boxes (x0, y0, x1, y1, area) of the mask's blobs, merged when less
    than gap spaces apart horizontally and overlapping vertically."""
    n, _lab, st, _c = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    boxes = sorted([int(st[i, 0]), int(st[i, 1]),
                    int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3]),
                    int(st[i, 4])] for i in range(1, n))
    out = []
    for b in boxes:
        if out and b[0] - out[-1][2] < gap * sp and \
                b[1] < out[-1][3] and b[3] > out[-1][1]:
            o = out[-1]
            out[-1] = [o[0], min(o[1], b[1]), max(o[2], b[2]),
                       max(o[3], b[3]), o[4] + b[4]]
        else:
            out.append(list(b))
    return out


def bar_edges(cls, sp):
    """x of the barlines (centre of each run of barline columns), the
    system start line (first 3 spaces) left out."""
    h = cls.shape[0]
    c, half = h // 2, int(2 * sp)
    col = np.isin(cls[c - half:c + half], BARLINES).mean(0) >= 0.5
    edges = np.flatnonzero(np.diff(np.r_[0, col.astype(np.int8), 0]))
    xs = [(a + b) // 2 for a, b in zip(edges[::2], edges[1::2])]
    return [x for x in xs if x >= 3 * sp]


def neighbours(cls, sp):
    """y of the bottom line of the staff above and the top line of the
    staff below inside the strip (rows that are staff line over 30 % of the
    width, more than 2.5 spaces from the centre), or None."""
    h = cls.shape[0]
    c = h / 2
    rows = np.flatnonzero((cls == 1).mean(1) >= 0.3)
    up = [y for y in rows if y < c - 2.5 * sp]
    down = [y for y in rows if y > c + 2.5 * sp]
    return (max(up) if up else None), (min(down) if down else None)


def ours(kind, cy, c, sp, up, down):
    """does an item at height cy belong to this staff?  Dynamics stand
    under their staff: one between this staff and the one above is the
    upper staff's.  Other items go to the nearer staff (edge to edge)."""
    top, bot = c - 2 * sp, c + 2 * sp
    if kind in ("dynamic", "text") and cy < top - 2.5 * sp:
        return False        # far above: the lyrics / words of the staff above
    if up is not None and cy < top:
        if kind in ("dynamic", "text"):
            return False
        if top - cy > cy - up:
            return False
    if down is not None and cy > bot:
        if kind in ("dynamic", "text"):
            return True if cy < down else False
        if cy - bot > down - cy:
            return False
    return True


def ink_items(maps, grey):
    """the catch-class and paper-ink items of one strip, with the bar
    edges: (items, edges, sp)."""
    h, w = grey.shape
    sp = h / 16.0
    cls = maps.argmax(0)
    conf = maps.max(0)
    sure = conf >= CONF
    ink = grey < INK
    zone = np.zeros_like(ink)
    zone[int(h / 2 - 6 * sp):int(h / 2 + 6 * sp)] = True
    up, down = neighbours(cls, sp)
    items = []

    def add(kind, mask, gap, min_area, xmin=3.0):
        for x0, y0, x1, y1, area in components(mask & zone, sp, gap):
            if area < min_area * sp * sp or x0 < xmin * sp:
                continue
            if not ours(kind, (y0 + y1) / 2, h / 2, sp, up, down):
                continue
            items.append({"kind": kind, "box": [x0, y0, x1, y1],
                          "area": round(area / (sp * sp), 2),
                          "w": round((x1 - x0) / sp, 2),
                          "h": round((y1 - y0) / sp, 2),
                          "fill": round(area / max(1, (x1 - x0) * (y1 - y0)),
                                        2)})

    add("dynamic", sure & (cls == DYNAMIC), 0.6, 0.15)
    add("script", sure & (cls == SCRIPT), 0.3, 0.08)
    add("breathe", sure & (cls == BREATHE), 0.3, 0.08)
    add("structure", sure & (cls == STRUCT), 0.3, 0.3, xmin=4.0)
    add("accidental_other", sure & (cls == ACC_OTHER), 0.3, 0.2)
    add("unclassified", ink & (cls == 0) & (maps[0] >= PAPER_SURE), 0.3, 0.5,
        xmin=2.0)
    add("text", sure & (cls == TEXT), 0.8, 0.3, xmin=0.0)
    # letters of a word (lyrics, "cresc.", "dolce") that the detector calls
    # dynamic or script: next to text on the same line -> part of the text
    words = [it["box"] for it in items if it["kind"] == "text"]

    def in_text(b, words, m):
        return any(b[1] < t[3] and b[3] > t[1] and
                   b[0] < t[2] + m * sp and b[2] > t[0] - m * sp
                   for t in words)

    items = [it for it in items if it["kind"] not in ("dynamic", "script")
             or not in_text(it["box"], words, 1.0)]
    # italic words (lyrics) the detector calls dynamic: a row of 4 or more
    # dynamic groups at one height (centres within 0.5 space) with one of
    # them wider than any dynamic (4 spaces; fp is 3.1-3.5) is a line of text
    dyn = [it for it in items if it["kind"] == "dynamic"]
    drop = set()
    for it in dyn:
        cy = (it["box"][1] + it["box"][3]) / 2
        row = [o for o in dyn if abs((o["box"][1] + o["box"][3]) / 2 - cy)
               <= 0.5 * sp]
        if len(row) >= 4 and max(o["w"] for o in row) > 4.0:
            drop.update(id(o) for o in row)
    words += [it["box"] for it in items if id(it) in drop]
    items = [it for it in items if id(it) not in drop]
    # punctuation of the lyrics (commas, hyphens, apostrophes as script):
    # within 2 spaces of a word on its line
    items = [it for it in items if it["kind"] != "script" or
             not in_text(it["box"], words, 2.0)]
    # pieces of a dynamic the detector calls script (the z of fz) and lyric
    # hyphens (thin dashes well outside the staff)
    dyns = [it["box"] for it in items if it["kind"] == "dynamic"]

    def hyphen(it):
        cy = (it["box"][1] + it["box"][3]) / 2
        return it["h"] <= 0.35 and 0.4 <= it["w"] <= 1.6 and \
            abs(cy - h / 2) > 3.5 * sp
    items = [it for it in items if it["kind"] != "script" or
             not (in_text(it["box"], dyns, 0.5) or hyphen(it))]
    # an articulation sits at its note: note ink (head, stem, beam, flag)
    # within ATTACH_X spaces beside and ATTACH_Y above/below the item.
    # Script ink away from every note is lyric punctuation or word pieces
    # the detector leaves out of text; wider than SCRIPT_W it is a line
    # piece (hairpin, slur), not a sign
    note = np.isin(cls, NOTE_INK) & sure

    def attached(b):
        # outside the staff only towards it: the dots over the notes of the
        # staff below (or under those of the staff above) are that staff's
        x0, y0, x1, y1 = b
        lo, hi = y0 - ATTACH_Y * sp, y1 + ATTACH_Y * sp
        if (y0 + y1) / 2 > h / 2 + 2 * sp:
            hi = y1
        elif (y0 + y1) / 2 < h / 2 - 2 * sp:
            lo = y0
        return bool(note[max(0, int(lo)):int(hi) + 1,
                         max(0, int(x0 - ATTACH_X * sp)):
                         int(x1 + ATTACH_X * sp) + 1].any())
    items = [it for it in items if it["kind"] != "script" or
             (it["w"] <= SCRIPT_W and attached(it["box"]))]
    return items, bar_edges(cls, sp), sp


def bar_of(x, edges):
    return int(np.searchsorted(edges, x))


def explain(items, edges, sp, rd_bars, w):
    """items -> the reported ones (with "why" and "bar"), and the staff's
    reason when the bars cannot be matched."""
    nb = len(edges) + (1 if w - (edges[-1] if edges else 0) > 2 * sp else 0)
    matched = nb == len(rd_bars)
    out = []
    by_bar = {}
    for it in items:
        cx = (it["box"][0] + it["box"][2]) / 2
        by_bar.setdefault(bar_of(cx, edges), []).append(it)
    for b in sorted(by_bar):
        toks = rd_bars[b] if matched and b < len(rd_bars) else None
        dyn = [t[4:] for t in toks or [] if t.startswith("dyn:")]
        marks = sum(1 for t in toks or [] if t.startswith("a:") or t == "^")
        groups = [it for it in by_bar[b] if it["kind"] == "dynamic"
                  and not (it["w"] > 3.5 and it["fill"] < 0.15)]
        scripts = [it for it in by_bar[b] if it["kind"] == "script"]
        # tuplet numbers (the detector calls a "3" dynamic): one small group
        # per tuplet of the reading is explained
        n_tup = sum(1 for t in toks or [] if t == "t3") // 3
        small = sorted((it for it in groups if it["w"] <= 1.3 and
                        it["h"] <= 1.6),
                       key=lambda it: (it["box"][1] + it["box"][3],
                                       it["box"][0]))   # upper ones first
        k_tup = min(n_tup, max(0, len(groups) - len(dyn)))
        tup_ok = set(id(it) for it in small[:k_tup])
        groups = [it for it in groups if id(it) not in tup_ok]
        # ... or script: the tuplets left explain small extra script groups
        n_left = min(n_tup - len(tup_ok), max(0, len(scripts) - marks))
        ssm = sorted((it for it in scripts if it["w"] <= 1.3 and
                      it["h"] <= 1.6 and it["area"] >= 0.3),
                     key=lambda it: (it["box"][1] + it["box"][3],
                                     it["box"][0]))
        tup_ok |= set(id(it) for it in ssm[:n_left])
        scripts = [it for it in scripts if id(it) not in tup_ok]
        for it in by_bar[b]:
            why = None
            k = it["kind"]
            if k == "dynamic" and id(it) in tup_ok:
                pass
            elif k == "dynamic" and it in groups:
                i = groups.index(it)
                if toks is None:
                    why = "dynamic_unmatched_bar"
                elif i >= len(dyn):
                    why = "dynamic_extra"
                elif it["w"] > DYN_W.get(dyn[i], 2.4) + WIDER:
                    why = "dynamic_wider"
            elif k == "script" and id(it) in tup_ok:
                pass
            elif k == "script":
                if toks is None or scripts.index(it) >= marks:
                    why = "script_extra"
            elif k in ("breathe", "structure", "accidental_other",
                       "unclassified"):
                why = k
            if why:
                out.append(dict(it, why=why, bar=b if matched else None))
    return out, None if matched else "bars_mismatch"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--staves", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", default=None)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k, n = (int(x) for x in a.shard.split("/"))
    reads = {}
    for line in open(a.staves):
        s = json.loads(line)
        reads[(s["id"], s["j"])] = s["rd"]
    st = Counter()
    fi = open(a.items, "w") if a.items else None
    for i, r in enumerate(load_rows(a.labels)):
        if i % n != k or (r["id"], r["j"]) not in reads:
            continue
        z = np.load(R.strip_file(r["_dir"], r["id"]))
        maps, grey = z[f"m{r['j']}"], z[f"g{r['j']}"]
        rd_bars = split_bars(reads[(r["id"], r["j"])])
        lab_bars, _truth = label_bars(r)
        items, edges, sp = ink_items(maps, grey)
        rep, why = explain(items, edges, sp, rd_bars, grey.shape[1])
        st["staves"] += 1
        st["text_items"] += sum(1 for it in items if it["kind"] == "text")
        if why:
            st["staves_" + why] += 1
        if fi:
            fi.write(json.dumps({"id": r["id"], "j": r["j"], "staff": why,
                                 "items": rep}, sort_keys=True) + "\n")
        if why or len(lab_bars) != len(rd_bars):
            st["staves_not_scored"] += 1
            continue
        flagged = Counter(it["bar"] for it in rep)
        for b, lb in enumerate(lab_bars):
            mw = (r["bars"][b].get("marks_why") or "") if b < len(r["bars"]) \
                else ""
            lm = Counter(t for t in lb if t.startswith(("a:", "dyn:")) or
                         t == "^")
            rm = Counter(t for t in rd_bars[b] if t.startswith(("a:", "dyn:"))
                         or t == "^")
            if "no_token" in mw:
                cat = "target"
            elif mw != "known":
                cat = "marks_unknown"       # the label does not say
            elif lm - rm:
                cat = "reader_missed_mark"
            else:
                cat = "plain"
            f = flagged.get(b, 0) > 0
            st[f"bars_{cat}"] += 1
            st[f"bars_{cat}_flagged"] += f
            if f:
                for it in rep:
                    if it["bar"] == b:
                        st[f"why_{cat}|{it['why']}"] += 1
            if cat == "target":
                st[f"target|{mw}|{'flagged' if f else 'missed'}"] += 1
    if fi:
        fi.close()
    json.dump(dict(sorted(st.items())), open(a.out, "w"), indent=1)
    print(json.dumps(dict(sorted(st.items())), indent=1))


if __name__ == "__main__":
    main()
