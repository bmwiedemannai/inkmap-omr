#!/usr/bin/env python3
"""E11c reader: real staves of the N9 print corpus as fine-tune data.

The N9 registration (partitur scripts/print_register.py) places homr's staff-systems of a
print on the checked BWV 248 text: per unit the movement, part, transposition and per bar
the truth bar and a status (match, omr_error, tie_only, differ, unmapped). This turns that
into reader labels in the row format of reader_real.py labels, so reader_finetune.py trains
on them unchanged (--real OUT:truth):

  - the page's detector maps and staff strips come from `reader-real strips` (OUT of that
    step = --strips; pages-*.jsonl gives each strip's height on the page);
  - a unit is matched to the strip whose centre is nearest the median height of its notes
    (within 2.5 staff spaces; homr's note positions, from its MusicXML);
  - the reader reads the strip freely; its bars are aligned with the unit's truth bars
    (baralign.align), the octave shift (truth = written + shift: transposing parts by
    whole octaves, clef octaves) from the aligned notes;
  - target of a bar: the truth (sounding notes, ties joined, rests filled) where the
    registration says the print has the truth text (match, omr_error, tie_only) and the
    bar fills the metre; no target (weight 0, the reader writes it freely) for differ /
    unmapped bars, pickups and bars the automaton cannot write (chords);
  - rows are written next to the strips (OUT defaults to --strips: reader_real.strip_file
    finds OUT/strips/<id>.npz), one label set per print: --real STRIPS:truth[:WEIGHT];
  - token labels by truth-constrained decoding (reader_real.Auto / constrained), so what a
    text cannot tell (printed rests, accidentals, ties, spelling) comes from the page.

Units with a transposition that is not whole octaves, units of the held-out and bench
movements and units the registration did not place are left out.

usage: reader_n9.py labels --print P --reg REG_DIR --strips STRIPS_DIR --pages PAGES_DIR
                    --model reader.pt --out OUT [--exclude-mvts 1,5,12,23,14,21,28,46]
                    [--threads 4] [--shard K/N]
"""
import argparse
import glob
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from . import reader_tokens as T

PARTITUR = os.environ.get("N9_PARTITUR", "/home/tester/git/music/partitur-n9/BWV248/gemeinfrei")


def notes_target(notes, bar_q):
    """sorted ((onset, midi, dur), ...) -> automaton target with the rests between and after
    the notes, ("R",) for an empty bar, None for overlapping notes (a chord)."""
    if not notes:
        return ("R",)
    out, on = [], Fraction(0)
    for o, p, d in notes:
        if o < on:
            return None
        if o > on:
            out.append((on, None, o - on))
        out.append((o, p, d))
        on = o + d
    if on < bar_q:
        out.append((on, None, bar_q - on))
    elif on > bar_q:
        return None
    return tuple(out)


def written_key(movements, mvt, t, fallback):
    k = movements.get(str(mvt), {}).get("key")
    if not isinstance(k, int):
        return fallback
    d = (-t * 7) % 12
    d = d - 12 if d > 6 else d
    w = k + d
    return w - 12 if w > 7 else (w + 12 if w < -7 else w)


def cmd_labels(a):
    import torch
    from . import baralign as merge
    from . import reader_data as D
    from . import reader_eval as E
    from . import reader_real as R
    from .reader_model import load, strip_input
    sys.path.insert(0, os.path.join(PARTITUR, "scripts"))
    import print_register as PR
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    a.out = a.out or a.strips
    from . import label_rules as LR
    r5_rules = LR.parse_rules(getattr(a, "r5_rules", ""))
    r5_text = LR.load_text(getattr(a, "r5_text", None)) if r5_rules else None
    r5_stat = Counter()
    excl = {int(x) for x in a.exclude_mvts.split(",") if x}
    movements = json.load(open(os.path.join(PARTITUR, "movements.json")))
    truth = PR.load_truth()
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    v2 = model.cfg["n_vocab"] > T.N_VOCAB_V1
    units = {}
    for l in open(os.path.join(a.reg, "units.jsonl")):
        u = json.loads(l)
        if u["status"] != "placed" or u.get("mvt") in excl or u.get("transpose", 0) % 12:
            continue
        units[u["unit"]] = u
    rows = defaultdict(dict)
    for l in open(os.path.join(a.reg, "bars.jsonl")):
        r = json.loads(l)
        if r["unit"] in units:
            rows[r["unit"]][r["read_bar"]] = r
    meta = {}
    for f in glob.glob(os.path.join(a.strips, "pages-*.jsonl")):
        for l in open(f):
            m = json.loads(l)
            meta[m["id"]] = m
    pages = sorted({u["page"][:-4] for u in units.values()} & set(meta))
    k, n = (int(x) for x in a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, f"labels-n9-{a.print}-{k}of{n}.jsonl"), "w")
    stat = Counter()
    for pid in pages[k::n]:
        m = meta[pid]
        sp = m["sp"]
        st_y = [s[2] for s in m["staves"]]
        z = np.load(os.path.join(a.strips, "strips", pid + ".npz"))
        for pu in PR.units_of_page(os.path.join(a.pages, pid + ".png")):
            u = units.get(pu["id"])
            if u is None:
                continue
            stat["units"] += 1
            ys = [p[1] for pts in pu["pts"] for p in pts]
            if not ys:
                stat["units_no_positions"] += 1
                continue
            y = statistics.median(ys)
            j = min(range(len(st_y)), key=lambda i: abs(st_y[i] - y)) if st_y else None
            if j is None or abs(st_y[j] - y) > 2.5 * sp:
                stat["units_no_strip"] += 1
                continue
            if not m["strip_ok"][j]:
                stat["units_strip_off"] += 1
                continue
            maps, grey = z[f"m{j}"], z[f"g{j}"]
            xin = strip_input(maps, grey, mode_in)
            if xin.shape[2] > D.MAX_W:
                stat["units_too_wide"] += 1
                continue
            mvt, part, t = u["mvt"], u["part"], u.get("transpose", 0)
            tb = truth.get((mvt, part))
            fill = PR.FILL.get((mvt, part))
            time_ = movements.get(str(mvt), {}).get("time")
            if a.time_from_fill and fill and tb is not None:
                # one movement holding a whole work (Haydn: the Breitkopf parts line): the unit's metre
                # from its truth bars' length, the most common among them (3 quarters -> 3/4, never 6/8)
                ql = Counter(Fraction(fill[b["truth_bar"]]) for b in (rows[u["unit"]].get(rb) for rb in pu["read_bars"])
                             if b and b.get("truth_bar") is not None and 0 <= b["truth_bar"] < len(fill)
                             and fill[b["truth_bar"]] is not None)
                if ql:
                    q = ql.most_common(1)[0][0]
                    time_ = f"{q.numerator}/4" if q.denominator == 1 else f"{(2 * q).numerator}/8" \
                        if (2 * q).denominator == 1 else None
            if tb is None or not isinstance(time_, str) or "/" not in time_:
                stat["units_no_truth_or_metre"] += 1
                continue
            num, den = (int(x) for x in time_.split("/"))
            bar_q = Fraction(4 * num, den)
            prefix = [T.TOK.get(f"ctx:{time_}", T.TOK["ctx:?"])] if v2 else None
            r = E.read_strip(model, xin, "cpu", prefix=prefix)
            clef, rkey, rbars = E.staff_bars(r)
            if clef is None:
                stat["units_reader_no_clef"] += 1
                continue
            key = written_key(movements, mvt, t, rkey)
            meas, _tied = T.to_measures([b[0] for b in rbars], clef, key, bar_q, None)
            rkeys = [tuple(sorted({(Fraction(e[0]), e[1], Fraction(e[2])) for e in mm
                                   if e[1] is not None})) or ("R",) for mm in meas]
            ubars = [rows[u["unit"]].get(rb) for rb in pu["read_bars"]]
            if any(b is None for b in ubars):
                stat["units_bars_missing"] += 1
                continue
            tbars = [b.get("truth_bar") for b in ubars]
            template = [tb[ti] if ti is not None and 0 <= ti < len(tb) else () for ti in tbars]
            # octave shift from the reader's own notes against the truth, bar by bar in order
            idx0 = merge.align([tuple((o, p + t, d) for o, p, d in kk) if kk != ("R",) else kk
                                for kk in rkeys], [tt or ("R",) for tt in template])[0]
            diffs = []
            for bi, mi in enumerate(idx0):
                if mi is None or not template[bi] or rkeys[mi] == ("R",):
                    continue
                tp = statistics.median(p for _o, p, _d in template[bi])
                rp = statistics.median(p for _o, p, _d in rkeys[mi])
                diffs.append(tp - rp)
            if not diffs:
                stat["units_no_aligned_notes"] += 1
                continue
            shift = 12 * round(statistics.median(diffs) / 12)
            targets = []
            for b, ti, tt in zip(ubars, tbars, template):
                ok = b["status"] in ("match", "omr_error", "tie_only") and ti is not None
                if ok and fill and fill[ti] is not None and Fraction(fill[ti]) != bar_q:
                    ok = False                   # pickup / short bar: left to the reader
                tg = notes_target(tuple(sorted(tt)), bar_q) if ok else None
                targets.append(tg)
                stat["bars_target" if tg is not None else "bars_free"] += 1
            if sum(1 for x in targets if x is not None) < 2:
                stat["units_too_few_targets"] += 1
                continue
            # the strip is this unit's staff: the free reading already equals the truth in at
            # least half of the target bars (as build_n9 checks homr's bars)
            idx1 = merge.align([tuple((o, p + shift, d) for o, p, d in kk) if kk != ("R",) else kk
                                for kk in rkeys], [tt or ("R",) for tt in template])[0]
            same = sum(1 for bi, mi in enumerate(idx1) if targets[bi] is not None and mi is not None
                       and template[bi] and rkeys[mi] != ("R",)
                       and tuple((o, p + shift, d) for o, p, d in rkeys[mi])
                       == tuple(sorted(template[bi])))
            ntg = sum(1 for x in targets if x is not None)
            if same < max(a.min_same, a.min_same_frac * ntg):
                stat["units_free_reading_differs"] += 1
                continue
            stat["bars_free_reading_right"] += same
            mem, mmask = model.encode(xin[None], torch.tensor([xin.shape[2]]))
            off = len(prefix or [])
            tg = list(targets)
            res, au = None, None
            for _try in range(4):
                au = R.Auto(clef, key, shift, bar_q, tg, whole_rest=a.rest_canon,
                            rest_canon=a.rest_canon, tie_split=a.tie_split,
                            rest_ferm=a.rest_ferm)
                res = R.constrained(model, mem, mmask, au, prefix=prefix)
                if res is not None:
                    break
                if au.bi >= len(tg) or tg[au.bi] is None:
                    break
                tg[au.bi] = None
                stat["bars_target_dropped"] += 1
            if res is None:
                stat["units_no_path"] += 1
                continue
            ids, ps, top = res
            spans = [(s_ + off, e_ + off) for s_, e_ in au.spans]
            pack = {"ids": ids, "spans": [list(x) for x in spans],
                    "forced": [au.bars[i] is not None for i in range(len(tg))],
                    "minp": [round(min(ps[s_:e_ + 1]), 5) for s_, e_ in spans],
                    "free": [all(top[s_:e_ + 1]) for s_, e_ in spans]}
            bars = [{"bar": (ti + 1) if ti is not None else None,
                     "truth": E.key_text(tuple(sorted(tt))) if tt else None,
                     "homr": None, "cons": False, "agree": False, "homr1": False,
                     "hall": False, "recur": False, "v1": None, "status": b["status"]}
                    for b, ti, tt in zip(ubars, tbars, template)]
            row = {
                "id": pid, "j": j, "mvt": mvt,
                "src": a.print, "voice": part, "width": int(xin.shape[2]), "clef": clef,
                "key": key, "shift": shift, "unit": u["unit"], "bars": bars,
                "sets": {"truth": pack}}
            if r5_rules:
                row = LR.relabel_row(json.loads(json.dumps(row)), maps, r5_text, LR.is_direct(row),
                                     r5_rules, r5_stat)
            out.write(json.dumps(row, sort_keys=True) + "\n")
            stat["staves_labelled"] += 1
        out.flush()
        print(pid, dict(stat), flush=True)
    out.close()
    if r5_rules:
        stat.update({f"r5:{kk}": v for kk, v in r5_stat.items()})
    json.dump(dict(sorted(stat.items())), open(os.path.join(
        a.out, f"labels-n9-{a.print}-{k}of{n}.stat.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels"])
    ap.add_argument("--print", required=True)
    ap.add_argument("--reg", required=True)
    ap.add_argument("--strips", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="", help="default: --strips (where finetune finds the strips)")
    ap.add_argument("--exclude-mvts", default="1,5,12,23,14,21,28,46")
    ap.add_argument("--min-same-frac", type=float, default=0.5,
                    help="share of target bars the free reading must already get right (the strip is the unit's "
                         "staff); lower it only where the staff's place is known independently")
    ap.add_argument("--min-same", type=int, default=2)
    ap.add_argument("--time-from-fill", action="store_true",
                    help="metre per unit from its truth bars' length (a movement without one time signature)")
    ap.add_argument("--rest-canon", action="store_true",
                    help="whole-bar rests as the whole rest, other rests in canonical pieces "
                    "(reader_real.Auto whole_rest + rest_canon; 17 Dec 2026 label check)")
    ap.add_argument("--rest-ferm", action="store_true",
                    help="a fermata may follow a rest (reader_real.Auto rest_ferm; 20 Dec 2026 label check)")
    ap.add_argument("--tie-split", action="store_true",
                    help="a text note may be labelled as tied pieces where the print writes it so "
                    "(reader_real.Auto tie_split, 17 Dec 2026)")
    ap.add_argument("--r5-rules", default="",
                    help="label_rules to apply to every row (all, or a comma list; default none: "
                    "rows as before), 20 Dec 2026")
    ap.add_argument("--r5-text", default=None, help="label_rules: the BWV 248 text dir (tie flags)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    cmd_labels(a)


if __name__ == "__main__":
    main()
