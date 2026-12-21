#!/usr/bin/env python3
"""Reader labels of the NBA instrument staves, notes and marks from the
checked full-score text (15 Dec 2026).

Input: the strips of the NBA / NBA2 score pages (reader_real.py strips), the
staff map (work/n9/nbaorch/map_staves.py: page staff j -> movement, part,
bars first..last, status) and the truth table (orch_truth.py: per movement,
part and bar the bar in truth format, its marks and the marks without a
reader token).

Per mapped instrument staff (status ok; vocal staves are in the voice-page
set already; the held-out movements 1, 5, 12, 23 are left out):
  target of a bar  the part's truth; a staff shared by two parts
                   ("Oba1/Vl1") only where the parts' bars are equal, else
                   none; none where the bar has two voices or chords
  notes            truth-constrained decoding (reader_real.Auto, clef from
                   orchestra.json, key from movements.json, shift 0: the NBA
                   prints at sounding pitch); a bar the automaton cannot
                   follow is freed and gets no target (up to 4 times)
  marks            reader_lymarks.rewrite_bar puts the text's marks on the
                   decoded events (ferm, tr, st, ac, dyn:*, graces); a bar
                   whose marks are not known (a mark without token, shared
                   parts whose marks differ, a mark onset that hits no
                   event) loses its target, so every trained bar is right
                   in notes and marks.  Rows get "marks": "ly"
                   (reader_finetune: marks-aware loss)
Output in reader_real's label format (one row per staff, sets.truth, bars
with truth / recur), so reader_finetune --real DIR:truth:W takes it as it
is.  Deterministic: sorted input, greedy decoding, fixed threads.

Usage:
  reader_orchlabels.py --map staves.jsonl --truth truth.jsonl
      --orchestra orchestra.json --movements movements.json
      --strips DIR --model reader.pt --out DIR [--shard K/N] [--threads 1]
      [--heldout]   (only movements 1, 5, 12, 23: the evaluation set)
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from . import reader_tokens as T
from . import reader_real as R
from .reader_lymarks import rewrite_bar

HELDOUT = {1, 5, 12, 23}


def load_truth(path):
    tr = {}
    for line in open(path):
        r = json.loads(line)
        tr[(r["mvt"], r["part"], r["bar"])] = r
    return tr


def staff_truth(tr, mvt, parts, bar):
    """-> (fmt or None, marks or None) of one bar of a staff that carries
    `parts` (marks None: not known)."""
    rs = [tr.get((mvt, p, bar)) for p in parts]
    if any(r is None or r["fmt"] is None for r in rs):
        return None, None
    if len({r["fmt"] for r in rs}) != 1:
        return None, None
    mk = [tuple(x) for x in rs[0]["marks"]]
    if any(r["unrep"] for r in rs) or \
            any([tuple(x) for x in r["marks"]] != mk for r in rs[1:]):
        return rs[0]["fmt"], None
    return rs[0]["fmt"], [list(x) for x in mk]


def pickup_lengths(tr, movements):
    """{movement: (its first bar, the pickup's length in quarters)} for the movements whose
    movements.json entry has pickup0: the first bar's length is the longest of the parts' notes
    there (a part that rests in it has "R", which says nothing about the length)."""
    first = {}
    for (m, _p, b) in tr:
        first[m] = min(first.get(m, b), b)
    out = {}
    for m, b0 in first.items():
        if not (movements.get(str(m)) or {}).get("pickup0"):
            continue
        qs = []
        for (m2, _p, b), r in tr.items():
            if m2 == m and b == b0 and r["fmt"] not in (None, "R"):
                k = R.fmt_key(r["fmt"])
                if k and k != ("R",):
                    qs.append(sum(Fraction(d) for _o, _q, d in k))
        if qs:
            out[m] = (b0, max(qs))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    for k in ("map", "truth", "orchestra", "movements", "strips", "model",
              "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rest-canon", action="store_true",
                    help="rests in canonical pieces (reader_real.Auto rest_canon, 17 Dec 2026)")
    ap.add_argument("--rest-ferm", action="store_true",
                    help="a fermata may follow a rest (reader_real.Auto rest_ferm, 20 Dec 2026)")
    ap.add_argument("--pickup-rest", action="store_true",
                    help="a whole-bar rest in the first bar of a movement with a pickup (movements.json "
                    "pickup0) is a rest of the pickup's length, not the metre's full-bar rest r d1 "
                    "(20 Dec 2026 label check: the NBA prints the pickup's rest, e.g. r d4. in 12/8)")
    ap.add_argument("--heldout", action="store_true",
                    help="label only the held-out movements (evaluation set)")
    ap.add_argument("--r5-rules", default="",
                    help="label_rules to apply to every row (all, or a comma list; default none: "
                    "rows as before), 20 Dec 2026")
    ap.add_argument("--r5-text", default=None, help="label_rules: the BWV 248 text dir (tie flags)")
    ap.add_argument("--r5-clone-text", default=None, help="label_rules: the clone dir (clone sets)")
    a = ap.parse_args()
    from . import label_rules as LR
    r5_rules = LR.parse_rules(a.r5_rules)
    r5_text = LR.load_text(a.r5_text, a.r5_clone_text) if r5_rules else None
    r5_stat = Counter()

    import torch
    from .reader_model import load, strip_input
    from . import reader_data as D
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    orch = json.load(open(a.orchestra))
    movements = json.load(open(a.movements))
    tr = load_truth(a.truth)
    last_bar = defaultdict(int)          # movement -> its last bar in the truth
    for (m_, _p, b_) in tr:
        last_bar[m_] = max(last_bar[m_], b_)
    pickup = pickup_lengths(tr, movements) if a.pickup_rest else {}
    sig_h = {R.signature(r["fmt"]) for (m, _p, _b), r in tr.items()
             if m in HELDOUT} - {None}
    k, n = (int(x) for x in a.shard.split("/"))
    rows = [json.loads(l) for l in open(a.map)]
    rows = [r for r in rows if r["status"] == "ok" and not r["vocal"]
            and (r["mvt"] in HELDOUT) == a.heldout]
    rows.sort(key=lambda r: (r["mvt"], r["src"], r["page"], r["k"], r["j"]))
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, f"labels-{k}of{n}.jsonl"), "w")
    stat = Counter()
    for ri, r in enumerate(rows):
        if ri % n != k:
            continue
        mvt, parts = r["mvt"], r["part"].split("/")
        cfg = movements.get(str(mvt)) or {}
        clef = (orch.get(parts[-1]) or {}).get("clef")
        key = cfg.get("key")
        if clef not in T.CLEF_BOTTOM or not isinstance(key, int):
            stat["staves_no_clef_key"] += 1
            continue
        num, den = (int(x) for x in cfg.get("time", "4/4").split("/"))
        bar_q = Fraction(4 * num, den)
        bars = list(range(r["first"], r["last"] + 1))
        tb = [staff_truth(tr, mvt, parts, b) for b in bars]
        targets = [R.fmt_key(f) if f is not None else None for f, _m in tb]
        # a whole-bar rest in the movement's last bar gets no target: the NBA
        # adds a fermata there when another staff has one, and writes the rest
        # by the metre in a shortened last bar (ly_book final_rest); neither is
        # in the truth (labels audit, 16 Dec 2026)
        targets = [None if t == ("R",) and b == last_bar[mvt] else t
                   for t, b in zip(targets, bars)]
        if mvt in pickup:
            pb, pq = pickup[mvt]
            targets = [((Fraction(0), None, pq),) if t == ("R",) and b == pb and pq < bar_q else t
                       for t, b in zip(targets, bars)]
        if not any(t is not None for t in targets):
            stat["staves_no_target"] += 1
            continue
        z = np.load(R.strip_file(a.strips, r["id"]))
        x = strip_input(z[f"m{r['j']}"], z[f"g{r['j']}"], mode_in)
        if x.shape[2] > D.MAX_W:
            stat["staves_too_wide"] += 1
            continue
        mem, mmask = model.encode(x[None], torch.tensor([x.shape[2]]))
        prefix = R.ctx_prefix(model, movements, mvt)
        off = len(prefix or [])

        def edge(bar, last):
            f, _m = staff_truth(tr, mvt, parts, bar)
            kk = R.fmt_key(f) if f is not None else None
            if not kk or kk == ("R",):
                return None
            e = kk[-1] if last else kk[0]
            return e[1]

        tg = list(targets)
        res = au = None
        for _try in range(5):
            au = R.Auto(clef, key, 0, bar_q, tg,
                        prev_last=edge(r["first"] - 1, True),
                        next_first=edge(r["last"] + 1, False),
                        whole_rest=True, rest_canon=a.rest_canon, rest_ferm=a.rest_ferm)
            res = R.constrained(model, mem, mmask, au, prefix=prefix)
            if res is not None:
                break
            if au.bi >= len(tg) or tg[au.bi] is None:
                break
            tg[au.bi] = None
            stat["bars_freed"] += 1
        if res is None:
            stat["staves_no_path"] += 1
            continue
        ids, ps, top = res
        toks = [T.VOCAB[i] for i in ids]
        spans = [(s_ + off, e_ + off) for s_, e_ in au.spans]
        if len(spans) != len(bars):
            stat["staves_span_mismatch"] += 1
            continue
        # marks into the decoded bars
        nt = list(toks[:spans[0][0]])
        nsp, truth_out = [], []
        for bi, (s_, e_) in enumerate(spans):
            bt = toks[s_:e_ + 1]
            f, mk = tb[bi]
            keep = tg[bi] is not None
            nb = None
            if keep and mk is not None:
                nb = rewrite_bar(bt, mk, clef, key)
            if nb is None:
                nb = bt
                if keep:
                    stat["bars_marks_unknown" if mk is None
                         else "bars_onset_miss"] += 1
                keep = False
            nsp.append([len(nt), len(nt) + len(nb) - 1])
            nt += nb
            truth_out.append(f if keep else None)
        nt += toks[spans[-1][1] + 1:]
        old = {s_: (min(ps[s_:e_ + 1]), all(top[s_:e_ + 1]))
               for s_, e_ in spans}
        sets = {"truth": {
            "ids": [T.TOK[t] for t in nt], "spans": nsp,
            "forced": [tg[bi] is not None for bi in range(len(bars))],
            "minp": [round(old[s_][0], 5) for s_, _e in spans],
            "free": [old[s_][1] for s_, _e in spans]}}
        brs = [{"bar": b, "truth": truth_out[bi], "homr": None,
                "cons": False, "agree": False, "homr1": False,
                "hall": False, "v1": None,
                "recur": R.signature(truth_out[bi]) in sig_h}
               for bi, b in enumerate(bars)]
        row = {
            "id": r["id"], "j": r["j"], "mvt": mvt, "src": r["src"],
            "voice": r["part"], "width": int(x.shape[2]), "clef": clef,
            "key": key, "shift": 0, "bars": brs, "sets": sets,
            "marks": "ly"}
        if r5_rules:
            row = LR.relabel_row(row, z[f"m{r['j']}"], r5_text, LR.is_direct(row), r5_rules, r5_stat)
        out.write(json.dumps(row, sort_keys=True) + "\n")
        out.flush()
        stat["staves_labelled"] += 1
        stat["bars"] += len(bars)
        stat["bars_trained"] += sum(b["truth"] is not None for b in brs)
        for t in nt:
            if t in T.MARK_TOKENS or t == "^":
                stat["tok:" + t] += 1
    out.close()
    if r5_rules:
        stat.update({f"r5:{kk}": v for kk, v in r5_stat.items()})
    json.dump(dict(sorted(stat.items())), open(os.path.join(
        a.out, f"labels-{k}of{n}.stat.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(stat.items())), sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
