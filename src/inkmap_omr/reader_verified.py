"""E11c reader: real staves with VERIFIED bar readings as fine-tune data (round 5, 25 Dec 2026).

The Opus staff readings of 24-25 Dec 2026 give, for a whole print, bar words (onset, written pitch,
length, ties) per staff of a system, each with a state that says who confirmed it, on a checked
skeleton (the staff's place on the page, its clef and key at the system start, the bars of the
system).  This turns them into reader labels in the row format of reader_real.py labels, so
reader_finetune.py, headread build and graph_labels take them unchanged (--real OUT:truth).

  input    one JSON line per staff (work/round5/py/export_hay.py):
             {src, id (page), tid, y: [top line, bottom line] in page pixels, clef (G2 F4 C1 C3 C4),
              key (fifths), no (number of the work), heldout, clef_change,
              bars: [{k, len (quarters), time, word, state, use, why}]}
           word: "R" or "ONSET:MIDI/QUARTERS[~] ..." (decimals), "~" = tied to the next note
  strips   reader-real strips of the same page images (pages-*.jsonl: each strip's height)
  strip    the strip whose centre is nearest the staff's (within 1.5 staff spaces)
  header   clef and key come from the skeleton (checked), not from the reader; shift 0 (the words are
           written pitch)
  targets  a bar is a target where `use` is true (a verified word), it has the staff's bar length and
           one voice without chords; in-bar ties are joined for the automaton (--tie-split lets the
           label write the printed pieces).  Every other bar is written freely (weight 0).
  check 1  the free reading of the strip, read with the skeleton's clef and key, equals the word in
           at least half of the target bars (as reader_n9: the strip is this staff)
  labels   truth-constrained decoding (reader_real.Auto / constrained): what the word does not say
           (which rests are printed, accidentals, fermatas) is written by the label model
  check 2  the decoded label of a target bar, read back, must have the word's notes WITH its ties
           (pieces and tie flags); else the bar is not trained on (forced = false, reason kept)
  check 3  the label of a trained bar must fill the staff's bar length: the target names the rests
           between and after the notes, so every rest is written.  (The first build of 25 Dec gave
           the automaton the notes alone: 1,347 of 10,185 note bars came out without their closing
           rests, and a reader trained on them failed the vote's fill check; found by the vote test.)

Rows of held-out numbers (`heldout`) go to --out-heldout and never into --out.
Staves with a clef or key change inside are left out.  Deterministic; every row keeps its counts.

eval: the free reading of every staff's strip by a model against the verified words, bar by bar after
bar alignment (right = notes and ties; "ties" = notes right, a tie differs; wrong; unaligned), with the
reader's own clef and key and with the skeleton's.

usage: reader_verified.py labels --input F --strips DIR --model reader.pt --out DIR --out-heldout DIR
                                 --set NAME [--threads 4] [--shard K/N]
       reader_verified.py eval --input F --strips DIR --model reader.pt --out DIR [--heldout-only]
                               [--threads 4] [--shard K/N]
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from fractions import Fraction

import numpy as np

from . import reader_tokens as T

CLEF = {"G2": "treble", "F4": "bass", "C1": "soprano", "C3": "alto", "C4": "tenor"}


def parse_word(w):
    """word -> [(onset, midi, dur, tie)] sorted, or "R"."""
    if w is None:
        return None
    if w.strip() == "R":
        return "R"
    out = []
    for t in w.split():
        tie = t.endswith("~")
        on, rest = t.rstrip("~").split(":")
        p, d = rest.split("/")
        out.append((Fraction(float(on)).limit_denominator(96), int(p),
                    Fraction(float(d)).limit_denominator(96), tie))
    return sorted(out)


def joined(ev):
    """In-bar ties joined: [(onset, midi, dur)], and whether the bar's last piece of a pitch is tied on."""
    out = []
    for on, p, d, tie in ev:
        for i, (o2, p2, d2, t2) in enumerate(out):
            if t2 and p2 == p and o2 + d2 == on:
                out[i] = (o2, p2, d2 + d, tie)
                break
        else:
            out.append((on, p, d, tie))
    return sorted(out)


def one_voice(notes):
    on = Fraction(0)
    for o, _p, d in notes:
        if o < on:
            return False
        on = o + d
    return True


def notes_target(notes, bar_q):
    """sorted ((onset, midi, dur), ...) -> automaton target WITH the rests between and after the
    notes (as reader_n9.notes_target: the automaton writes a rest only where the target has one),
    ("R",) for an empty bar, None for overlapping notes (a chord) or notes over the bar length."""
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


def label_fill(bar):
    """Length in quarters of a parsed label bar (notes, chords and rests in order; grace notes
    aside), None for a bar that is one whole rest (a whole-bar rest in any metre)."""
    ev = [e for e in bar if e.get("kind") in ("note", "rest")]
    if len(ev) == 1 and ev[0]["kind"] == "rest" and ev[0]["value"] == 1 and not ev[0].get("dots"):
        return None
    tot = Fraction(0)
    for e in ev:
        d = Fraction(4, e["value"]) if e["value"] else Fraction(8)
        d *= 2 - Fraction(1, 2 ** (e.get("dots") or 0))
        if e.get("tup"):
            d *= Fraction(2, 3)
        tot += d
    return tot


def cmd_labels(a):
    import torch
    from . import baralign as merge
    from . import reader_data as D
    from . import reader_eval as E
    from . import reader_real as R
    from .reader_model import load, strip_input
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    v2 = model.cfg["n_vocab"] > T.N_VOCAB_V1
    meta = {}
    for f in sorted(glob.glob(os.path.join(a.strips, "pages-*.jsonl"))):
        for l in open(f):
            m = json.loads(l)
            meta[m["id"]] = m
    staves = {}
    for l in open(a.input):
        r = json.loads(l)
        staves.setdefault(r["id"], []).append(r)
    pages = sorted(set(staves) & set(meta))
    k, n = (int(x) for x in a.shard.split("/"))
    outs = {}
    for name, d in (("train", a.out), ("heldout", a.out_heldout)):
        os.makedirs(d, exist_ok=True)
        outs[name] = open(os.path.join(d, f"labels-ver-{a.set}-{k}of{n}.jsonl"), "w")
    stat = Counter()
    for pid in pages[k::n]:
        m = meta[pid]
        sp = m["sp"]
        st_y = [s[2] for s in m["staves"]]
        z = np.load(os.path.join(a.strips, "strips", pid + ".npz"))
        for sv in staves[pid]:
            stat["staves"] += 1
            if sv.get("clef_change"):
                stat["out: clef or key change inside"] += 1
                continue
            if sv.get("clef") not in CLEF or not isinstance(sv.get("key"), int):
                stat["out: no clef or key in the skeleton"] += 1
                continue
            y = (sv["y"][0] + sv["y"][1]) / 2
            j = min(range(len(st_y)), key=lambda i: abs(st_y[i] - y)) if st_y else None
            if j is None or abs(st_y[j] - y) > 1.5 * sp:
                stat["out: no strip at the staff's height"] += 1
                continue
            if not m["strip_ok"][j]:
                stat["out: strip check failed"] += 1
                continue
            maps, grey = z[f"m{j}"], z[f"g{j}"]
            xin = strip_input(maps, grey, mode_in)
            if xin.shape[2] > D.MAX_W:
                stat["out: strip too wide"] += 1
                continue
            lens = Counter(b["len"] for b in sv["bars"] if b.get("len"))
            times = Counter(b["time"] for b in sv["bars"] if b.get("time"))
            if not lens or not times:
                stat["out: no bar length"] += 1
                continue
            bar_q = Fraction(lens.most_common(1)[0][0])
            time_ = times.most_common(1)[0][0]
            clef, key = CLEF[sv["clef"]], sv["key"]
            words, template, targets, why = [], [], [], []
            for b in sv["bars"]:
                ev = parse_word(b.get("word")) if b.get("use") else None
                wy = None if b.get("use") else (b.get("why") or "not verified")
                tg = None
                if ev is not None and Fraction(b["len"] or 0) != bar_q:
                    wy = "bar length differs from the staff's"
                elif ev == "R":
                    tg = ("R",)
                elif ev is not None:
                    jn = [(o, p, d) for o, p, d, _t in joined(ev)]
                    tg = notes_target(jn, bar_q) if one_voice(jn) else None
                    if tg is None:
                        wy = "chord, two voices or over the bar length"
                words.append(ev if tg is not None else None)
                targets.append(tg)
                # the bar's notes alone (the key the free reading is compared with; no rests)
                template.append(() if tg is None else ("R",) if tg == ("R",)
                                else tuple(x for x in tg if x[1] is not None))
                why.append(wy)
                stat["bars target" if tg is not None else "bars free: " + wy] += 1
            ntg = sum(1 for x in targets if x is not None)
            if ntg < 2:
                stat["out: fewer than 2 target bars"] += 1
                continue
            prefix = [T.TOK.get(f"ctx:{time_}", T.TOK["ctx:?"])] if v2 else None
            r = E.read_strip(model, xin, "cpu", prefix=prefix)
            rclef, rkey, rbars = E.staff_bars(r)
            meas, _tied = T.to_measures([b[0] for b in rbars], clef, key, bar_q, None)
            rkeys = [tuple(sorted({(Fraction(e[0]), e[1], Fraction(e[2])) for e in mm
                                   if e[1] is not None})) or ("R",) for mm in meas]
            idx = merge.align(rkeys, [tt or ("R",) for tt in template])[0] if rkeys else [None] * len(template)
            same = sum(1 for bi, mi in enumerate(idx) if targets[bi] is not None and mi is not None
                       and rkeys[mi] == tuple(sorted(template[bi])))
            if same < max(2, 0.5 * ntg):
                stat["out: free reading differs (check 1)"] += 1
                stat["out: ... of them the reader's clef differs"] += rclef != clef
                continue
            stat["bars free reading right"] += same
            stat["staves where the reader's clef differs"] += rclef != clef
            stat["staves where the reader's key differs"] += rkey != key
            mem, mmask = model.encode(xin[None], torch.tensor([xin.shape[2]]))
            off = len(prefix or [])
            tg = list(targets)
            res, au = None, None
            for _try in range(4):
                au = R.Auto(clef, key, 0, bar_q, tg, whole_rest=True, rest_canon=True, tie_split=True,
                            rest_ferm=True)
                res = R.constrained(model, mem, mmask, au, prefix=prefix)
                if res is not None:
                    break
                if au.bi >= len(tg) or tg[au.bi] is None:
                    break
                tg[au.bi] = None
                why[au.bi] = "the automaton cannot write the bar"
                stat["bars target dropped by the automaton"] += 1
            if res is None:
                stat["out: no path"] += 1
                continue
            ids, ps, top = res
            spans = [(s_ + off, e_ + off) for s_, e_ in au.spans]
            forced = [au.bars[i] is not None for i in range(len(tg))]
            # check 2: the label read back has the word's pieces and ties
            toks = [T.VOCAB[i] for i in ids]
            _c, _k, _t, pb = T.parse(toks)
            back, _ = T.to_measures(pb, clef, key, bar_q, None)
            for bi in range(len(tg)):
                if not forced[bi] or words[bi] in (None, "R") or bi >= len(back):
                    continue
                lab = sorted((Fraction(e[0]), e[1], Fraction(e[2]), bool(e[3])) for e in back[bi] if e[1] is not None)
                if lab != words[bi]:
                    notes_eq = [x[:3] for x in joined(lab)] == [x[:3] for x in joined(words[bi])]
                    forced[bi] = False
                    why[bi] = "label ties or pieces differ from the word" if notes_eq else "label notes differ from the word"
                    stat["bars masked: " + why[bi]] += 1
            # check 3: a trained bar fills the staff's bar length (its rests are all written)
            for bi in range(len(tg)):
                if forced[bi] and bi < len(pb):
                    fl = label_fill(pb[bi])
                    if fl is not None and fl != bar_q:
                        forced[bi] = False
                        why[bi] = "label does not fill the bar"
                        stat["bars masked: " + why[bi]] += 1
            pack = {"ids": ids, "spans": [list(x) for x in spans], "forced": forced,
                    "minp": [round(min(ps[s_:e_ + 1]), 5) for s_, e_ in spans],
                    "free": [all(top[s_:e_ + 1]) for s_, e_ in spans]}
            bars = [{"bar": b.get("k"), "truth": E.key_text(tuple(sorted(tt))) if (tt and forced[bi]) else None,
                     "homr": None, "cons": False, "agree": False, "homr1": False, "hall": False,
                     "recur": False, "v1": None, "status": b.get("state"), "why": why[bi]}
                    for bi, (b, tt) in enumerate(zip(sv["bars"], template))]
            row = {"id": pid, "j": j, "mvt": sv.get("no"), "src": a.set, "voice": sv.get("part"),
                   "width": int(xin.shape[2]), "clef": clef, "key": key, "shift": 0, "unit": sv["tid"],
                   "bars": bars, "sets": {"truth": pack},
                   "ver": {"free_right": same, "targets": ntg, "reader_clef": rclef, "reader_key": rkey,
                           "time": time_}}
            outs["heldout" if sv.get("heldout") else "train"].write(json.dumps(row, sort_keys=True) + "\n")
            stat["staves labelled (held out)" if sv.get("heldout") else "staves labelled"] += 1
            stat["bars trained (held out)" if sv.get("heldout") else "bars trained"] += sum(forced)
        for f in outs.values():
            f.flush()
        print(pid, flush=True)
    print(json.dumps(dict(sorted(stat.items()))), flush=True)


def cmd_eval(a):
    """Free reading of every staff's strip against the verified words (held-out staves): per verified
    bar right / wrong, with the reader's own clef and key (own) and with the skeleton's (told)."""
    import torch
    from . import baralign as merge
    from . import reader_data as D
    from . import reader_eval as E
    from .reader_model import load, strip_input
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    model, ck = load(a.model, "cpu")
    mode_in = ck.get("input", "maps")
    v2 = model.cfg["n_vocab"] > T.N_VOCAB_V1
    meta = {}
    for f in sorted(glob.glob(os.path.join(a.strips, "pages-*.jsonl"))):
        for l in open(f):
            m = json.loads(l)
            meta[m["id"]] = m
    staves = {}
    for l in open(a.input):
        r = json.loads(l)
        if a.heldout_only and not r.get("heldout"):
            continue
        staves.setdefault(r["id"], []).append(r)
    pages = sorted(set(staves) & set(meta))
    k, n = (int(x) for x in a.shard.split("/"))
    os.makedirs(a.out, exist_ok=True)
    out = open(os.path.join(a.out, f"eval-{k}of{n}.jsonl"), "w")
    stat = Counter()
    for pid in pages[k::n]:
        m = meta[pid]
        sp = m["sp"]
        st_y = [s[2] for s in m["staves"]]
        z = np.load(os.path.join(a.strips, "strips", pid + ".npz"))
        for sv in staves[pid]:
            words = [parse_word(b.get("word")) if b.get("use") else None for b in sv["bars"]]
            nver = sum(1 for w in words if w is not None)
            if not nver:
                continue
            stat["staves"] += 1
            stat["bars verified"] += nver
            y = (sv["y"][0] + sv["y"][1]) / 2
            j = min(range(len(st_y)), key=lambda i: abs(st_y[i] - y)) if st_y else None
            lens = Counter(b["len"] for b in sv["bars"] if b.get("len"))
            times = Counter(b["time"] for b in sv["bars"] if b.get("time"))
            if j is None or abs(st_y[j] - y) > 1.5 * sp or not m["strip_ok"][j] or not lens \
                    or sv.get("clef") not in CLEF or not isinstance(sv.get("key"), int):
                stat["bars without a strip or header"] += nver
                continue
            xin = strip_input(z[f"m{j}"], z[f"g{j}"], mode_in)
            if xin.shape[2] > D.MAX_W:
                stat["bars without a strip or header"] += nver
                continue
            bar_q = Fraction(lens.most_common(1)[0][0])
            prefix = [T.TOK.get(f"ctx:{times.most_common(1)[0][0]}", T.TOK["ctx:?"])] if v2 else None
            r = E.read_strip(model, xin, "cpu", prefix=prefix)
            rclef, rkey, rbars = E.staff_bars(r)
            tmpl = []
            for w in words:
                tmpl.append(("R",) if w in (None, "R") else tuple(sorted({(o, p, d) for o, p, d, _t in w})))
            res = {}
            for mode, (cl, ky) in (("own", (rclef, rkey)), ("told", (CLEF[sv["clef"]], sv["key"]))):
                try:
                    vv, _tied = T.to_voices([b[0] for b in rbars], cl, ky, bar_q, None)
                except Exception:                                  # a header the tokens cannot be read with
                    vv = []
                full = [sorted((Fraction(e[0]), e[1], Fraction(e[2]), bool(e[3])) for e in bar if e[1] is not None)
                        for bar in vv]
                rk = [tuple(sorted({x[:3] for x in bar})) or ("R",) for bar in full]
                idx = merge.align(rk, tmpl)[0] if rk else [None] * len(tmpl)
                v = []
                for bi, w in enumerate(words):
                    if w is None:
                        v.append(None)
                        continue
                    mi = idx[bi]
                    if mi is None:
                        v.append("unaligned")
                    elif rk[mi] != tmpl[bi]:
                        v.append("wrong")
                    elif w != "R" and full[mi] != w:
                        v.append("ties")
                    else:
                        v.append("right")
                res[mode] = v
                res[mode + "_read"] = {str(sv["bars"][bi].get("k")): E.key_text(rk[idx[bi]])
                                       for bi, x in enumerate(v) if x == "wrong"}
                multi = [w not in (None, "R") and not one_voice([x[:3] for x in joined(w)]) for w in words]
                for bi, x in enumerate(v):
                    if x is not None:
                        stat[f"{mode} {'chord/two-voice' if multi[bi] else 'one voice'} {x}"] += 1
            stat["staves reader clef differs"] += rclef != CLEF[sv["clef"]]
            stat["staves reader key differs"] += rkey != sv["key"]
            stat["staves bar count differs"] += len(rbars) != len(words)
            out.write(json.dumps({"tid": sv["tid"], "id": pid, "j": j, "clef": rclef, "key": rkey,
                                  "bars": [b.get("k") for b in sv["bars"]], "own": res["own"], "told": res["told"],
                                  "wrong_own": res["own_read"], "wrong_told": res["told_read"]},
                                 sort_keys=True) + "\n")
        out.flush()
    print(json.dumps(dict(sorted(stat.items()))), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["labels", "eval"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--strips", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-heldout", default=None)
    ap.add_argument("--set", default=None)
    ap.add_argument("--heldout-only", action="store_true", help="eval: only staves marked heldout")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        return cmd_eval(a)
    if not a.out_heldout or not a.set:
        ap.error("labels needs --out-heldout and --set")
    cmd_labels(a)


if __name__ == "__main__":
    main(sys.argv[1:])
