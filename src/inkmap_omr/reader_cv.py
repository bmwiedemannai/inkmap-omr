#!/usr/bin/env python3
"""Real label rows for staves with chords or two voices ("cv rows", round 4, 23 Dec 2026).

The real label builders (reader_orchlabels, reader_n9) give a bar no target when its text has a
chord or two voices: the label model's automaton writes one voice.  So the head reader and the
graph reader had no real chord or two-voice bars (their only such bars were synthetic).  This
builder writes such bars straight from the text, without the label model, as far as the text
goes:

  input   one line per staff (work/round4/labels-r6/cv_input.py):
            {src, id, j or y, part, mvt, key, clef?, shift?, unit?, xs?,
             bars: [{bar, x0?, x1?, voices: [[(onset, midi, quarters, tied)], ...] or None}]}
          x0..x1: where the bar's notes lie on the strip (xs = "page": in page pixels); the bar
          is then the stretch between the detector's barlines around them.  Without them the
          detector's barlines must give the staff's bar count.
          voices: one list per voice of the staff, top voice first (two parts on one staff: one
          list each; one part with chords or overlapping notes: one list, split here into chords
          and at most two voices).  j = the staff's strip; else y (the staff's height on the page)
          picks the strip nearest (--pages gives the strips' heights).
  heads   the detector's note-head candidates of the strip (headread.propose)
  clef    given, or fitted: the clef and octave shift under which most text notes have a head at
          their staff position, a clear best required (notes of the key's scale only)
  spelling  a text note is a MIDI pitch; its staff position is the one spelling (natural, sharp,
          flat) that has a head candidate in the bar; of two, the one the key signature gives;
          none, or still two: the bar gets no target
  tokens  the bar's notes in onset order: notes of one voice with one onset and one length are a
          chord (heads joined by +), two voices are marked v1 / v2; NO rests, NO accidentals,
          and ties only where the input gives them (tied = True / False; None = not known)

A cv row is a partial label: its tokens do not say which rests and accidentals are printed, nor
(for equal lengths at one onset in two voices) whether two heads share a stem.  The row says so
in "cv": {"unknown": [...]}; bars[i]["cols"] lists the events of each onset.  headread build and
graph_labels build take such rows (they label what the row knows and leave the rest without a
target); the sequence readers' trainers must not: reader_finetune reads rows with "cv" as bars
without a target.

A bar gets a target only where every text note found its head, the bar's head candidates are
exactly the text's heads (two voices on one pitch may share a head), and every length is one
printed value.  Deterministic: sorted input, no randomness.

Usage:
  reader_cv.py rows --input STAVES.jsonl --strips DIR [--pages DIR] --out DIR --set NAME [--shard K/N]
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

SP = 8.0                       # strip px per staff space
POS_TOL = 0.5                  # steps: a head candidate stands at the staff position nearest to it
PAD = 1.5                      # sp: a strip starts this far left of its staff (reader_data.strip)
Y_TOL = 4.0                    # sp: a staff's strip lies at most this far from the given height
FIT_MIN = 0.9                  # clef fit: share of the text's notes that must find a head
FIT_MARGIN = 0.1               # ... and the lead over the next best clef / shift
SHIFTS = (0, 12, -12, 24, -24)
UNKNOWN = ("acc", "rest", "ferm", "pair")


def dur_value(q):
    """quarters -> (value, dots, tup) of one printed note, or None."""
    q = Fraction(q)
    for v in (0, 1, 2, 4, 8, 16, 32, 64):
        for dots in (0, 1, 2):
            for tup in (0, 3):
                if T.quarters(v, dots, tup) == q:
                    return v, dots, tup
    return None


def split_voices(notes):
    """one part's notes [(onset, midi, quarters, tied)] -> events [(onset, voice, [midi...],
    quarters, tied)] or (None, reason).  Notes with one onset and one length are a chord of
    voice 0 where nothing overlaps; otherwise two voices: at every onset the notes still free go
    to the voice that has ended, the higher note to voice 1 when both are free."""
    ns = sorted({(Fraction(o), int(m), Fraction(d), t) for o, m, d, t in notes},
                key=lambda n: (n[0], -n[1]))
    groups = {}
    for o, m, d, t in ns:
        groups.setdefault(o, []).append((m, d, t))
    ons = sorted(groups)
    plain = all(len({d for _m, d, _t in g}) == 1 for g in groups.values()) and \
        all(o + groups[o][0][1] <= o2 for o, o2 in zip(ons, ons[1:]))
    if plain:
        out = []
        for o in ons:
            g = groups[o]
            ties = {t for _m, _d, t in g}
            out.append((o, 0, sorted(m for m, _d, _t in g), g[0][1], ties.pop() if len(ties) == 1 else None))
        return out, None
    end = {1: Fraction(0), 2: Fraction(0)}
    last = {1: None, 2: None}
    out = []
    for o in ons:
        g = groups[o]
        if len(g) > 2:
            return None, "three_notes"
        free = [v for v in (1, 2) if end[v] <= o]
        if len(g) > len(free):
            return None, "three_voices"
        if len(g) == 2:
            pick = [(1, g[0]), (2, g[1])]          # g is sorted high to low
        elif len(free) == 1:
            pick = [(free[0], g[0])]
        else:
            # both voices are free: the voice whose last note is nearer in pitch; no last notes:
            # voice 1
            def far(v):
                return abs(last[v] - g[0][0]) if last[v] is not None else (0 if v == 1 else 1)
            pick = [(min((1, 2), key=lambda v: (far(v), v)), g[0])]
        for v, (m, d, t) in pick:
            out.append((o, v, [m], d, t))
            end[v], last[v] = o + d, m
    return sorted(out, key=lambda e: (e[0], e[1])), None


def staff_events(voices):
    """the input's voices of one bar -> events [(onset, voice, [midi], quarters, tied)] or
    (None, reason).  One list: split_voices; two lists: voice 1 and voice 2, each one line
    (a chord inside one of them -> no target)."""
    vs = [v for v in voices if v]
    if not vs:
        return None, "empty"
    if len(voices) == 1:
        return split_voices(voices[0])
    if len(voices) > 2:
        return None, "three_voices"
    out = []
    for vi, v in enumerate(voices, start=1):
        ns = sorted((Fraction(o), int(m), Fraction(d), t) for o, m, d, t in v)
        if any(b[0] < a[0] + a[2] for a, b in zip(ns, ns[1:])):
            return None, "voice_overlaps"
        out += [(o, vi, [m], d, t) for o, m, d, t in ns]
    return sorted(out, key=lambda e: (e[0], e[1])), None


def spellings(midi, clef, shift):
    """the staff positions a sounding MIDI pitch can stand at: [(pos, alter)], natural first
    (no double sharps or flats: such a note finds no head and its bar gets no target)."""
    w = midi - shift
    out = []
    for alter in (0, 1, -1):
        n = w - alter
        if n % 12 in T.SEMI:
            d = (n // 12 - 1) * 7 + T.SEMI.index(n % 12)
            out.append((d - T.CLEF_BOTTOM[clef], alter))
    return out


def key_alter(key, step):
    """the key signature's alteration of a scale step (0 = C .. 6 = B)."""
    if key > 0:
        return int(step in [3, 0, 4, 1, 5, 2, 6][:key])
    return -int(step in [6, 2, 5, 1, 4, 0, 3][:-key])


def heads_of(maps):
    """the strip's head candidates [(x, pos)] and barline cuts."""
    from . import headread as H
    objs, cuts = H.propose(maps)
    return [(o["x"], H.pos_of_y(o["y"])) for o in objs if o["typ"] == H.TYP_HEAD], cuts


def bar_heads(heads, x0, x1):
    return [(x, p) for x, p in heads if x0 <= x <= x1]


def fit_clef(bars_ev, ranges, heads, key=0, clefs=None, shifts=SHIFTS):
    """-> (clef, shift, share, second share) with the most text notes on a head, or None.  Only
    the notes of the key's scale count, each at its one position (a spelling with an accidental
    would let a clef one step off fit as well)."""
    res = []
    for clef in (clefs or T.CLEFS):
        for sh in shifts:
            n = ok = 0
            for ev, (x0, x1) in zip(bars_ev, ranges):
                if ev is None or x0 is None:
                    continue
                hp = [p for _x, p in bar_heads(heads, x0, x1)]
                for _o, _v, ms, _d, _t in ev:
                    for m in ms:
                        ps = [p for p, a in spellings(m, clef, sh)
                              if a == key_alter(key, (p + T.CLEF_BOTTOM[clef]) % 7)]
                        if len(ps) != 1:
                            continue
                        n += 1
                        ok += any(abs(h - ps[0]) <= POS_TOL for h in hp)
            if n:
                res.append((ok / n, clef, sh, n))
    if not res:
        return None
    res.sort(key=lambda r: (-r[0], T.CLEFS.index(r[1]), abs(r[2]), r[2]))
    best = res[0]
    # the next best that puts the notes elsewhere (a clef an octave off with the octave in the
    # shift gives the same staff positions: not a rival)
    def place(r):
        return 12 * T.CLEF_BOTTOM[r[1]] + 7 * r[2]
    second = next((r[0] for r in res[1:] if place(r) != place(best)), 0.0)
    return best[1], best[2], best[0], second


def spell(midi, clef, shift, key, hp):
    """the staff position of a text note among the bar's head positions hp: the one spelling
    with a head; of several, the one that follows the key signature.  -> pos, or None and the
    reason."""
    fit = [(p, a) for p, a in spellings(midi, clef, shift) if any(abs(h - p) <= POS_TOL for h in hp)]
    if not fit:
        return None, "no_head"
    if len(fit) > 1:
        fit = [(p, a) for p, a in fit if a == key_alter(key, (p + T.CLEF_BOTTOM[clef]) % 7)]
    if len(fit) != 1:
        return None, "spelling"
    if not T.POS_MIN <= fit[0][0] <= T.POS_MAX:
        return None, "range"
    return fit[0][0], None


def bar_tokens(ev, clef, shift, key, heads, x0, x1, stat):
    """one bar's events -> (tokens, cols, ties unknown) or None (no target; the reason is
    counted)."""
    hb = bar_heads(heads, x0, x1)
    hp = [p for _x, p in hb]
    evs, want = [], []
    for o, v, ms, d, t in ev:
        vd = dur_value(d)
        if vd is None:
            stat["bars_out_value"] += 1
            return None
        hs = []
        for m in ms:
            pos, why = spell(m, clef, shift, key, hp)
            if pos is None:
                stat[f"bars_out_{why}"] += 1
                return None
            hs.append((pos, None))
            want.append((o, pos, m))
        hs.sort()
        if len({p for p, _a in hs}) != len(hs):
            stat["bars_out_chord_unison"] += 1
            return None
        evs.append({"kind": "note", "heads": hs, "pos": hs[0][0], "acc": None, "value": vd[0],
                    "dots": vd[1], "tup": vd[2], "voice": v, "tie": bool(t), "_o": o, "_t": t})
    # the bar's head candidates must be the text's heads: as many, or fewer by the heads two
    # voices share on one pitch at one onset (inside the bar's own x range: no padding)
    if len({(o, p) for o, p, _m in want}) != len(set(want)):
        stat["bars_out_one_position"] += 1          # two pitches of one onset on one position
        return None
    uni = len(want) - len(set(want))
    if not (len(want) - uni <= len(hp) <= len(want)):
        stat["bars_out_head_count"] += 1
        stat["bars_out_head_count_%+d" % max(-3, min(3, len(hp) - len(want)))] += 1
        return None
    toks, cols, cur = [], [], None
    for i, e in enumerate(evs):
        toks += T.event_tokens(e)
        if cur is None or e["_o"] != cur:
            cols.append([])
            cur = e["_o"]
        cols[-1].append(i)
    return toks + ["|"], cols, any(e["_t"] is None for e in evs)


def staff_row(st_in, maps, j, set_name, stat):
    """one input staff -> a label row or None."""
    heads, _cuts = heads_of(maps)
    W = maps.shape[2]
    bars_in = st_in["bars"]
    nb = len(bars_in)
    if all(b.get("x0") is None for b in bars_in):
        # no note ranges given: the detector's barlines must give the bar count
        if len(_cuts) not in (nb, nb - 1):
            stat["staves_out_barcount"] += 1
            return None
        ed = [0.0] + [float(c) for c in _cuts[:nb - 1]] + [float(W)]
        ranges = [(ed[k], ed[k + 1]) for k in range(nb)]
    else:
        # x0..x1 = where the bar's notes lie: the bar is the stretch between the detector's
        # barlines around them (a barline inside them: no range; a missed barline makes the
        # stretch two bars, which the head count then refuses)
        ranges = []
        for b in bars_in:
            x0, x1 = b.get("x0"), b.get("x1")
            if x0 is None or any(x0 < c < x1 for c in _cuts):
                ranges.append((None, None))
                continue
            ranges.append((max([float(c) for c in _cuts if c <= x0], default=0.0),
                           min([float(c) for c in _cuts if c >= x1], default=float(W))))
        for k in range(nb - 1):
            if ranges[k][0] is not None and ranges[k] == ranges[k + 1]:
                stat["bars_out_shared_range"] += 1
    bars_ev = []
    for b in bars_in:
        if b.get("voices") is None:
            bars_ev.append(None)
            continue
        ev, why = staff_events(b["voices"])
        if ev is None:
            stat[f"bars_out_{why}"] += 1
        bars_ev.append(ev)
    if not any(e is not None for e in bars_ev):
        stat["staves_out_no_bar"] += 1
        return None
    clef, shift = st_in.get("clef"), st_in.get("shift")
    if clef is None or shift is None:
        f = fit_clef(bars_ev, ranges, heads, key=int(st_in.get("key") or 0), clefs=[clef] if clef else None,
                     shifts=[shift] if shift is not None else SHIFTS)
        if f is None or f[2] < FIT_MIN or f[2] - f[3] < FIT_MARGIN:
            stat["staves_out_clef_fit"] += 1
            stat["staves_out_clef_fit_" + ("none" if f is None else "low%d" % int(f[2] * 10)
                                           if f[2] < FIT_MIN else "margin")] += 1
            return None
        clef, shift = f[0], f[1]
    toks = [f"ctx:{st_in['ctx']}" if f"ctx:{st_in.get('ctx')}" in T.TOK else "ctx:?", f"clef:{clef}",
            f"key:{int(st_in.get('key') or 0)}"]
    spans, forced, brs, tie_unknown = [], [], [], False
    for b, ev, (x0, x1) in zip(bars_in, bars_ev, ranges):
        if ev is not None and x0 is None:
            stat["bars_out_no_range"] += 1
        res = bar_tokens(ev, clef, shift, int(st_in.get("key") or 0), heads, x0, x1, stat) \
            if ev is not None and x0 is not None else None
        bt, cols = (res[0], res[1]) if res else (["|"], [])
        tie_unknown |= bool(res and res[2])
        spans.append([len(toks), len(toks) + len(bt) - 1])
        toks += bt
        forced.append(res is not None)
        brs.append({"bar": b.get("bar"), "truth": "cv" if res else None, "cols": cols, "recur": False,
                    "homr": None, "cons": False, "agree": False, "homr1": False, "hall": False, "v1": None})
        if res:
            stat["bars"] += 1
            stat["bars_voices" if "v1" in bt or "v2" in bt else "bars_chord" if "+" in bt else "bars_plain"] += 1
    if not any(forced):
        stat["staves_out_no_target"] += 1
        return None
    toks.append("<eos>")
    unknown = list(UNKNOWN) + (["tie"] if tie_unknown or st_in.get("ties") == "unknown" else [])
    stat["staves"] += 1
    return {"id": st_in["id"], "j": j, "mvt": st_in.get("mvt") or 0, "src": st_in["src"],
            "voice": st_in["part"], "unit": st_in.get("unit"), "width": int(W), "clef": clef,
            "key": int(st_in.get("key") or 0), "shift": shift, "bars": brs, "_set": set_name,
            "cv": {"unknown": sorted(unknown)},
            "sets": {"truth": {"ids": [T.TOK[t] for t in toks], "spans": spans, "forced": forced,
                               "minp": [1.0] * nb, "free": [True] * nb}}}


def is_cv(row):
    return bool(row.get("cv"))


def cmd_rows(a):
    from . import reader_real as R
    k, n = (int(x) for x in a.shard.split("/"))
    meta = {}
    for f in sorted(glob.glob(os.path.join(a.pages or a.strips, "pages-*.jsonl"))):
        for line in open(f):
            p = json.loads(line)
            meta.setdefault(p["id"], p)
    staves = [json.loads(l) for l in open(a.input)]
    staves.sort(key=lambda s: (s["src"], s["id"], s.get("j", -1), s.get("y", 0), s["part"], s.get("unit") or ""))
    os.makedirs(a.out, exist_ok=True)
    stat = Counter()
    seen = set()
    with open(os.path.join(a.out, f"labels-{k}of{n}.jsonl"), "w") as out:
        for si, s in enumerate(staves):
            if si % n != k:
                continue
            stat["staves_in"] += 1
            sf = R.strip_file(a.strips, s["id"])
            if not os.path.exists(sf):
                stat["staves_out_no_strips"] += 1
                continue
            z = np.load(sf)
            j = s.get("j")
            sc = None
            if j is None:
                p = meta.get(s["id"])
                if p is None:
                    stat["staves_out_no_page_meta"] += 1
                    continue
                d = [abs(y - s["y"]) / p["sp"] for _x0, _x1, y in p["staves"]]
                j = int(np.argmin(d))
                if d[j] > Y_TOL or not p["strip_ok"][j]:
                    stat["staves_out_no_strip"] += 1
                    continue
                sc = (max(0, int(p["staves"][j][0] - PAD * p["sp"])), SP / p["sp"])
            if f"m{j}" not in z.files:
                stat["staves_out_no_strip"] += 1
                continue
            if (s["id"], j) in seen:
                stat["staves_out_strip_twice"] += 1
                continue
            if s.get("xs") == "page":
                if sc is None:
                    p = meta.get(s["id"])
                    if p is None or j >= len(p["staves"]):
                        stat["staves_out_no_page_meta"] += 1
                        continue
                    sc = (max(0, int(p["staves"][j][0] - PAD * p["sp"])), SP / p["sp"])
                # the bars' x ranges are page pixels: to strip pixels
                for b in s["bars"]:
                    if b.get("x0") is not None:
                        b["x0"], b["x1"] = (b["x0"] - sc[0]) * sc[1], (b["x1"] - sc[0]) * sc[1]
            row = staff_row(s, z[f"m{j}"], j, a.set, stat)
            if row is None:
                continue
            seen.add((s["id"], j))
            out.write(json.dumps(row, sort_keys=True) + "\n")
    json.dump(dict(sorted(stat.items())), open(os.path.join(a.out, f"labels-{k}of{n}.stat.json"), "w"),
              indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(stat.items())), sort_keys=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("rows")
    b.add_argument("--input", required=True)
    b.add_argument("--strips", required=True, help="label / strips dir (strips/<id>.npz or <id>.npz)")
    b.add_argument("--pages", default=None, help="dir with the strips' pages-*.jsonl (default: --strips)")
    b.add_argument("--out", required=True)
    b.add_argument("--set", required=True)
    b.add_argument("--shard", default="0/1")
    b.set_defaults(fn=cmd_rows)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
