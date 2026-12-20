#!/usr/bin/env python3
"""Learned notation graph, part 4: the deterministic DECODER and the reader.

strip -> nodes (graph_nodes) -> every candidate pair scored by the pair classifier
(graph_model) -> graph -> music in the reader's bar token format (reader_tokens), one note per
head node, with a confidence per note and per bar and a reason where a bar is left open:

  heads       head_kind: "not a head" dropped, grace heads left out (not scored marks-agnostic)
  stem        the candidate stem with the highest link probability > 0.5, else none
  chord       heads on one stem are one event; stemless heads join by head_head > 0.5
  value       hollow + no stem = whole, hollow + stem = half, filled + stem = quarter halved
              once per beam line (stem_beam multiplicities) and flag (stem_flag); filled without
              a stem: open ("stemless")
  dots        each dot node goes to the head (or rest) it links to most strongly (> 0.5)
  accidental  each accidental node to the head it links to most strongly; its kind = its class
  tie         head_tie > 0.5 and the arc's right end lands on a head of the same position, or no
              head is near its end and the staff's next head has the same position (an arc drawn
              short or split at a barline), or the head is the staff's last; else it is a slur
  triplet     the event's heads' mean head_t3 > 0.5; fermata: script_ferm > 0.5, nearest event
  rests       rest_val argmax (0 = not a rest: dropped), dots as above
  bars        graph_nodes.bars; events in x order
Open (the bar keeps its tokens, but has no answer): two voices (events of one bar overlap in x),
a stemless filled head, a hollow head with beams, the bar's length differs from the metre the
caller gives (bar_q), a clef / key / repeat inside the staff (written as ?clef ?key ?rep),
or the bar confidence (product of the chosen outcomes' probabilities) below OPEN_CONF.

Usage:
  graph_read.py eval --labels DIR[,DIR] --model graph.pt --staves OUT.jsonl
        [--strips DIR] [--movements M.json] [--bar-q label|movement|staff|none]
        [--split all|hparts-test] [--shard K/N] [--threads 1]
"""
import argparse
import json
import os
import sys
from fractions import Fraction

import numpy as np

from . import graph_nodes as G
from . import reader_tokens as T

OPEN_CONF = 0.5
VALUES = {0: 4, 1: 8, 2: 16, 3: 32, 4: 64}
ACC = {"#": 1, "b": -1, "n": 0, "x": 2}


class GraphReader:
    def __init__(self, path, device="cpu"):
        from . import graph_model as M
        import torch
        self.torch = torch
        self.M = M
        self.model = M.load(path, device)
        self.device = device
        self.path = path

    def score(self, stack, nds, cands):
        by = {d["i"]: d for d in nds}
        P = {}
        known = set(self.model.rels)
        cands = [c for c in cands if c[0] in known]    # an older model: its relations only
        if not cands:
            return P
        imgs, geos, rels = [], [], []
        for rel, a, b in cands:
            img, g = G.crop(stack, rel, by[a], by[b] if b >= 0 else None, nds)
            imgs.append(img)
            geos.append(g)
            rels.append(G.REL_ID[rel])
        with self.torch.no_grad():
            for k in range(0, len(cands), 1024):
                x = self.M.to_input(np.stack(imgs[k:k + 1024]), np.stack(geos[k:k + 1024]),
                                    np.array(rels[k:k + 1024]), self.device)
                for c, p in zip(cands[k:k + 1024], self.M.probs(self.model, *x)):
                    P[c] = p
        return P

    def read(self, maps, grey, bar_q=None):
        nds = G.nodes(maps)
        segs = G.bars(maps, nds)
        cands = G.candidates(nds)
        stack = G.channel_stack(maps, grey)
        P = self.score(stack, nds, cands)
        return decode(nds, segs, cands, P, bar_q=bar_q)


def _best(P, rel, a, bs):
    """(b, p) of the candidate with the highest link probability (class 1 + of a binary link)."""
    best = (None, 0.0)
    for b in bs:
        p = P[(rel, a, b)]
        v = float(p[1:].sum())
        if v > best[1] or (v == best[1] and best[0] is not None and b < best[0]):
            best = (b, v)
    return best


def clef_key(nds, x_first):
    """clef and key of the staff start (nodes left of the first event).  The detector splits a
    C clef into pieces (its bars and curls) and calls bits of the system bracket clefs too:
    the clef is the union of the clef pieces around the largest piece that is at least a space
    wide; its kind is the majority of that union, a C clef's line the middle of the union."""
    pre = [d for d in nds if d["cx"] < x_first]
    # not the system bracket left of the staff (the strip starts 1.5 spaces before the staff's
    # left end; bracket pieces are classed C clef at times) nor a "C clef" taller than 5 spaces
    pieces = [d for d in pre if d["kind"] == "clef" and d["sub"] != "8"
              and abs(d["cy"] - G.CENTRE) <= 4 * G.PX_SP and d["x0"] >= 1.2 * G.PX_SP
              and not (d["sub"] == "c" and d["y1"] - d["y0"] + 1 > 5 * G.PX_SP)]
    wide = [d for d in pieces if d["x1"] - d["x0"] + 1 >= G.PX_SP]
    clef, conf = None, 1.0
    if wide:
        c0 = max(wide, key=lambda d: (d["area"], d["x1"]))
        grp = [d for d in pieces if d["x1"] >= c0["x0"] - 1.5 * G.PX_SP and d["x0"] <= c0["x1"] + 1.5 * G.PX_SP]
        area = {}
        for d in grp:
            area[d["sub"]] = area.get(d["sub"], 0) + d["area"]
        sub = max(area, key=lambda k: (area[k], k))
        conf = area[sub] / sum(area.values())
        if sub == "g":
            eight = any(d["kind"] == "clef" and d["sub"] == "8" and abs(d["cx"] - c0["cx"]) < 2 * G.PX_SP
                        for d in nds)
            clef = "treble_8" if eight else "treble"
        elif sub == "f":
            clef = "bass"
        else:
            g = [d for d in grp if d["sub"] == "c"]
            y0, y1 = min(d["y0"] for d in g), max(d["y1"] for d in g)
            p = G.pos_of((y0 + y1) / 2)
            line = min((0, 4, 6), key=lambda q: (abs(q - p), q))
            clef = {0: "soprano", 4: "alto", 6: "tenor"}[line]
            if abs(line - p) > 1:
                conf *= 0.5
    ks = [d for d in pre if d["kind"] == "key" and (not wide or d["cx"] > c0["x0"])]
    sh = sum(1 for d in ks if d["sub"] == "23")
    fl = sum(1 for d in ks if d["sub"] == "24")
    key = sh if sh >= fl else -fl
    return clef or "treble", max(-7, min(7, key)), conf


def decode(nds, segs, cands, P, bar_q=None):
    by = {d["i"]: d for d in nds}
    cb = {}
    for rel, a, b in cands:
        cb.setdefault(rel, {}).setdefault(a, []).append(b)
    lo_all = segs[0][0] if segs else 0
    heads, rests = [], []
    for d in nds:
        if d["kind"] not in ("head", "rest") or not G._in_staff(d) or d["cx"] < lo_all:
            continue
        if d["kind"] == "head":
            pk = P.get(("head_kind", d["i"], -1))
            k = int(np.argmax(pk)) if pk is not None else 0
            if k != 0:
                continue
            d["_conf"] = float(pk[0]) if pk is not None else 0.5
            heads.append(d)
        else:
            pv = P.get(("rest_val", d["i"], -1))
            k = int(np.argmax(pv)) if pv is not None else 0
            if k == 0:
                continue
            d["_val"], d["_conf"] = G.REST_VALUES[k], float(pv[k])
            rests.append(d)
    hid = {h["i"] for h in heads}
    # stems
    stem = {}
    for h in heads:
        s, p = _best(P, "head_stem", h["i"], cb.get("head_stem", {}).get(h["i"], []))
        if s is not None and p > 0.5:
            stem[h["i"]] = s
            h["_conf"] *= p
        else:
            h["_conf"] *= 1 - p
    # events: union-find over shared stems and chord links of stemless heads
    par = {h["i"]: h["i"] for h in heads}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    by_stem = {}
    for i, s in stem.items():
        by_stem.setdefault(s, []).append(i)
    for s, hs in by_stem.items():
        for i in hs[1:]:
            par[find(i)] = find(hs[0])
    for (rel, a, b), p in P.items():
        if rel != "head_head" or a not in hid or b not in hid or p[1] <= 0.5:
            continue
        sa, sb = stem.get(a), stem.get(b)
        if sa is not None and sb is not None and sa != sb:
            continue
        par[find(a)] = find(b)
    groups = {}
    for h in heads:
        groups.setdefault(find(h["i"]), []).append(h)
    # dots, accidentals: each node to its strongest partner
    dot_to, acc_to = {}, {}
    for rel, target in (("head_dot", dot_to), ("rest_dot", dot_to), ("head_acc", acc_to)):
        for a, bs in cb.get(rel, {}).items():
            for b in bs:
                p = float(P[(rel, a, b)][1])
                if p > 0.5 and p > target.get(b, (None, 0.0))[1]:
                    target[b] = (a, p)
    dots_of, acc_of = {}, {}
    for d, (a, p) in dot_to.items():
        dots_of.setdefault(a, []).append((d, p))
    for x, (a, p) in acc_to.items():
        if p > acc_of.get(a, (None, 0.0))[1]:
            acc_of[a] = (x, p)
    events = []
    for g, hs in groups.items():
        hs = sorted(hs, key=lambda d: (d["pos"], d["cx"]))
        conf = float(np.prod([h["_conf"] for h in hs]))
        why = None
        s = stem.get(hs[0]["i"])
        hollow = sum(1 for h in hs if h["sub"] == "hollow") * 2 > len(hs)
        if len({h["sub"] for h in hs}) > 1:
            conf *= 0.5
        n = 0
        if s is not None:
            # the value: the stem's beam-line + flag count; the per-component edges check it
            n_pairs, sure_pair, any_cand = 0, False, False
            for rel in ("stem_beam", "stem_flag"):
                for b in cb.get(rel, {}).get(s, []):
                    any_cand = True
                    p = P[(rel, s, b)]
                    k = int(np.argmax(p))
                    n_pairs += k
                    sure_pair |= k > 0 and float(p[k]) > 0.9
            pn = P.get(("stem_nbeam", s, -1))
            if pn is not None:
                n = int(np.argmax(pn))
                conf *= float(pn[n])
                if n > 0 and not any_cand:
                    conf *= 0.3                  # beams counted where no beam / flag is near
                elif n == 0 and sure_pair:
                    conf *= 0.5
            else:
                n = n_pairs
        if hollow:
            value = 2 if s is not None else 1
            if n:
                why = "hollow_beamed"
        elif s is None:
            value, why = 4, "stemless"
        else:
            value = VALUES.get(n)
            if value is None:
                value, why = 64, "beams"
        heads_t = []
        for h in hs:
            a = acc_of.get(h["i"])
            if a is not None:
                conf *= a[1]
                heads_t.append((h["pos"], ACC.get(G.acc_kind(by[a[0]]))))
            else:
                heads_t.append((h["pos"], None))
        nd = 0
        for h in hs:
            ds = dots_of.get(h["i"], [])
            nd = max(nd, min(2, len(ds)))
            for _d, p in ds:
                conf *= p
        t3p = [float(P[("head_t3", h["i"], -1)][1]) for h in hs if ("head_t3", h["i"], -1) in P]
        t3 = bool(t3p) and float(np.mean(t3p)) > 0.5
        if t3p:
            conf *= max(float(np.mean(t3p)), 1 - float(np.mean(t3p)))
        x = float(np.mean([h["cx"] for h in hs]))
        events.append({"kind": "note", "heads": heads_t, "pos": heads_t[0][0], "acc": heads_t[0][1],
                       "value": value, "dots": nd, "tup": 3 if t3 else 0, "tie": False, "ferm": False,
                       "x": x, "x0": min(h["x0"] for h in hs), "x1": max(h["x1"] for h in hs),
                       "conf": conf, "why": why, "_heads": hs, "stem": s})
    for r in rests:
        ds = dots_of.get(r["i"], [])
        conf = r["_conf"] * float(np.prod([p for _d, p in ds])) if ds else r["_conf"]
        events.append({"kind": "rest", "value": r["_val"], "dots": min(2, len(ds)), "tup": 0,
                       "x": r["cx"], "x0": r["x0"], "x1": r["x1"], "conf": conf, "why": None,
                       "tie": False, "ferm": False})
    events.sort(key=lambda e: (e["x"], e["kind"]))
    # ties: arc from a head whose right end lands on a head of the same position
    all_heads = sorted(heads, key=lambda d: d["cx"])
    for e in events:
        if e["kind"] != "note":
            continue
        for h in e["_heads"]:
            arc, p = _best(P, "head_tie", h["i"], cb.get("head_tie", {}).get(h["i"], []))
            if arc is None or p <= 0.5:
                if arc is not None:
                    e["conf"] *= 1 - p
                continue
            c = by[arc]
            tgt = [g for g in all_heads if g["cx"] > h["cx"] + G.PX_SP and abs(g["cx"] - c["rx"]) <= 2.5 * G.PX_SP
                   and abs(g["cy"] - c["ry"]) <= 2 * G.PX_SP]
            later = [g for g in all_heads if g["cx"] > h["cx"] + G.PX_SP]
            last = not later
            # the next head of the staff (an arc drawn short of it, or split at a barline, still
            # ties when the next note has the same position)
            nxt = min(later, key=lambda g: (g["cx"], g["cy"])) if later else None
            nxt_same = nxt is not None and nxt["pos"] == h["pos"] and abs(nxt["cy"] - h["cy"]) <= 0.6 * G.PX_SP
            if any(g["pos"] == h["pos"] for g in tgt) or (last and not tgt) or (not tgt and nxt_same):
                e["tie"] = True
                e["conf"] *= p
            else:
                e["conf"] *= 0.8
    # fermatas
    for (rel, a, _b), p in P.items():
        if rel != "script_ferm" or p[1] <= 0.5:
            continue
        s = by[a]
        near = [e for e in events if e["kind"] == "note" and e["x0"] - 1.5 * G.PX_SP <= s["cx"] <= e["x1"] + 1.5 * G.PX_SP]
        if near:
            e = min(near, key=lambda e: abs(e["x"] - s["cx"]))
            e["ferm"] = True
            e["conf"] *= float(p[1])
    # bars
    x_first = min([e["x0"] for e in events] + [segs[0][1] if segs else 0])
    clef, key, ck_conf = clef_key(nds, x_first)
    toks = ["<bos>", "ctx:?", f"clef:{clef}", f"key:{key}"]
    tok_p = [1.0, 1.0, ck_conf, 1.0]
    bars_out = []
    mid_clefs = [d for d in nds if d["kind"] == "clef" and d["sub"] != "8" and d["cx"] > x_first]
    mid_keys = [d for d in nds if d["kind"] == "key" and d["cx"] > x_first + 2 * G.PX_SP
                and d["i"] not in acc_to]
    for bi, (lo, hi, kind) in enumerate(segs):
        evs = [e for e in events if lo <= e["x"] <= hi]
        why = next((e["why"] for e in evs if e["why"]), None)
        conf = float(np.prod([e["conf"] for e in evs])) if evs else 0.0
        bt = []
        # a clef / key / repeat inside the staff: the bar is left open (the "?" flags are not
        # written: the labels hold them rarely, a wrong one would make the bar wrong)
        if any(lo <= d["cx"] <= hi for d in mid_clefs):
            why = why or "clef_change"
        if any(lo <= d["cx"] <= hi for d in mid_keys):
            why = why or "key_change"
        for a_, b_ in zip(evs, evs[1:]):
            if b_["x0"] <= a_["x1"] - 0.3 * G.PX_SP or abs(b_["x"] - a_["x"]) < 0.6 * G.PX_SP:
                why = why or "voices"
        for e in evs:
            bt += T.event_tokens(e)
        total = sum((T.quarters(e["value"], e["dots"], e["tup"]) for e in evs), Fraction(0))
        full_rest = len(evs) == 1 and evs[0]["kind"] == "rest" and evs[0]["value"] == 1 and not evs[0]["dots"]
        if bar_q is not None and total != bar_q and not full_rest:
            why = why or "fill"
        if kind == "repeat" or (bi and segs[bi - 1][2] == "repeat"):
            why = why or "repeat"
        if not evs:
            why = why or "empty"
        if why is None and conf < OPEN_CONF:
            why = "low_conf"
        bt.append("|")
        toks += bt
        tok_p += [conf] * len(bt)
        bars_out.append({"conf": round(conf, 4), "open": why, "total": str(total), "x": [int(lo), int(hi)],
                         "notes": [round(e["conf"], 4) for e in evs]})
    toks.append("<eos>")
    tok_p.append(1.0)
    return {"tokens": toks, "ids": [T.TOK[t] for t in toks], "p": tok_p, "bars": bars_out,
            "clef": clef, "key": key}


def bar_q_of(r, mode, movements):
    if mode == "label":
        ct = next((T.VOCAB[t] for t in r["sets"]["truth"]["ids"]
                   if T.VOCAB[t].startswith("ctx:") and "/" in T.VOCAB[t]), None)
        if ct:
            num, den = (int(x) for x in ct[4:].split("/"))
            return Fraction(4 * num, den)
    if mode == "movement":
        t_ = (movements.get(str(r.get("mvt"))) or {}).get("time", "?")
        if "/" in str(t_):
            num, den = (int(x) for x in t_.split("/"))
            return Fraction(4 * num, den)
    return None


def cmd_eval(a):
    import torch
    from .graph_labels import hparts_test
    from .reader_markeval import load_rows
    from .reader_real import strip_file
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(a.threads)
    rd = GraphReader(a.model)
    movements = json.load(open(a.movements)) if a.movements else {}
    rows = load_rows(a.labels)
    k, n = (int(x) for x in a.shard.split("/"))
    out = open(a.staves, "w")
    for i, r in enumerate(rows):
        if i % n != k:
            continue
        if a.split == "hparts-test" and not hparts_test(r):
            continue
        z = np.load(strip_file(a.strips or r["_dir"], r["id"]))
        bq = bar_q_of(r, a.bar_q, movements)
        res = rd.read(z[f"m{r['j']}"], z[f"g{r['j']}"], bar_q=bq)
        s = r["sets"]["truth"]
        n_lab = len(s["spans"])
        n_rd = sum(1 for t in res["tokens"] if t == "|")
        out.write(json.dumps({"id": r["id"], "j": r["j"], "src": r.get("src"), "unit": r.get("unit"),
                              "mvt": r.get("mvt"), "voice": r.get("voice"),
                              "n_lab": n_lab, "n_rd": n_rd, "rd": res["tokens"], "bars": res["bars"],
                              "bar_q": str(bq) if bq is not None else None}, sort_keys=True) + "\n")
    out.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--labels", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--staves", required=True)
    e.add_argument("--strips", default=None)
    e.add_argument("--movements", default=None)
    e.add_argument("--bar-q", choices=("label", "movement", "staff", "none"), default="none")
    e.add_argument("--split", choices=("all", "hparts-test"), default="all")
    e.add_argument("--shard", default="0/1")
    e.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    return {"eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
