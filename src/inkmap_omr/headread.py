#!/usr/bin/env python3
"""Head reader (20 Dec 2026, prototype): one answer per detected object of a staff strip.

The sequence reader (M9) writes a bar as tokens and has nothing that ties a written note to one
object on the page; its remaining errors on engravings are counts (a run one note short), rests
and values.  This reader starts from the detector's objects instead:

  objects   every note-head candidate of the strip (peaks of the distance transform of the
            head classes 2 + 16, so two heads that touch are two candidates), every rest
            candidate (class 5 components, near pieces joined) and every barline
            (reader_unexplained.bar_edges); the bars are the spans between the barlines and
            the order inside a bar is the x order: neither is learnt
  model     headread_model.HeadReader: a CNN over the strip (maps + grey), sampled on a
            grid around each object, then a transformer over the objects of the staff (beams,
            chords and bar context are resolved across objects), then per object:
              kind   false | note (one head) | note2 (two heads a second apart, merged into
                     one candidate) | rest | grace
              dpos   staff position minus the one the candidate's height gives (-2..2)
              acc    printed accidental (none # b n ## bb)
              value  1 2 4 8 16 32 64 breve; dots 0-2; triplet; tie; fermata
              pair   two note candidates on one stem (a chord)
  assembly  deterministic: false candidates and graces out, chords = linked pairs, events in
            x order, tokens as reader_tokens writes them; a bar is OPEN (no answer) when its
            printed length is not the metre's, when it holds what the reader does not write
            (two voices, a flag), or when its confidence is under the threshold.  Every bar
            and note carries a confidence: the product of the decisions it took.

Training labels (cmd build): the bar token labels of the real sets (and the exact tokens of the
synthetic strips) aligned to the candidates bar by bar.  A bar is used only where the alignment
is unambiguous: a dynamic programme over the candidates in x order matches every label event to
consecutive candidates whose heights fit its staff positions (a candidate left over is a false
detection; two label heads a second apart may share one candidate) and the best alignment must
beat the second best by a margin.  Bars with two voices, flags, grace chords, or a different
bar count than the detector's barlines are left out (and counted).

Strip geometry (reader_data.strip): 128 px high, 8 px per staff space, the staff centre at
row 63.5, so staff position p (p0 = bottom line) sits at row Y0 - 4 p.

Usage:
  headread.py build --rows SET=DIR[:GOLD][,...] --out ANN.jsonl [--shard K/N] [--exclude-mvts 1,5,12,23]
                    [--pages-mod 4:1]     (leave out the rows whose page index % 4 == 1)
  headread.py build-synth --synth DIR --out ANN.jsonl [--shard K/N] [--max-pages N]
  headread.py stats ANN.jsonl ...
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

from . import reader_tokens as T

SP = 8.0                     # strip px per staff space
Y0 = 79.5                    # strip row of staff position 0 (the bottom line)
HEADS = (2, 16)
HOLLOW = 16
REST = 5
BARLINES = (26, 27, 28)
SURE = 128
MIN_HEAD = 0.3               # sp^2
MIN_REST = 0.12
PEAK_MERGE = 0.75            # sp: two distance-transform peaks closer than this are one head
ONE_W, ONE_H = 1.75, 1.5     # sp: a head component this small is one head (no peak search)
CUT_MERGE = 1.5              # sp: barlines closer than this are one bar boundary
TOL = 0.8                    # steps: a candidate fits a label head this far off
XSPAN = 3.0                  # sp: the heads of one chord lie within this width
C_FALSE = 1.0                # alignment cost of a candidate left over (false detection)
C_MERGE = 0.3                # cost of two label heads a second apart sharing one candidate
MARGIN = 0.5                 # the best alignment must beat the second best by this much
REST_OFF = 8.0               # steps: a rest of this staff lies at most this far from the middle line
C_REST = 0.06                # cost per step a rest lies more than 2 steps off the middle line

KINDS = ["false", "note", "note2", "rest", "grace"]
ACC_LIST = [None, 1, -1, 0, 2, -2]                 # none # b n ## bb
VAL_LIST = [1, 2, 4, 8, 16, 32, 64, 0]             # 0 = breve
DPOS = 2                                           # dpos classes -2..2
TYP_HEAD, TYP_REST, TYP_BAR = 0, 1, 2
N_GEO = 12


def pos_of_y(y):
    return (Y0 - y) / 4.0


def bar_cuts(cls):
    """barline x positions (reader_unexplained.bar_edges); lines closer than CUT_MERGE spaces
    (a double bar, a final thin-thick bar, a repeat sign's two lines) are one cut, at their
    mean (NBA heldout4: all 63 staves with more cuts than bars had such a pair)."""
    from .reader_unexplained import bar_edges
    xs = [int(x) for x in bar_edges(cls, SP)]
    out, grp = [], []
    for x in xs:
        if grp and x - grp[-1] >= CUT_MERGE * SP:
            out.append(int(round(sum(grp) / len(grp))))
            grp = []
        grp.append(x)
    if grp:
        out.append(int(round(sum(grp) / len(grp))))
    return out


def _head_peaks(sub):
    """peaks of the distance transform of one head component (bool array) -> [(x, y)] in its
    coordinates: centroid of the component's pixels nearest to each peak."""
    import cv2
    pad = np.pad(sub.astype(np.uint8), 1)
    # a hollow head's mask can be a ring: its peaks would lie around the hole
    cnt, _h = cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(pad, cnt, -1, 1, thickness=cv2.FILLED)
    sub = pad[1:-1, 1:-1].astype(bool)
    h, w = sub.shape
    if w <= ONE_W * SP and h <= ONE_H * SP:
        ys, xs = np.nonzero(sub)
        return [(float(xs.mean()), float(ys.mean()))]
    dt = cv2.distanceTransform(pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
    mx = cv2.dilate(dt, np.ones((5, 5), np.uint8))
    cand = (dt >= mx - 1e-6) & (dt >= 1.5) & sub
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    pk = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        pk.append((float(dt[ys, xs].max()), float(xs.mean()), float(ys.mean())))
    pk.sort(key=lambda p: (-p[0], p[1], p[2]))
    keep = []
    for v, x, y in pk:
        if all((x - a) ** 2 + (y - b) ** 2 >= (PEAK_MERGE * SP) ** 2 for _v, a, b in keep):
            keep.append((v, x, y))
    ky = int(round(h / SP / 1.05))
    if len(keep) < ky and w <= ONE_W * SP:
        # heads stacked on one stem without a waist between them: one peak ridge; cut the
        # component into ky equal bands of rows
        ys, xs = np.nonzero(sub)
        y0, y1 = ys.min(), ys.max() + 1
        out = []
        for k in range(ky):
            m = (ys >= y0 + (y1 - y0) * k / ky) & (ys < y0 + (y1 - y0) * (k + 1) / ky)
            if m.any():
                out.append((float(xs[m].mean()), float(ys[m].mean())))
        return sorted(out)
    if len(keep) <= 1:
        ys, xs = np.nonzero(sub)
        return [(float(xs.mean()), float(ys.mean()))]
    ys, xs = np.nonzero(sub)
    d = np.stack([(xs - a) ** 2 + (ys - b) ** 2 for _v, a, b in keep])
    near = d.argmin(0)
    out = []
    for k in range(len(keep)):
        m = near == k
        out.append((float(xs[m].mean()), float(ys[m].mean())) if m.any() else (keep[k][1], keep[k][2]))
    return sorted(out)


def propose(maps):
    """candidates of a strip (maps uint8 [32, 128, W]) -> (objs, cuts): objs a list of dicts
    {x, y, typ, geo} sorted by (x, y), cuts the barline x positions."""
    import cv2
    cls = maps.argmax(0)
    sure = maps.max(0) >= SURE
    cuts = bar_cuts(cls)
    objs = []
    hm = np.isin(cls, HEADS) & sure
    n, lab, st, _cen = cv2.connectedComponentsWithStats(hm.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < MIN_HEAD * SP * SP:
            continue
        sub = lab[y:y + h, x:x + w] == i
        hol = float((cls[y:y + h, x:x + w][sub] == HOLLOW).mean())
        pk = _head_peaks(sub)
        for px, py in pk:
            objs.append({"x": x + px, "y": y + py, "typ": TYP_HEAD,
                         "w": w / SP, "h": h / SP, "a": a / SP / SP, "hol": hol, "k": len(pk)})
    rm = (cls == REST) & sure
    n, lab, st, _cen = cv2.connectedComponentsWithStats(rm.astype(np.uint8), connectivity=8)
    boxes = [tuple(int(v) for v in st[i]) for i in range(1, n) if st[i][4] >= MIN_REST * SP * SP]
    # join rest pieces whose boxes (grown by 0.4 sp) touch: a 16th rest's two hooks, a broken glyph
    g = int(0.4 * SP)
    groups = []
    for b in sorted(boxes):
        bx = [b[0] - g, b[1] - g, b[0] + b[2] + g, b[1] + b[3] + g, b[4], [b]]
        for G in groups:
            if bx[0] <= G[2] and G[0] <= bx[2] and bx[1] <= G[3] and G[1] <= bx[3]:
                G[0], G[1] = min(G[0], bx[0]), min(G[1], bx[1])
                G[2], G[3] = max(G[2], bx[2]), max(G[3], bx[3])
                G[4] += bx[4]
                G[5].append(b)
                break
        else:
            groups.append(bx)
    for G in groups:
        x0 = min(b[0] for b in G[5])
        y0 = min(b[1] for b in G[5])
        x1 = max(b[0] + b[2] for b in G[5])
        y1 = max(b[1] + b[3] for b in G[5])
        objs.append({"x": (x0 + x1 - 1) / 2, "y": (y0 + y1 - 1) / 2, "typ": TYP_REST,
                     "w": (x1 - x0) / SP, "h": (y1 - y0) / SP, "a": G[4] / SP / SP, "hol": 0.0,
                     "k": len(G[5])})
    # a first segment without any head or rest (clef, key and time before a start barline)
    # is not a bar
    if cuts and not any(o["x"] < cuts[0] for o in objs):
        cuts = cuts[1:]
    for c in cuts:
        objs.append({"x": float(c), "y": 63.5, "typ": TYP_BAR, "w": 0.0, "h": 0.0, "a": 0.0,
                     "hol": 0.0, "k": 0})
    objs.sort(key=lambda o: (o["x"], -o["y"], o["typ"]))
    return objs, cuts


def bar_index(x, cuts):
    """bar of an x position: number of cuts left of it."""
    return int(np.searchsorted(np.asarray(cuts, float), x, side="right"))


def geo(objs, cuts, width):
    """[N, N_GEO] float32 geometry features of the candidates."""
    out = np.zeros((len(objs), N_GEO), np.float32)
    edges = [0.0] + [float(c) for c in cuts] + [float(width)]
    for i, o in enumerate(objs):
        b = bar_index(o["x"], cuts)
        lo, hi = edges[min(b, len(edges) - 2)], edges[min(b + 1, len(edges) - 1)]
        out[i] = [(o["y"] - 63.5) / 32, pos_of_y(o["y"]) / 8, o["w"] / 3, o["h"] / 3, o["a"] / 4,
                  o["hol"], o["k"] / 3, (o["x"] - lo) / SP / 20, (hi - o["x"]) / SP / 20,
                  o["typ"] == TYP_HEAD, o["typ"] == TYP_REST, o["typ"] == TYP_BAR]
    return out


# ---------------------------------------------------------------- label alignment

def bar_units(events):
    """parsed events of one label bar -> alignment units, or (None, reason)."""
    units = []
    for ei, e in enumerate(events):
        if e.get("voice"):
            return None, "voices"
        for g in e.get("graces") or []:
            hs = g.get("heads") or [(g["pos"], g.get("acc"))]
            if len(hs) != 1:
                return None, "grace_chord"
            units.append({"kind": "grace", "pos": [hs[0][0]], "acc": [hs[0][1]], "ev": ei, "e": g})
        if e["kind"] == "rest":
            units.append({"kind": "rest", "ev": ei, "e": e})
        else:
            hs = sorted(e.get("heads") or [(e["pos"], e.get("acc"))], key=lambda h: h[0])
            units.append({"kind": "note", "pos": [p for p, _a in hs], "acc": [a for _p, a in hs],
                          "ev": ei, "e": e})
    return units, None


def _match_note(dets, u, i, g):
    """cost and per-candidate (kind, pos, acc) of label note unit u on candidates i..i+g-1, or
    None.  g = heads, or heads - 1 with one second merged into one candidate."""
    ds = dets[i:i + g]
    if any(d["typ"] != TYP_HEAD for d in ds):
        return None
    if max(d["x"] for d in ds) - min(d["x"] for d in ds) > XSPAN * SP:
        return None
    P, A = u["pos"], u["acc"]
    order = sorted(range(g), key=lambda k: (ds[k]["pd"], ds[k]["x"]))
    best = None
    if g == len(P):
        opts = [(None, [(p, a, 1) for p, a in zip(P, A)])]
    else:
        opts = []
        for m in range(len(P) - 1):
            if P[m + 1] - P[m] == 1 and A[m + 1] is None:
                tg = [(p, a, 1) for p, a in zip(P[:m], A[:m])] + [(P[m] + 0.5, A[m], 2)] + \
                     [(p, a, 1) for p, a in zip(P[m + 2:], A[m + 2:])]
                opts.append((m, tg))
    for m, tg in opts:
        cost, lab = (C_MERGE if m is not None else 0.0), [None] * g
        ok = True
        for k, (p, a, n) in zip(order, tg):
            dd = abs(ds[k]["pd"] - p)
            if dd > TOL:
                ok = False
                break
            cost += dd
            lab[k] = ("note" if n == 1 else "note2", int(p - 0.5) if n == 2 else int(p), a)
        if ok and (best is None or cost < best[0]):
            best = (cost, lab)
    return best


def align_bar(dets, units):
    """2-best dynamic programme: candidates (x order) against label units.
    -> (labels per candidate or None, best cost, second cost)."""
    n, m = len(dets), len(units)
    INF = float("inf")
    # best[i][j] = sorted list of up to 2 (cost, back) for state (i, j)
    best = [[[] for _ in range(m + 1)] for _ in range(n + 1)]
    best[0][0] = [(0.0, None)]

    def push(i, j, c, back):
        L = best[i][j]
        L.append((c, back))
        L.sort(key=lambda t: t[0])
        del L[2:]

    for i in range(n + 1):
        for j in range(m + 1):
            for r, (c, _b) in enumerate(best[i][j]):
                if c == INF:
                    continue
                if i < n:
                    push(i + 1, j, c + C_FALSE, (i, j, r, "false", None))
                if j < m and i < n:
                    u = units[j]
                    if u["kind"] == "rest":
                        off = abs(dets[i]["pd"] - 4)
                        if dets[i]["typ"] == TYP_REST and off <= REST_OFF:
                            push(i + 1, j + 1, c + C_REST * max(0.0, off - 2),
                                 (i, j, r, "rest", None))
                    elif u["kind"] == "grace":
                        d = dets[i]
                        if d["typ"] == TYP_HEAD and abs(d["pd"] - u["pos"][0]) <= TOL:
                            push(i + 1, j + 1, c + abs(d["pd"] - u["pos"][0]),
                                 (i, j, r, "grace", [("grace", u["pos"][0], u["acc"][0])]))
                    else:
                        k = len(u["pos"])
                        for g in {k, k - 1} - {0}:
                            if i + g > n:
                                continue
                            mt = _match_note(dets, u, i, g)
                            if mt is not None:
                                push(i + g, j + 1, c + mt[0], (i, j, r, "note", mt[1]))
    fin = best[n][m]
    if not fin:
        return None, INF, INF
    c1 = fin[0][0]
    c2 = fin[1][0] if len(fin) > 1 else INF
    labs = [None] * n
    i, j, r = n, m, 0
    while (i, j) != (0, 0):
        _c, back = best[i][j][r]
        pi, pj, pr, what, lab = back
        if what == "false":
            labs[pi] = {"kind": "false"}
        elif what == "rest":
            labs[pi] = {"kind": "rest", "unit": pj}
        else:
            for k, (kind, p, a) in enumerate(lab):
                labs[pi + k] = {"kind": kind, "pos": p, "acc": a, "unit": pj}
        i, j, r = pi, pj, pr
    return labs, c1, c2


def obj_labels(dets, labs, units):
    """per candidate the training targets (dict of ints, -1 = no target) and its event id."""
    out = []
    for d, lb in zip(dets, labs):
        t = {"kind": KINDS.index(lb["kind"]), "dpos": -1, "acc": -1, "val": -1, "dots": -1,
             "tup": -1, "tie": -1, "ferm": -1, "ev": -1}
        if lb["kind"] != "false":
            u = units[lb["unit"]]
            e = u["e"]
            t["ev"] = u["ev"] if lb["kind"] != "grace" else -1
            t["val"] = VAL_LIST.index(e["value"]) if e.get("value") in VAL_LIST else -1
            if lb["kind"] != "grace":
                t["dots"] = int(e.get("dots") or 0)
                t["tup"] = int(bool(e.get("tup")))
            if lb["kind"] in ("note", "note2"):
                t["tie"] = int(bool(e.get("tie")))
                t["ferm"] = int(bool(e.get("ferm")))
            if lb["kind"] in ("note", "note2", "grace"):
                dp = int(lb["pos"]) - int(round(d["pd"]))
                t["dpos"] = dp + DPOS if abs(dp) <= DPOS else -1
                t["acc"] = ACC_LIST.index(lb["acc"]) if lb["acc"] in ACC_LIST else -1
        out.append(t)
    return out


def label_staff(maps, bar_toks, use):
    """objects and targets of one labelled strip.
    bar_toks: per label bar its tokens (ending with "|"); use: per bar whether it is trained.
    -> (objs, cuts, targets per object or None, stat Counter)"""
    objs, cuts = propose(maps)
    st = Counter()
    nb = len(bar_toks)
    st["bars"] += sum(1 for u in use if u)
    tg = [None] * len(objs)
    if len(cuts) not in (nb, nb - 1):
        st["bars_out_barcount"] += sum(1 for u in use if u)
        st["staves_barcount"] += 1
        return objs, cuts, tg, st
    for o in objs:
        o["pd"] = pos_of_y(o["y"])
        o["bar"] = bar_index(o["x"], cuts)
    for b in range(nb):
        if not use[b]:
            continue
        toks = bar_toks[b]
        if any(t in T.FLAG_TOKENS for t in toks):
            st["bars_out_flag"] += 1
            continue
        bars = T.parse(["<bos>"] + list(toks))[3]
        events = bars[0] if bars else []
        if not events:
            st["bars_out_empty"] += 1
            continue
        units, why = bar_units(events)
        if units is None:
            st["bars_out_" + why] += 1
            continue
        idx = [i for i, o in enumerate(objs) if o["bar"] == b and o["typ"] != TYP_BAR]
        dets = [objs[i] for i in idx]
        if len(dets) > 160 or len(units) > 80:
            st["bars_out_big"] += 1
            continue
        labs, c1, c2 = align_bar(dets, units)
        if labs is None:
            st["bars_out_noalign"] += 1
            continue
        if c2 - c1 < MARGIN:
            st["bars_out_ambiguous"] += 1
            continue
        st["bars_aligned"] += 1
        st["bars_with_false"] += any(lb["kind"] == "false" for lb in labs)
        st["bars_with_merge"] += any(lb["kind"] == "note2" for lb in labs)
        for i, t in zip(idx, obj_labels(dets, labs, units)):
            t["bar"] = b
            tg[i] = t
    return objs, cuts, tg, st


def label_bar_tokens(row):
    """bar token lists of a real label row (truth set) and which bars are trained."""
    from . import reader_real as R
    s = row["sets"]["truth"]
    lt = [T.VOCAB[t] for t in s["ids"]]
    bars = [lt[lo:hi + 1] for lo, hi in s["spans"]]
    use = [R.bar_weight(row, bi, "truth", recur_out=True)[0] for bi in range(len(bars))]
    return bars, use


def staff_record(key, objs, cuts, tg, width, extra=None):
    rec = {"key": key, "width": int(width), "cuts": cuts,
           "obj": [[round(o["x"], 2), round(o["y"], 2), o["typ"], round(o["w"], 3), round(o["h"], 3),
                    round(o["a"], 3), round(o["hol"], 3), o["k"]] for o in objs],
           "tg": [None if t is None else [t["kind"], t["dpos"], t["acc"], t["val"], t["dots"], t["tup"],
                                          t["tie"], t["ferm"], t["ev"], t["bar"]] for t in tg]}
    if extra:
        rec.update(extra)
    return rec


OBJ_FIELDS = ["x", "y", "typ", "w", "h", "a", "hol", "k"]
TG_FIELDS = ["kind", "dpos", "acc", "val", "dots", "tup", "tie", "ferm", "ev", "bar"]


def objs_of_record(rec):
    return [dict(zip(OBJ_FIELDS, o)) for o in rec["obj"]]


def page_index(pid):
    """'p-013' -> 13 (the Haydn parts pages), None when the id has no page number."""
    tail = pid.rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else None


def cmd_build(a):
    from . import reader_real as R
    k, n = (int(x) for x in a.shard.split("/"))
    excl = {int(x) for x in a.exclude_mvts.split(",") if x}
    pm = tuple(int(x) for x in a.pages_mod.split(":")) if a.pages_mod else None
    st = Counter()
    rows = []
    for spec in a.rows.split(","):
        name, d = spec.split("=", 1)
        for f in sorted(glob.glob(os.path.join(d, "labels-*of*.jsonl"))):
            for line in open(f):
                r = json.loads(line)
                rows.append((name, d, r))
    rows.sort(key=lambda t: (t[0], t[2].get("src", ""), t[2]["id"], t[2]["j"]))
    out = open(a.out, "w")
    cache = {}
    for i, (name, d, r) in enumerate(rows):
        if i % n != k:
            continue
        if r["mvt"] in excl:
            st["rows_out_heldout_mvt"] += 1
            continue
        if pm and page_index(r["id"]) is not None and page_index(r["id"]) % pm[0] == pm[1]:
            st["rows_out_test_page"] += 1
            continue
        bars, use = label_bar_tokens(r)
        if not any(use):
            st["rows_no_trained_bar"] += 1
            continue
        f = R.strip_file(d, r["id"])
        if f not in cache:
            cache.clear()
            cache[f] = np.load(f)
        z = cache[f]
        maps = z[f"m{r['j']}"]
        objs, cuts, tg, s = label_staff(maps, bars, use)
        st.update(s)
        st["rows"] += 1
        key = [name, r.get("src", ""), r["id"], r["j"]]
        out.write(json.dumps(staff_record(key, objs, cuts, tg, maps.shape[2],
                                          {"mvt": r["mvt"], "strip": os.path.relpath(f, d),
                                           "set": name}), sort_keys=True) + "\n")
    out.close()
    json.dump(dict(sorted(st.items())), open(a.out + ".stat.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(st.items()))))


def cmd_build_synth(a):
    from .reader_data import strip_check
    k, n = (int(x) for x in a.shard.split("/"))
    labels = {}
    for f in sorted(glob.glob(os.path.join(a.synth, "labels-*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            labels[r["page"]] = r
    files = sorted(f for f in os.listdir(os.path.join(a.synth, "strips")) if f.endswith(".npz"))
    files = [f for f in files if int(f[1:].split("-")[0].split(".")[0]) in labels]
    # the synthetic evaluation pages (index % 20 == 0) stay out, as in reader_finetune
    files = [f for f in files if int(f[1:].split("-")[0].split(".")[0]) % 20 != 0]
    if a.max_pages:
        files = files[:a.max_pages]
    st = Counter()
    out = open(a.out, "w")
    name = os.path.basename(os.path.normpath(a.synth))
    for i, f in enumerate(files):
        if i % n != k:
            continue
        page = int(f[1:].split("-")[0].split(".")[0])
        try:
            z = np.load(os.path.join(a.synth, "strips", f))
        except Exception:
            st["unreadable"] += 1
            continue
        for j, stf in enumerate(labels[page]["staves"]):
            if f"m{j}" not in z:
                st["strip_missing"] += 1
                continue
            maps = z[f"m{j}"]
            if maps.shape[2] > 2048:
                st["too_wide"] += 1
                continue
            if not strip_check(maps)[0]:
                st["staff_off"] += 1
                continue
            toks = stf["tokens"]
            bars, cur = [], []
            for t in toks:
                if t in ("<bos>", "<eos>") or t.startswith(("ctx:", "clef:", "key:", "time:")):
                    continue
                cur.append(t)
                if t == "|":
                    bars.append(cur)
                    cur = []
            use = [True] * len(bars)
            objs, cuts, tg, s = label_staff(maps, bars, use)
            st.update(s)
            st["rows"] += 1
            key = [name, stf.get("src", ""), f, j]
            out.write(json.dumps(staff_record(key, objs, cuts, tg, maps.shape[2],
                                              {"strip": "strips/" + f, "set": name}),
                                 sort_keys=True) + "\n")
    out.close()
    json.dump(dict(sorted(st.items())), open(a.out + ".stat.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(st.items()))))


def cmd_stats(a):
    tot = Counter()
    kinds = Counter()
    for f in a.files:
        for line in open(f):
            r = json.loads(line)
            for t in r["tg"]:
                if t is not None:
                    kinds[KINDS[t[0]]] += 1
        s = f + ".stat.json"
        if os.path.exists(s):
            tot.update(json.load(open(s)))
    print(json.dumps({"stat": dict(sorted(tot.items())), "kinds": dict(sorted(kinds.items()))},
                     indent=1))


# ---------------------------------------------------------------- assembly

def assemble(objs, cuts, pr, bar_q=None, conf_min=0.0, tie_rule=True):
    """per-candidate probabilities (dict of numpy arrays [N, classes] + pair [N, N]) -> per bar
    {"toks": [...], "conf": float, "open": reason or None, "notes": [(x, conf)]}.  Bars run
    from the strip start to each barline and after the last one (len(cuts) + 1 bars)."""
    nb = len(cuts) + 1
    out = [{"ev": [], "conf": 1.0, "why": []} for _ in range(nb)]
    kind = pr["kind"].argmax(1)
    kp = pr["kind"].max(1)
    notes = []
    for i, o in enumerate(objs):
        if o["typ"] == TYP_BAR:
            continue
        b = bar_index(o["x"], cuts)
        k = KINDS[kind[i]]
        c = float(kp[i])
        if k in ("false", "grace"):
            out[b]["conf"] *= c
            continue
        if o["typ"] == TYP_REST and k != "rest" or o["typ"] == TYP_HEAD and k == "rest":
            out[b]["conf"] *= c
            continue
        notes.append((i, b, k, c))
    # chords: pairs of note candidates of one bar linked with p > 0.5 (union-find)
    par = {i: i for i, _b, k, _c in notes if k != "rest"}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    pc = {}
    nn = [(i, b) for i, b, k, _c in notes if k != "rest"]
    for a_ in range(len(nn)):
        for b_ in range(a_ + 1, len(nn)):
            i, bi = nn[a_]
            j, bj = nn[b_]
            if bi != bj or abs(objs[i]["x"] - objs[j]["x"]) > XSPAN * SP:
                continue
            p = float(pr["pair"][i, j])
            if p > 0.5:
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[max(ri, rj)] = min(ri, rj)
            for x in (i, j):
                pc[x] = pc.get(x, 1.0) * max(p, 1 - p)
    groups = {}
    for i, b, k, c in notes:
        g = find(i) if k != "rest" else ("r", i)
        groups.setdefault((b, g), []).append((i, k, c))
    for (b, _g), mem in groups.items():
        xs = [objs[i]["x"] for i, _k, _c in mem]
        out[b]["ev"].append((float(np.mean(xs)), mem))
    built = []
    for b in range(nb):
        evs = sorted(out[b]["ev"], key=lambda t: t[0])
        bev, nconf = [], []
        conf = out[b]["conf"]
        for x, mem in evs:
            ii = [i for i, _k, _c in mem]
            c = float(np.prod([cc for _i, _k, cc in mem]))
            lv = np.log(pr["val"][ii] + 1e-9).sum(0)
            ld = np.log(pr["dots"][ii] + 1e-9).sum(0)
            lt = np.log(pr["tup"][ii] + 1e-9).sum(0)
            v, dt, tu = int(lv.argmax()), int(ld.argmax()), int(lt.argmax())
            c *= float(np.exp(lv[v] - np.logaddexp.reduce(lv)) * np.exp(ld[dt] - np.logaddexp.reduce(ld))
                       * np.exp(lt[tu] - np.logaddexp.reduce(lt)))
            e = {"value": VAL_LIST[v], "dots": dt, "tup": tu}
            if mem[0][1] == "rest":
                e["kind"] = "rest"
            else:
                heads = []
                for i, k, _c in mem:
                    p0 = int(round(pos_of_y(objs[i]["y"]))) + int(pr["dpos"][i].argmax()) - DPOS
                    acc = ACC_LIST[int(pr["acc"][i].argmax())]
                    c *= float(pr["dpos"][i].max()) * float(pr["acc"][i].max()) * pc.get(i, 1.0)
                    heads.append((p0, acc))
                    if k == "note2":
                        heads.append((p0 + 1, None))
                heads = sorted(set(heads))
                if len({p for p, _a in heads}) != len(heads):
                    out[b]["why"].append("pos_clash")
                lti = np.log(pr["tie"][ii] + 1e-9).sum(0)
                lf = np.log(pr["ferm"][ii] + 1e-9).sum(0)
                e.update(kind="note", heads=heads, pos=heads[0][0], acc=heads[0][1],
                         tie=bool(lti.argmax()), ferm=bool(lf.argmax()))
            bev.append(e)
            nconf.append((round(x, 1), round(c, 4)))
            conf *= c
        built.append((bev, nconf, conf))
    if tie_rule:
        # a tie joins two notes of one pitch: a tie whose next event (in this bar or the first of
        # the next one) is a rest or a note without the tied staff position is a slur read as a
        # tie, and is dropped; the staff's last note keeps its tie (it goes on in the next system)
        flat = [e for bev, _n, _c in built for e in bev]
        for k, e in enumerate(flat):
            if e["kind"] != "note" or not e.get("tie") or k + 1 >= len(flat):
                continue
            nx = flat[k + 1]
            if nx["kind"] != "note" or not {p for p, _a in e["heads"]} & {p for p, _a in nx["heads"]}:
                e["tie"] = False
                e["tie_dropped"] = True
    for b in range(nb):
        bev, nconf, conf = built[b]
        if len(bev) == 1 and bev[0]["kind"] == "rest" and bev[0]["value"] == 1:
            # a bar of one whole rest is the full-bar rest, written r d1 whatever the metre (the
            # labels' rest_canon convention; a dot read beside it in a 3/2 or 6/4 bar is not one)
            bev[0]["dots"], bev[0]["tup"] = 0, 0
        toks = []
        for e in bev:
            toks += T.event_tokens(e)
        toks.append("|")
        evs_p = T.parse(["<bos>"] + toks)[3]
        bar = evs_p[0] if evs_p else []
        why = list(out[b]["why"])
        if not bar:
            why.append("empty")
        elif bar_q is not None:
            fill = T.bar_fill(bar)
            if fill is not None and fill != bar_q:
                why.append("fill")
        if conf < conf_min:
            why.append("conf")
        out[b] = {"toks": toks, "conf": round(conf, 5), "open": ",".join(why) or None,
                  "notes": nconf}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard", default="0/1")
    b.add_argument("--exclude-mvts", default="")
    b.add_argument("--pages-mod", default="")
    b.set_defaults(fn=cmd_build)
    b = sub.add_parser("build-synth")
    b.add_argument("--synth", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard", default="0/1")
    b.add_argument("--max-pages", type=int, default=0)
    b.set_defaults(fn=cmd_build_synth)
    b = sub.add_parser("stats")
    b.add_argument("files", nargs="+")
    b.set_defaults(fn=cmd_stats)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
