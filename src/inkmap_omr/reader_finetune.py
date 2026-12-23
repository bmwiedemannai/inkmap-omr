#!/usr/bin/env python3
"""E11c reader: fine-tune on real staves (labels of reader_real.py) mixed
with the synthetic strips, on the CPU.

Every batch holds --real-n real staves and --synth-n synthetic strips (the
synthetic share keeps the reader from forgetting what the real bars do not
show).  A real staff is trained on only in the bars that are gold under
--gold (truth | cons | agree | homr1, see reader_real.py); the tokens of the
other bars are context (teacher forcing) with weight 0.  --real-n 0 is the
control: the same number of steps on synthetic strips alone.

Several real label sets (reader v4): --real DIR[:GOLD[:WEIGHT]],... each
with its own gold set and a sampling weight; the real staves of a batch are
drawn from the sets in proportion to WEIGHT (each set in its own seeded epoch
order).  --src applies to every set ("all": no filter).

Deterministic: batch contents are a function of (seed, step); one process,
fixed thread count.  --save-every N writes OUT/resume.pt (model, optimizer,
step, the real sets' epoch positions); --resume continues from it with the
same batches the uninterrupted run would have drawn.

Marks (vocabulary v5, 15 Dec 2026): --grow-vocab gives a reader of an older
vocabulary the new tokens (embeddings: the mean of the old ones; output rows
start at bias -3).  --synth2 DIR is a second synthetic set whose labels
record the marks (reader_data gen --marks); --synth2-n of its strips go into
every batch.  Labels that do not record marks (the real sets, the first
synthetic set) are trained "marks-agnostic": the mark tokens are left out
of the softmax for them, so they neither teach nor punish marks.  Real rows
with "marks" set (reader_lymarks.py apply: marks from the checked text) are
trained marks-aware like --synth2.  Without
mark tokens in the model the loss is exactly the old one.
Flags (vocabulary v6, 15 Dec 2026: ?clef ?key ?mr ?rep ?tup, "cannot read
this"): taught only by --synth2 with --synth2-flags (reader_data gen
--flags); every other row (real rows without "flags", the first synthetic
set) leaves the flag tokens out of the softmax.  --synth2-flagged F draws a
share F of the --synth2 strips from those with a flag, --flag-weight W
weights the flag targets W in the loss (round M6, 16 Dec 2026: M5 learned
the flags barely at 2 strips per batch, 30 % of the pages flagged).

Usage:
  reader_finetune.py --init reader.pt --real DIR --synth DIR --out DIR
      [--gold truth] [--src nba,bga] [--max-bars N] [--real-n 6 --synth-n 6]
      [--steps 600] [--lr 1e-4] [--threads 16]
  reader_finetune.py --init reader.pt --real bwv:truth:3,req:homr1:1 ...
      [--save-every 250] [--resume] [--device cuda]
"""
import argparse
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from . import reader_real as R  # noqa: E402
from . import reader_train as TR  # noqa: E402
from .reader_model import Reader, strip_input  # noqa: E402


def real_sets(a):
    """[(dir, gold set, weight)] of --real DIR[:GOLD[:WEIGHT]],..."""
    out = []
    for spec in a.real.split(","):
        parts = spec.split(":")
        out.append((parts[0], parts[1] if len(parts) > 1 and parts[1]
                    else a.gold, float(parts[2]) if len(parts) > 2 else 1.0))
    return out


def real_items(a, real=None, gold=None):
    """[(row, token ids, weights)] of the real staves that carry at least
    one gold bar.  --max-bars N: the first N gold bars in a seeded order of
    the staves (the amount curve)."""
    real = real or a.real
    gold = gold or a.gold
    # a row with "cv" (reader_cv: chords / two voices written from the text) is a partial label
    # without rests and accidentals: never a sequence target
    rows = [r for r in R.load_labels(real)
            if (a.src == "all" or r["src"] in a.src.split(",")) and not r.get("cv")]
    if a.mvts:
        want = {int(x) for x in a.mvts.split(",")}
        rows = [r for r in rows if r["mvt"] in want]
    rng = random.Random(f"{a.seed}/staves")
    rng.shuffle(rows)
    out = []
    left = a.max_bars if a.max_bars else 10 ** 9
    stat = {"staves": 0, "bars": 0, "labels_wrong": 0, "too_long": 0}
    for r in rows:
        if left <= 0:
            break
        s = R.label_set(r, gold)
        ids = [T.BOS] + s["ids"]
        if len(ids) > a.max_tok:
            stat["too_long"] += 1
            continue
        w = [0.0] * len(s["ids"])
        nb = 0
        for bi in range(len(r["bars"])):
            if left <= 0:
                break
            use, right = R.bar_weight(r, bi, gold,
                                      recur_out=not a.keep_recur)
            if not use:
                continue
            lo, hi = s["spans"][bi]
            for i in range(lo, hi + 1):
                w[i] = 1.0
            nb += 1
            left -= 1
            stat["labels_wrong"] += not right
        if not nb:
            continue
        # --eos-real: the staff ends after its last bar (the label covers the
        # strip), so the end token is trained where that bar is (M2: readers
        # trained on real staves learned the end only from synthetic strips
        # and added a bar at the end of ~110 of 900 held-out NBA staves)
        if a.eos_real and w[s["spans"][-1][1]] and \
                s["spans"][-1][1] + 1 < len(s["ids"]) and \
                s["ids"][s["spans"][-1][1] + 1] == T.EOS:
            w[s["spans"][-1][1] + 1] = 1.0
            stat["eos"] = stat.get("eos", 0) + 1
        stat["staves"] += 1
        stat["bars"] += nb
        r["_real"] = real
        out.append((r, ids, w))
    return out, stat


def augment(maps, grey, rng, barlines):
    """The geometric jitter of reader_train.Strips (scale, shift); synthetic
    strips also get the score look (barlines running on)."""
    if barlines and rng.random() < 0.6:
        maps, grey = maps.copy(), grey.copy()
        TR.extend_barlines(maps, grey, rng)
    fx = rng.uniform(0.93, 1.07)
    fy = rng.uniform(0.93, 1.05)
    dy = rng.randint(-2, 2)
    h0 = maps.shape[1]
    w = max(16, int(round(maps.shape[2] * fx)))
    h = int(round(h0 * fy))
    maps = np.stack([cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
                     for m in maps])
    grey = cv2.resize(grey, (w, h), interpolation=cv2.INTER_LINEAR)
    if h > h0:
        o = (h - h0) // 2
        maps, grey = maps[:, o:o + h0], grey[o:o + h0]
    elif h < h0:
        o = (h0 - h) // 2
        m2 = np.zeros((maps.shape[0], h0, w), np.uint8)
        m2[0] = 255
        m2[:, o:o + h] = maps
        g2 = np.full((h0, w), 255, np.uint8)
        g2[o:o + h] = grey
        maps, grey = m2, g2
    if dy:
        maps = np.roll(maps, dy, 1)
        grey = np.roll(grey, dy, 0)
        sl = slice(0, dy) if dy > 0 else slice(dy, None)
        maps[:, sl] = 0
        maps[0, sl] = 255
        grey[sl] = 255
    return maps, grey


_W = {}            # what the batch workers need (set before the pool forks)


def _build(job):
    """--workers: the staves of one step, loaded and augmented (uint8)."""
    step, picks = job
    a, sets, synth = _W["a"], _W["sets"], _W["synth"]
    synth2 = _W.get("synth2") or []
    rng = random.Random(f"{a.seed}/s/{step}")
    out = []
    for si, idx in picks:
        r, ids, w = sets[si][0][idx]
        z = np.load(R.strip_file(r["_real"], r["id"]))
        maps, grey = augment(z[f"m{r['j']}"], z[f"g{r['j']}"], rng, False)
        out.append((maps, grey, ids, w, 1, agn_of(r)))
    while synth2 and len(out) < a.real_n + a.synth2_n:
        path, j, _page, _src, ids, _w = pick_synth2(a, synth2,
                                                    _W.get("flagged"), rng)
        z = np.load(path)
        maps, grey = augment(z[f"m{j}"], z[f"g{j}"], rng, True)
        maps, grey = synth_look(maps, grey, rng, a)
        out.append((maps, grey, ids, synth2_weights(a, ids,
                                                    _W.get("flag_ids")), 0,
                    0 if a.synth2_flags else 2))
    while len(out) < a.real_n + a.synth_n + (a.synth2_n if synth2 else 0):
        path, j, _page, _src, ids, _w = synth[rng.randrange(len(synth))]
        z = np.load(path)
        maps, grey = augment(z[f"m{j}"], z[f"g{j}"], rng, True)
        maps, grey = synth_look(maps, grey, rng, a)
        out.append((maps, grey, ids, [1.0] * (len(ids) - 1), 0, 3))
    return step, out


def grow_vocab(model, ck):
    """A Reader with the current vocabulary, old weights copied."""
    n0, n1 = ck["cfg"].get("n_vocab", T.N_VOCAB_V1), len(T.VOCAB)
    if n0 >= n1:
        return model
    cfg = dict(ck["cfg"], n_vocab=n1)
    m = Reader(**cfg)
    sd = model.state_dict()
    new = m.state_dict()
    for k, v in sd.items():
        if new[k].shape == v.shape:
            new[k] = v
        elif k == "emb.weight":
            new[k][:n0] = v
            new[k][n0:] = v[3:].mean(0, keepdim=True)
        elif k == "out.weight":
            new[k][:n0] = v
            new[k][n0:] = v[3:].mean(0, keepdim=True)
        elif k == "out.bias":
            new[k][:n0] = v
            new[k][n0:] = v[3:].mean() - 3.0
        else:
            raise SystemExit(f"grow_vocab: unexpected shape change {k}")
    m.load_state_dict(new)
    return m


def agn_of(r):
    """what a real row's labels do not record: bit 1 the marks (no "marks"
    set), bit 2 the flags of vocabulary v6 (no "flags" set: the texts do not
    record repeats, clef changes ... per bar)."""
    return (0 if r.get("marks") else 1) | (0 if r.get("flags") else 2)


def synth_look(maps, grey, rng, a):
    """--synth-cut P: with probability P a synthetic strip loses its final
    barline (cut just before it; the label keeps its last "|"): real strips
    end at the cut edge of the staff, synthetic ones at a final barline, and
    M6 invented a bar after the last one on 36 NBA/NBA2 staves.
    --synth-ghost P: with probability P a faint mirrored copy of the strip's
    own maps is blended in (show-through of the back page as the detector
    sees it; NBA2).  Without the options no draw is made."""
    if a.synth_cut > 0 and rng.random() < a.synth_cut:
        h, w = maps.shape[1], maps.shape[2]
        c, half = h // 2, h // 8
        bl = 26 if maps.shape[0] > 17 else 10
        col = maps[bl, c - half:c + half].astype(np.float32).mean(0) / 255
        on = np.flatnonzero(col >= 0.3)
        if len(on) and on[-1] >= w - 48:
            x = int(on[-1])
            while x > 0 and col[x - 1] >= 0.3:
                x -= 1
            x -= rng.randint(1, 6)
            if x >= 64:
                maps, grey = maps[:, :, :x], grey[:, :x]
    if a.synth_ghost > 0 and rng.random() < a.synth_ghost:
        g = maps[:, ::-1, ::-1] if rng.random() < 0.5 else maps[:, :, ::-1]
        g = np.roll(g, rng.randint(-6, 6), 1).astype(np.float32)
        al = rng.uniform(0.1, 0.35)
        m = maps.astype(np.float32)
        m[1:] = np.maximum(m[1:], al * g[1:])
        m[0] = np.minimum(m[0], 255 - al * (255 - g[0]))
        maps = np.clip(m + 0.5, 0, 255).astype(np.uint8)
    return maps, grey


def pick_synth2(a, synth2, flagged, rng):
    """one --synth2 strip; with --synth2-flagged F a share F of the picks
    comes from the strips whose label has a flag (no extra draw at F 0, so
    runs without it are unchanged)."""
    if a.synth2_flagged > 0 and flagged and rng.random() < a.synth2_flagged:
        return flagged[rng.randrange(len(flagged))]
    return synth2[rng.randrange(len(synth2))]


def synth2_weights(a, ids, flag_ids):
    """per-target loss weights of a --synth2 strip: --flag-weight on the
    flag tokens, 1 elsewhere."""
    if a.flag_weight == 1.0 or not flag_ids:
        return [1.0] * (len(ids) - 1)
    fs = set(flag_ids)
    return [a.flag_weight if t in fs else 1.0 for t in ids[1:]]


def masked_ce(lo, tgt, agn, mark_ids, flag_ids=(), eps=0.05):
    """cross entropy with label smoothing eps; rows with agn bit 1: the mark
    tokens, bit 2: the flag tokens are left out of the softmax (and out of
    the smoothing).  Without flag tokens in the model as before."""
    V = lo.shape[-1]
    mm = torch.zeros(V, dtype=torch.bool, device=lo.device)
    mm[mark_ids] = True
    mask = ((agn & 1).bool()[:, None, None] & mm[None, None, :])
    if len(flag_ids):
        fm = torch.zeros(V, dtype=torch.bool, device=lo.device)
        fm[flag_ids] = True
        fmask = ((agn & 2).bool()[:, None, None] & fm[None, None, :])
        # a flag-agnostic row whose target is a flag (a set used without
        # --synth2-flags that has them) keeps that target in the softmax
        fmask = fmask.expand(lo.shape).clone()
        fmask.scatter_(-1, tgt[..., None], False)
        mask = mask | fmask
    lo = lo.float().masked_fill(mask, -1e9)
    lp = F.log_softmax(lo, -1)
    nll = -lp.gather(-1, tgt[..., None])[..., 0]
    allowed = (~mask).float()
    smooth = -(lp * allowed).sum(-1) / allowed.sum(-1)
    return (1 - eps) * nll + eps * smooth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--synth", required=True)
    ap.add_argument("--synth2", default=None,
                    help="synthetic set(s) whose labels record the marks: DIR or "
                         "DIR,DIR,... (pooled)")
    ap.add_argument("--synth2-n", type=int, default=0)
    ap.add_argument("--real-ledger", type=float, default=0.0,
                    help="share of the real picks drawn from the real staves with "
                         "3+ notes beyond the first ledger line (reader round M8; 0: "
                         "as before)")
    ap.add_argument("--synth2-flags", action="store_true",
                    help="--synth2 labels record the flags of vocabulary v6 "
                    "(reader_data gen --flags); else they are left out of "
                    "the softmax for it, as for every other set")
    ap.add_argument("--synth2-flagged", type=float, default=0.0,
                    help="share of the --synth2 picks drawn from its strips "
                    "with a flag (oversampling; 0 = uniform)")
    ap.add_argument("--flag-weight", type=float, default=1.0,
                    help="loss weight of the flag tokens in --synth2 strips")
    ap.add_argument("--synth-cut", type=float, default=0.0,
                    help="share of the synthetic strips cut before their "
                    "final barline (real strips end at the cut edge)")
    ap.add_argument("--synth-ghost", type=float, default=0.0,
                    help="share of the synthetic strips with a faint "
                    "mirrored copy of their maps (show-through)")
    ap.add_argument("--grow-vocab", action="store_true",
                    help="give the reader the current vocabulary's tokens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default="truth",
                    choices=["truth", "cons", "agree", "homr1", "scan",
                             "hall"])
    ap.add_argument("--src", default="nba,bga")
    ap.add_argument("--mvts", default=None)
    ap.add_argument("--max-bars", type=int, default=0)
    ap.add_argument("--eos-real", action="store_true",
                    help="train the end token of a real staff whose last bar "
                    "is trained (off: as before, the end only from synthetic)")
    ap.add_argument("--keep-recur", action="store_true",
                    help="also train on bars whose figure occurs in the "
                         "held-out movements")
    ap.add_argument("--real-n", type=int, default=6)
    ap.add_argument("--synth-n", type=int, default=6)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu",
                    help="cpu (deterministic) or cuda (the GPU box; faster, "
                         "not bit-reproducible)")
    ap.add_argument("--max-tok", type=int, default=320)
    ap.add_argument("--synth-pool", type=int, default=6000,
                    help="synthetic strips drawn from (seeded subset)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="write OUT/resume.pt every N steps")
    ap.add_argument("--resume", action="store_true",
                    help="continue from OUT/resume.pt")
    ap.add_argument("--workers", type=int, default=0,
                    help="load and augment the batches in N processes ahead of "
                         "the training (GPU); the set of a real staff is then "
                         "drawn with its own seeded generator, so the batches "
                         "differ from --workers 0 (which keeps the old ones)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    mode = ck.get("input", "maps")
    model = Reader(**ck["cfg"])
    model.load_state_dict(ck["model"])
    if a.grow_vocab:
        model = grow_vocab(model, ck)
    n_voc = model.cfg["n_vocab"]
    mark_ids = [T.TOK[t] for t in T.MARK_TOKENS if T.TOK[t] < n_voc]
    flag_ids = [T.TOK[t] for t in T.FLAG_TOKENS if T.TOK[t] < n_voc]
    model.to(a.device)
    sets, stat = [], {}
    for d, g, wt in (real_sets(a) if a.real_n else []):
        items, st = real_items(a, d, g)
        if len(real_sets(a)) > 1:
            st.update(gold=g, weight=wt)
        stat[d] = st
        say(f"real {d}: " + json.dumps(st, sort_keys=True))
        if items:
            sets.append((items, wt))
    if len(stat) == 1:              # one set: the old meta format
        stat = next(iter(stat.values()))
    # --real-ledger: the real staves with 3+ notes beyond the first ledger line
    # (position >= 11 or <= -3; 0 = bottom line, 8 = top line), as (set, index):
    # 1,554 of the 14,093 staves of the M7 mix (half of all staves have some note
    # on a first ledger line, so that would oversample little)
    ledger = []
    if a.real_ledger > 0:
        far = {T.TOK[t] for t in T.VOCAB if t.startswith("p") and
               t[1:].lstrip("-").isdigit() and (int(t[1:]) >= 11 or int(t[1:]) <= -3)}
        ledger = [(si, k) for si, (items, _wt) in enumerate(sets)
                  for k, (_r, ids, _w) in enumerate(items)
                  if sum(1 for i in ids if i in far) >= 3]
        say(f"real staves with ledger-line notes: {len(ledger)} of "
            f"{sum(len(i) for i, _w in sets)}; share {a.real_ledger} of the real picks")
    reals = [it for items, _wt in sets for it in items]
    synth = [it for it in TR.load_index(a.synth, a.max_tok, workers=4)
             if it[2] % 20 != 0]
    rs = random.Random(f"{a.seed}/pool")
    rs.shuffle(synth)
    synth = synth[:a.synth_pool]
    synth2 = []
    if a.synth2:
        # DIR[,DIR...]: several sets pooled in the order given (one DIR: as before)
        synth2 = [it for d in a.synth2.split(",") if d
                  for it in TR.load_index(d, a.max_tok, workers=4)
                  if it[2] % 20 != 0]
        say(f"marks synthetic set {a.synth2}: {len(synth2)} strips, "
            f"{a.synth2_n} per batch")
    fset = set(flag_ids)
    flagged = [it for it in synth2 if fset.intersection(it[4])]
    if a.synth2_flagged > 0:
        say(f"  {len(flagged)} strips with a flag, {a.synth2_flagged:.0%} of "
            f"the picks; flag weight {a.flag_weight}")
    say(f"synthetic pool {len(synth)}; batch {a.real_n} real + "
        f"{a.synth_n} synthetic; {a.steps} steps; lr {a.lr}; gold {a.gold}; "
        f"src {a.src}; threads {a.threads}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.98))

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(
            math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))

    def strip_file(row):
        return R.strip_file(row["_real"], row["id"])

    model.train()
    t0 = time.time()
    cpu0 = time.process_time()
    # real staves: per set, epochs in seeded order (one set: as before)
    orders = [[[], 0] for _ in sets]
    wsum = sum(wt for _i, wt in sets)
    start = 0
    rp = os.path.join(a.out, "resume.pt")
    if a.resume and os.path.exists(rp):
        st_ = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(st_["model"])
        opt.load_state_dict(st_["opt"])
        orders, start = st_["orders"], st_["step"]
        torch.set_rng_state(st_["rng"])
        if st_.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st_["cuda_rng"])
        say(f"resumed at step {start}")
    run = [0.0, 0.0, 0]
    pool = None
    if a.workers:
        import collections
        import copy
        import multiprocessing as mp
        _W.update(a=a, sets=sets, synth=synth, synth2=synth2,
                  flagged=flagged, flag_ids=flag_ids)
        pool = mp.get_context("fork").Pool(a.workers)
        snaps = {}

        def plan(step):
            prng = random.Random(f"{a.seed}/pick/{step}")
            picks = []
            for _ in range(a.real_n if reals else 0):
                if ledger and prng.random() < a.real_ledger:
                    picks.append(ledger[prng.randrange(len(ledger))])
                    continue
                si = 0
                if len(sets) > 1:
                    x_, acc = prng.random() * wsum, 0.0
                    for si, (_i, wt) in enumerate(sets):
                        acc += wt
                        if x_ < acc:
                            break
                order, pos = orders[si]
                if pos >= len(order):
                    order = list(range(len(sets[si][0])))
                    random.Random(f"{a.seed}/e{si}/{step}").shuffle(order)
                    pos = 0
                picks.append((si, order[pos]))
                orders[si] = [order, pos + 1]
            if a.save_every and (step + 1) % a.save_every == 0:
                snaps[step + 1] = copy.deepcopy(orders)
            return step, picks
        queue = collections.deque()
        nxt = start
        while nxt < min(a.steps, start + 3 * a.workers):
            queue.append(pool.apply_async(_build, (plan(nxt),)))
            nxt += 1
    for step in range(start, a.steps):
        if pool is not None:
            _s, items = queue.popleft().get()
            if nxt < a.steps:
                queue.append(pool.apply_async(_build, (plan(nxt),)))
                nxt += 1
            batch = [(strip_input(m_, g_, mode), ids, w, real, agn)
                     for m_, g_, ids, w, real, agn in items]
        else:
            batch = []
        rng = random.Random(f"{a.seed}/s/{step}")
        for _ in range(a.real_n if reals and pool is None else 0):
            if ledger and rng.random() < a.real_ledger:
                si, k = ledger[rng.randrange(len(ledger))]
                r, ids, w = sets[si][0][k]
            else:
                si = 0
                if len(sets) > 1:
                    x_, acc = rng.random() * wsum, 0.0
                    for si, (_i, wt) in enumerate(sets):
                        acc += wt
                        if x_ < acc:
                            break
                items = sets[si][0]
                order, pos = orders[si]
                if pos >= len(order):
                    order = list(range(len(items)))
                    random.Random(f"{a.seed}/e/{step}" if si == 0 else
                                  f"{a.seed}/e{si}/{step}").shuffle(order)
                    pos = 0
                r, ids, w = items[order[pos]]
                orders[si] = [order, pos + 1]
            z = np.load(strip_file(r))
            maps, grey = augment(z[f"m{r['j']}"], z[f"g{r['j']}"], rng,
                                 False)
            batch.append((strip_input(maps, grey, mode), ids, w, 1,
                          agn_of(r)))
        while pool is None and synth2 and \
                len(batch) < a.real_n + a.synth2_n:
            path, j, _page, _src, ids, _w = pick_synth2(a, synth2, flagged,
                                                        rng)
            z = np.load(path)
            maps, grey = augment(z[f"m{j}"], z[f"g{j}"], rng, True)
            maps, grey = synth_look(maps, grey, rng, a)
            batch.append((strip_input(maps, grey, mode), ids,
                          synth2_weights(a, ids, flag_ids), 0,
                          0 if a.synth2_flags else 2))
        while pool is None and len(batch) < a.real_n + a.synth_n + \
                (a.synth2_n if synth2 else 0):
            path, j, _page, _src, ids, _w = synth[rng.randrange(len(synth))]
            z = np.load(path)
            maps, grey = augment(z[f"m{j}"], z[f"g{j}"], rng, True)
            maps, grey = synth_look(maps, grey, rng, a)
            batch.append((strip_input(maps, grey, mode), ids,
                          [1.0] * (len(ids) - 1), 0, 3))
        b = len(batch)
        wmax = (max(x.shape[2] for x, *_ in batch) + 127) // 128 * 128
        xs = torch.zeros(b, batch[0][0].shape[0], batch[0][0].shape[1], wmax)
        if mode in ("maps", "both"):
            xs[:, 0] = 1.0
        widths = torch.zeros(b, dtype=torch.long)
        tmax = max(len(ids) for _x, ids, _w, _r, _a in batch)
        ts = torch.zeros(b, tmax, dtype=torch.long)
        ws = torch.zeros(b, tmax - 1)
        isreal = torch.zeros(b, tmax - 1, dtype=torch.bool)
        agns = torch.zeros(b, dtype=torch.long)
        for i, (x, ids, w, real, agn) in enumerate(batch):
            agns[i] = int(agn)
            xs[i, :, :, :x.shape[2]] = x
            widths[i] = x.shape[2]
            ts[i, :len(ids)] = torch.tensor(ids)
            ws[i, :len(w)] = torch.tensor(w)
            isreal[i] = bool(real)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        xs, widths, ts, ws, isreal = (xs.to(a.device), widths.to(a.device),
                                      ts.to(a.device), ws.to(a.device),
                                      isreal.to(a.device))
        lo = model(xs, widths, ts[:, :-1])
        if mark_ids:
            ce = masked_ce(lo, ts[:, 1:], agns.to(a.device), mark_ids,
                           flag_ids)
        else:
            ce = F.cross_entropy(lo.reshape(-1, lo.shape[-1]),
                                 ts[:, 1:].reshape(-1), reduction="none",
                                 label_smoothing=0.05).reshape(b, tmax - 1)
        loss = (ce * ws).sum() / ws.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            wr = ws * isreal
            wsn = ws * ~isreal
            run[0] += float((ce * wr).sum() / wr.sum().clamp(min=1))
            run[1] += float((ce * wsn).sum() / wsn.sum().clamp(min=1))
            run[2] += 1
        if (step + 1) % 25 == 0 or step + 1 == a.steps:
            say(f"step {step + 1}/{a.steps} loss real {run[0] / run[2]:.4f} "
                f"synth {run[1] / run[2]:.4f} wall {time.time() - t0:.0f} s "
                f"cpu {time.process_time() - cpu0:.0f} s")
            run = [0.0, 0.0, 0]
        if a.save_every and (step + 1) % a.save_every == 0 \
                and step + 1 < a.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "orders": snaps.pop(step + 1) if pool is not None
                        else orders, "step": step + 1,
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all()
                        if a.device.startswith("cuda") else None},
                       rp + ".tmp")
            os.replace(rp + ".tmp", rp)
    # options at their defaults stay out of the record (an adaptation run's
    # model file is the same bytes as before they existed)
    args = {k: v for k, v in vars(a).items()
            if not (k in ("save_every", "resume", "workers") and not v)}
    meta = {"init": os.path.basename(a.init), "args": args, "real": stat,
            "wall_s": round(time.time() - t0), "cpu_s": round(
                time.process_time() - cpu0)}
    model.to("cpu")
    torch.save({"model": model.state_dict(), "cfg": model.cfg, "input": mode,
                "finetune": meta}, os.path.join(a.out, "reader.pt"))
    json.dump(meta, open(os.path.join(a.out, "finetune.json"), "w"),
              indent=1, sort_keys=True)
    say("done " + json.dumps({k: meta[k] for k in ("wall_s", "cpu_s")}))


if __name__ == "__main__":
    main()
