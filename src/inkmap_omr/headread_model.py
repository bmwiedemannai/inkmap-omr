#!/usr/bin/env python3
"""Head reader model, training and reading (20 Dec 2026, prototype; see headread.py).

  HeadReader  CNN over the strip (32 detector maps + grey, 128 x W) down to 1/4 resolution with
              residual blocks and a 1/8 branch for context (receptive field ~ +-8 staff spaces:
              stems, beams, flags, dots and accidentals of a head lie inside); the feature map
              is sampled on a 6 x 9
              grid around each candidate (x -3..+2.5, y -4..+4 spaces), projected, added to the
              candidate's geometry and an x position code, then a transformer over the
              candidates of the staff (attention within +-48 spaces), then per-candidate heads
              (headread.KINDS, dpos, acc, value, dots, triplet, tie, fermata) and a symmetric
              pair score (same chord).

Training (cmd train): crops of CW px of the strips of an annotation set (headread build), sets
drawn per batch item by weight (seeded per step), the targets of candidates within 3 spaces of a
cut crop edge masked.  A vertical shift of up to 3 px (the strip finder's tolerance) moves the
candidates' heights against the staff, so the model reads positions from the lines.

Usage:
  headread_model.py train --ann SET=ANN.jsonl:ROOT:WEIGHT[,...] --out DIR [--steps N] [--device cuda]
  headread_model.py read  --model M.pt --labels DIR[,DIR] --out STAVES.jsonl [--movements MV.json]
                          [--bar-q label|movement|none] [--shard K/N]
"""
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from fractions import Fraction

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import headread as H
from . import reader_tokens as T

CW = 1024
EDGE = 24
DX = (-24, -12, -4, 4, 12, 20)
DY = (-32, -24, -16, -8, 0, 8, 16, 24, 32)
WIN = 48 * H.SP
HEAD_SIZES = {"kind": len(H.KINDS), "dpos": 2 * H.DPOS + 1, "acc": len(H.ACC_LIST),
              "val": len(H.VAL_LIST), "dots": 3, "tup": 2, "tie": 2, "ferm": 2}
LOSS_W = {"kind": 1.0, "dpos": 1.0, "acc": 1.0, "val": 1.0, "dots": 0.5, "tup": 0.5, "tie": 0.5,
          "ferm": 0.3, "pair": 1.0}


class Res(nn.Module):
    def __init__(self, c, dil=1):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=dil, dilation=dil)
        self.b = nn.Conv2d(c, c, 3, padding=dil, dilation=dil)
        self.n1 = nn.GroupNorm(8, c)
        self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        y = self.a(F.relu(self.n1(x)))
        return x + self.b(F.relu(self.n2(y)))


def xcode(x, d):
    """sinusoidal code of x in staff spaces, [..., d]."""
    half = d // 2
    fr = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32)
                   * (-math.log(1000.0) / half))
    a = (x / H.SP)[..., None] * fr
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class HeadReader(nn.Module):
    def __init__(self, cin=33, c=96, d=256, layers=4, heads=8):
        super().__init__()
        self.cfg = dict(cin=cin, c=c, d=d, layers=layers, heads=heads)
        # no dilated convolutions (a first version with them took 5 s per batch of 16 on the
        # RX 9060, GPU-bound); the context comes from a 1/8 branch instead
        self.cnn = nn.Sequential(
            nn.Conv2d(cin, 48, 5, stride=2, padding=2), nn.GroupNorm(8, 48), nn.ReLU(),
            Res(48),
            nn.Conv2d(48, c, 3, stride=2, padding=1), nn.GroupNorm(8, c), nn.ReLU(),
            Res(c), Res(c))
        self.low = nn.Sequential(
            nn.Conv2d(c, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.ReLU(),
            Res(128), Res(128), nn.GroupNorm(8, 128), nn.ReLU(), nn.Conv2d(128, c, 1))
        self.top = nn.Sequential(Res(c), nn.GroupNorm(8, c), nn.ReLU())
        self.proj = nn.Linear(c * len(DX) * len(DY), d)
        self.geo = nn.Linear(H.N_GEO, d)
        self.norm0 = nn.LayerNorm(d)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(lay, max(1, layers)) if layers else None
        self.normf = nn.LayerNorm(d)
        self.out = nn.ModuleDict({k: nn.Linear(d, n) for k, n in HEAD_SIZES.items()})
        self.q = nn.Linear(d, 64)
        self.k = nn.Linear(d, 64)
        self.prel = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
        off = torch.tensor([(dx, dy) for dx in DX for dy in DY], dtype=torch.float32)
        self.register_buffer("off", off, persistent=False)

    def forward(self, x, ox, oy, og, omask):
        """x [B, C, 128, W]; ox, oy [B, N] px; og [B, N, N_GEO]; omask [B, N] True = real."""
        B, _C, Hh, W = x.shape
        x = x.float() / 255.0                               # uint8 in: maps, 255 - grey
        fm = self.cnn(x)                                    # [B, c, 32, W/4]
        lo = self.low(fm)                                   # [B, c, 16, W/8]
        fm = self.top(fm + F.interpolate(lo, size=fm.shape[2:], mode="nearest"))
        N = ox.shape[1]
        px = ox[:, :, None] + self.off[None, None, :, 0]     # [B, N, P]
        py = oy[:, :, None] + self.off[None, None, :, 1]
        gx = 2 * (px + 0.5) / W - 1
        gy = 2 * (py + 0.5) / Hh - 1
        grid = torch.stack([gx, gy], -1).reshape(B, N * self.off.shape[0], 1, 2)
        s = F.grid_sample(fm, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        s = s.reshape(B, fm.shape[1], N, self.off.shape[0]).permute(0, 2, 3, 1).reshape(B, N, -1)
        h = self.proj(s) + self.geo(og) + xcode(ox, self.cfg["d"])
        h = self.norm0(h)
        far = (ox[:, :, None] - ox[:, None, :]).abs() > WIN            # [B, N, N]
        am = far | ~omask[:, None, :]
        am = am & ~torch.eye(N, dtype=torch.bool, device=x.device)[None]
        am = am.repeat_interleave(self.cfg["heads"], 0)
        if self.cfg["layers"]:
            h = self.enc(h, mask=am)
        h = self.normf(h)
        out = {k: m(h) for k, m in self.out.items()}
        q, k = self.q(h), self.k(h)
        sc = (q @ k.transpose(1, 2) + k @ q.transpose(1, 2)) / 16.0
        rel = torch.stack([(ox[:, :, None] - ox[:, None, :]).abs() / H.SP,
                           (oy[:, :, None] - oy[:, None, :]).abs() / H.SP], -1)
        out["pair"] = sc + self.prel(rel)[..., 0]
        return out


class _Unpickler(__import__("pickle").Unpickler):
    """checkpoints of runs started as `python -m inkmap_omr.headread_model` hold their args with
    the command function pickled as __main__.cmd_train: found here from any __main__."""

    def find_class(self, mod, name):
        if mod == "__main__":
            return globals().get(name, None)
        return super().find_class(mod, name)


class _PickleModule:
    Unpickler = _Unpickler
    __name__ = "headread_pickle"

    @staticmethod
    def load(f, **kw):
        return _Unpickler(f, **kw).load()


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_PickleModule)
    m = HeadReader(**ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- data

def strip_arrays(z, j):
    return z[f"m{j}"], z[f"g{j}"]


def net_input(maps, grey):
    """uint8 [33, 128, W]: the 32 maps and 255 - grey (the model divides by 255)."""
    return np.concatenate([maps, 255 - grey[None]], 0)


def load_ann(spec):
    """SET=ANN.jsonl[;ANN2...]:ROOT:WEIGHT,... -> [(name, root, weight, [records])]"""
    sets = []
    for part in spec.split(","):
        name, rest = part.split("=", 1)
        files, root, wt = rest.split(":")
        recs = []
        for f in files.split(";"):
            for fn in sorted(glob.glob(f)):
                for line in open(fn):
                    r = json.loads(line)
                    if any(t is not None for t in r["tg"]):
                        recs.append(r)
        recs.sort(key=lambda r: json.dumps(r["key"]))
        sets.append((name, root, float(wt), recs))
    return sets


def is_val(rec):
    """1 in 20 of the staves (by hash of the key) are the validation staves."""
    return int(hashlib.md5(json.dumps(rec["key"]).encode()).hexdigest()[:8], 16) % 20 == 0


def make_item(rec, root, rng, train=True):
    """one crop: (input [33, 128, CW], objs arrays, targets) as numpy."""
    z = np.load(os.path.join(root.replace("{set}", rec["set"]), rec["strip"]))
    maps, grey = strip_arrays(z, rec["key"][3])
    W = maps.shape[2]
    objs = H.objs_of_record(rec)
    geo = H.geo(objs, rec["cuts"], W)
    x0 = 0
    if W > CW:
        x0 = rng.randrange(0, W - CW + 1) if train else 0
    x1 = x0 + CW
    inp = np.zeros((33, 128, CW), np.uint8)
    seg = net_input(maps[:, :, x0:x1], grey[:, x0:x1])
    inp[:, :, :seg.shape[2]] = seg
    dy = 0
    if train and rng.random() < 0.5:
        dy = rng.randint(-3, 3)
        if dy:
            inp = np.roll(inp, dy, axis=1)
            if dy > 0:
                inp[:, :dy] = 0
            else:
                inp[:, dy:] = 0
    keep = [i for i, o in enumerate(objs) if x0 <= o["x"] < x1]
    n = len(keep)
    ox = np.array([objs[i]["x"] - x0 for i in keep], np.float32)
    oy = np.array([objs[i]["y"] + dy for i in keep], np.float32)
    og = geo[keep].copy()
    if dy:
        og[:, 0] += dy / 32
        og[:, 1] -= dy / 4 / 8
    tg = np.full((n, len(H.TG_FIELDS)), -1, np.int64)
    for a, i in enumerate(keep):
        t = rec["tg"][i]
        if t is None:
            continue
        x = objs[i]["x"]
        if (x0 > 0 and x < x0 + EDGE) or (x1 < W and x >= x1 - EDGE):
            continue
        t = list(t)
        if dy and t[1] >= 0:
            absp = int(round(H.pos_of_y(objs[i]["y"]))) + t[1] - H.DPOS
            nd = absp - int(round(H.pos_of_y(objs[i]["y"] + dy))) + H.DPOS
            t[1] = nd if 0 <= nd <= 2 * H.DPOS else -1
        tg[a] = t
    return inp, ox, oy, og, tg


def collate(items):
    B = len(items)
    N = max(1, max(len(it[1]) for it in items))
    x = torch.from_numpy(np.stack([it[0] for it in items]))
    ox = torch.zeros(B, N)
    oy = torch.full((B, N), 63.5)
    og = torch.zeros(B, N, H.N_GEO)
    om = torch.zeros(B, N, dtype=torch.bool)
    tg = torch.full((B, N, len(H.TG_FIELDS)), -1, dtype=torch.long)
    for b, (_i, x_, y_, g_, t_) in enumerate(items):
        n = len(x_)
        ox[b, :n] = torch.from_numpy(x_)
        oy[b, :n] = torch.from_numpy(y_)
        og[b, :n] = torch.from_numpy(g_)
        om[b, :n] = True
        tg[b, :n] = torch.from_numpy(t_)
    return x, ox, oy, og, om, tg


def losses(out, tg, ox, om):
    L = {}
    for k, fi in (("kind", 0), ("dpos", 1), ("acc", 2), ("val", 3), ("dots", 4), ("tup", 5),
                  ("tie", 6), ("ferm", 7)):
        t = tg[..., fi]
        if (t >= 0).any():
            L[k] = F.cross_entropy(out[k][t >= 0], t[t >= 0])
    ev, bar, kind = tg[..., 8], tg[..., 9], tg[..., 0]
    isnote = (ev >= 0) & ((kind == 1) | (kind == 2))
    valid = isnote[:, :, None] & isnote[:, None, :] & (bar[:, :, None] == bar[:, None, :]) & \
        ((ox[:, :, None] - ox[:, None, :]).abs() <= H.XSPAN * H.SP)
    N = ox.shape[1]
    valid = valid & ~torch.eye(N, dtype=torch.bool, device=ox.device)[None]
    if valid.any():
        same = (ev[:, :, None] == ev[:, None, :]).float()
        L["pair"] = F.binary_cross_entropy_with_logits(out["pair"][valid], same[valid])
    return L


_W = {}


def _build(job):
    step, picks = job
    a = _W["a"]
    items = []
    for k, (si, ri) in enumerate(picks):
        name, root, _wt, recs = _W["sets"][si]
        rng = random.Random(f"{a.seed}/{step}/{k}")
        items.append(make_item(recs[ri], root, rng))
    return step, items


def cmd_train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def say(m):
        print(m, flush=True)
        log.write(m + "\n")
        log.flush()
    sets = load_ann(a.ann)
    tr_sets, va = [], []
    for name, root, wt, recs in sets:
        t = [r for r in recs if not is_val(r)]
        v = [r for r in recs if is_val(r)]
        tr_sets.append((name, root, wt, t))
        va += [(root, r) for r in v]
        ntg = sum(sum(1 for x in r["tg"] if x is not None) for r in t)
        say(f"set {name}: {len(t)} train staves ({ntg} targeted candidates), {len(v)} val, weight {wt}")
    wsum = sum(s[2] for s in tr_sets)
    _W.update(a=a, sets=tr_sets)
    dev = torch.device(a.device)
    model = HeadReader(layers=a.layers).to(dev)
    say(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    start = 0
    rp = os.path.join(a.out, "resume.pt")
    if os.path.exists(rp):
        st = torch.load(rp, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = st["step"]
        say(f"resumed at {start}")

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.steps - a.warmup))))

    def plan(step):
        prng = random.Random(f"{a.seed}/pick/{step}")
        picks = []
        for _ in range(a.batch):
            x, acc, si = prng.random() * wsum, 0.0, 0
            for si, s in enumerate(tr_sets):
                acc += s[2]
                if x < acc:
                    break
            picks.append((si, prng.randrange(len(tr_sets[si][3]))))
        return step, picks

    import collections
    import multiprocessing as mp
    pool = mp.get_context("fork").Pool(a.workers)
    q = collections.deque()
    nxt = start
    while nxt < min(a.steps, start + 4 * a.workers):
        q.append(pool.apply_async(_build, (plan(nxt),)))
        nxt += 1
    model.train()
    t0 = time.time()
    run = collections.defaultdict(float)
    nrun = 0
    share = collections.Counter()
    for step in range(start, a.steps):
        _s, items = q.popleft().get()
        if nxt < a.steps:
            q.append(pool.apply_async(_build, (plan(nxt),)))
            nxt += 1
        for _si, _ri in plan(step)[1]:
            share[tr_sets[_si][0]] += 1
        x, ox, oy, og, om, tg = (t.to(dev) for t in collate(items))
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp):
            out = model(x, ox, oy, og, om)
        out = {k: v.float() for k, v in out.items()}
        L = losses(out, tg, ox, om)
        loss = sum(LOSS_W[k] * v for k, v in L.items())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for k, v in L.items():
            run[k] += float(v.detach())
        run["loss"] += float(loss.detach())
        nrun += 1
        if (step + 1) % a.log_every == 0:
            say(f"step {step + 1} " + " ".join(f"{k} {v / nrun:.4f}" for k, v in sorted(run.items()))
                + f" lr {lr_at(step):.2e} {time.time() - t0:.0f}s")
            run.clear()
            nrun = 0
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1},
                       rp + ".tmp")
            os.replace(rp + ".tmp", rp)
            ck = {"model": model.state_dict(), "cfg": model.cfg, "step": step + 1,
                  "args": {k: v for k, v in vars(a).items() if k != "fn"}}
            torch.save(ck, os.path.join(a.out, "model.pt"))
    pool.close()
    say("share of picks per set: " + json.dumps({k: round(v / sum(share.values()), 4)
                                                 for k, v in sorted(share.items())}))
    # validation: per-candidate accuracy on the held-out staves (full strips up to CW wide crops)
    model.eval()
    acc = collections.Counter()
    with torch.no_grad():
        for i in range(0, len(va), a.batch):
            items = [make_item(r, root, random.Random(0), train=False) for root, r in va[i:i + a.batch]]
            x, ox, oy, og, om, tg = (t.to(dev) for t in collate(items))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp):
                out = model(x, ox, oy, og, om)
            out = {k: v.float() for k, v in out.items()}
            for k, fi in (("kind", 0), ("dpos", 1), ("acc", 2), ("val", 3), ("dots", 4), ("tup", 5),
                          ("tie", 6), ("ferm", 7)):
                t = tg[..., fi]
                m = t >= 0
                acc[k + "_n"] += int(m.sum())
                acc[k + "_ok"] += int((out[k].argmax(-1)[m] == t[m]).sum())
    say("val " + json.dumps({k: round(acc[k + "_ok"] / max(1, acc[k + "_n"]), 4) for k in HEAD_SIZES}))
    say(f"done {a.steps} steps {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- reading

def probs_of(model, maps, grey, objs, cuts, device="cpu"):
    W = maps.shape[2]
    x = torch.from_numpy(net_input(maps, grey))[None].to(device)
    pad = (-W) % 8
    if pad:
        x = F.pad(x, (0, pad))
    geo = H.geo(objs, cuts, W)
    if not objs:
        return None
    ox = torch.tensor([[o["x"] for o in objs]], dtype=torch.float32, device=device)
    oy = torch.tensor([[o["y"] for o in objs]], dtype=torch.float32, device=device)
    og = torch.from_numpy(geo)[None].to(device)
    om = torch.ones(1, len(objs), dtype=torch.bool, device=device)
    with torch.no_grad():
        out = model(x, ox, oy, og, om)
    pr = {k: torch.softmax(v[0].float(), -1).cpu().numpy() for k, v in out.items() if k != "pair"}
    pr["pair"] = torch.sigmoid(out["pair"][0].float()).cpu().numpy()
    return pr


def read_staff(model, maps, grey, bar_q=None, conf_min=0.0, tie_rule=True):
    """-> (bars [assemble dicts, the trailing segment after the final barline dropped when it
    has no event], objs, cuts)."""
    objs, cuts = H.propose(maps)
    pr = probs_of(model, maps, grey, objs, cuts)
    if pr is None:
        return [], objs, cuts
    bars = H.assemble(objs, cuts, pr, bar_q=bar_q, conf_min=conf_min, tie_rule=tie_rule)
    if len(bars) > 1 and bars[-1]["toks"] == ["|"]:
        bars = bars[:-1]
    return bars, objs, cuts


def job_r(model, r, maps, grey, bar_q=None):
    """reader_job --headread: the sequence reader's decoded staff r with its bars replaced by the
    head reader's (clef, key, time and context tokens stay).  Per-token p = the bar's confidence,
    0 for an open bar; r["hr"] = the head reader's bars (headread.assemble dicts)."""
    toks = [T.VOCAB[i] for i in r["ids"]]
    hdr = []
    for t in toks:
        if t == "<bos>" or t.startswith(("ctx:", "clef:", "key:", "time:")):
            hdr.append(t)
        else:
            break
    bars, _objs, _cuts = read_staff(model, maps, grey, bar_q=bar_q)
    ids, p = [T.TOK[t] for t in hdr], [1.0] * len(hdr)
    for b in bars:
        c = 0.0 if b["open"] else max(float(b["conf"]), 1e-6)
        ids += [T.TOK[t] for t in b["toks"]]
        p += [c] * len(b["toks"])
    ids.append(T.EOS)
    p.append(1.0)
    return {"ids": ids, "p": p, "alt": list(ids), "altp": [0.0] * len(ids), "hr": bars,
            "prefix": r.get("prefix", [])}


def cmd_read(a):
    from . import reader_markeval as ME
    from . import reader_real as R
    torch.set_num_threads(a.threads)
    model, ck = load(a.model)
    movements = json.load(open(a.movements)) if a.movements else {}
    k, n = (int(x) for x in a.shard.split("/"))
    rows = ME.load_rows(a.labels)
    out = open(a.out, "w")
    for i, r in enumerate(rows):
        if i % n != k:
            continue
        if a.pages_mod:
            m_, v_ = (int(x) for x in a.pages_mod.split(":"))
            pi = H.page_index(r["id"])
            if pi is None or pi % m_ != v_:
                continue
        if a.val_set:
            # only the validation staves of a training set (is_val of its annotation key; the set
            # name as headread build got it, "src" = the row's src, as for the Haydn parts)
            name = r.get("src", "") if a.val_set == "src" else a.val_set
            if not is_val({"key": [name, r.get("src", ""), r["id"], r["j"]]}):
                continue
            if a.val_set == "src" and H.page_index(r["id"]) is not None and H.page_index(r["id"]) % 4 == 1:
                continue                    # the Haydn parts' test pages never trained
        z = np.load(R.strip_file(r["_dir"], r["id"]))
        maps, grey = z[f"m{r['j']}"], z[f"g{r['j']}"]
        bar_q = None
        if a.bar_q == "label":
            ct = next((T.VOCAB[t] for t in r["sets"]["truth"]["ids"]
                       if T.VOCAB[t].startswith("ctx:") and "/" in T.VOCAB[t]), None)
            if ct:
                num, den = (int(x) for x in ct[4:].split("/"))
                bar_q = Fraction(4 * num, den)
        elif a.bar_q == "movement":
            t_ = (movements.get(str(r["mvt"])) or {}).get("time", "?")
            if "/" in t_:
                num, den = (int(x) for x in t_.split("/"))
                bar_q = Fraction(4 * num, den)
        bars, objs, cuts = read_staff(model, maps, grey, bar_q=bar_q, tie_rule=not a.no_tie_rule)
        lab_bars, _truth = ME.label_bars(r)
        rd = ["<bos>"] + [t for b in bars for t in b["toks"]] + ["<eos>"]
        out.write(json.dumps({"id": r["id"], "j": r["j"], "src": r.get("src"), "unit": r.get("unit"),
                              "mvt": r["mvt"], "n_lab": len(lab_bars), "n_rd": len(bars), "rd": rd,
                              "conf": [b["conf"] for b in bars], "open": [b["open"] for b in bars],
                              "notes": [b["notes"] for b in bars]}) + "\n")
        out.flush()
    out.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("train")
    b.add_argument("--ann", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--steps", type=int, default=10000)
    b.add_argument("--batch", type=int, default=16)
    b.add_argument("--lr", type=float, default=3e-4)
    b.add_argument("--warmup", type=int, default=500)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--device", default="cpu")
    b.add_argument("--threads", type=int, default=2)
    b.add_argument("--workers", type=int, default=5)
    b.add_argument("--save-every", type=int, default=1000)
    b.add_argument("--log-every", type=int, default=100)
    b.add_argument("--layers", type=int, default=4,
                   help="transformer layers over the candidates (0: each candidate alone, the ablation)")
    b.add_argument("--amp", action="store_true",
                   help="bf16 autocast (the RX 9060: CNN fwd+bwd 0.2 s instead of 0.78 s per batch of 16)")
    b.set_defaults(fn=cmd_train)
    b = sub.add_parser("read")
    b.add_argument("--model", required=True)
    b.add_argument("--labels", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--movements", default=None)
    b.add_argument("--bar-q", choices=("label", "movement", "none"), default="none")
    b.add_argument("--pages-mod", default="")
    b.add_argument("--no-tie-rule", action="store_true",
                   help="keep ties to a rest or to another staff position (headread.assemble tie_rule)")
    b.add_argument("--val-set", default="",
                   help="read only the validation staves (1 in 20) of this training set name")
    b.add_argument("--shard", default="0/1")
    b.add_argument("--threads", type=int, default=1)
    b.set_defaults(fn=cmd_read)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
