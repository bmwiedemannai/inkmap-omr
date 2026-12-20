#!/usr/bin/env python3
"""Learned notation graph, part 3: the pair classifier and its training.

One small CNN scores every candidate pair (and single node) of graph_nodes.candidates: input
= the 9-channel crop (ink, filled / hollow heads, stems, beams+flags, symbols, lines, mask of
node A, mask of node B; 5 x 5 spaces) + 20 geometry numbers + the relation; output = the
relation's classes (graph_nodes.REL: binary links, beam / flag multiplicities, rest values,
head kinds).  The logits of all relations share one output layer; a sample's loss is taken
over its relation's slice only.

Training data: graph_labels build parts (npz).  Sampling weight per sample = source weight
(--real-share of every batch from the real sources, the rest synthetic; inside each side by
the --src weights) x relation balance (every relation gets at least --rel-floor of its side's
weight where it has samples).  Round 2: every batch holds exactly round(batch x real-share)
real samples (two draws, real and synthetic; round 1 drew the share only on average); the
drawn share per source is written to train.json (drawn_share).  The sampler and the model are seeded; a fixed share of staves
(by sample index hash) is held out for validation and per-relation temperature scaling.

Usage:
  graph_model.py train --data DIR[,DIR] --out DIR [--real SRC,SRC] [--real-share 0.5]
                       [--steps 20000] [--batch 512] [--device cuda] [--seed 0]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import graph_nodes as G

N_REL = len(G.REL)
N_CLS = [c for _a, _b, c in G.REL.values()]
OFFS = np.cumsum([0] + N_CLS)[:-1].tolist()
N_OUT = sum(N_CLS)
GEO_USED = None              # set by load_data: geometry numbers every part of the training data has


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class PairNet(nn.Module):
    """n_rel / n_out: the relations a checkpoint was trained with (an older checkpoint knows a
    prefix of graph_nodes.REL; its outputs are padded with -1e4 for the newer relations, which
    graph_read does not ask it for)."""

    def __init__(self, width=32, n_rel=None, n_out=None, n_geo=None, geo_used=None):
        super().__init__()
        n_rel = n_rel or N_REL
        n_out = n_out or N_OUT
        self.n_geo = n_geo or G.N_GEO
        # geometry numbers the training data had (older sets: 20; the rest were zero in training
        # and are zeroed here too)
        self.geo_used = geo_used or self.n_geo
        self.n_rel, self.n_out = n_rel, n_out
        w = width
        self.cnn = nn.Sequential(block(G.N_CH, w), nn.MaxPool2d(2), block(w, 2 * w), nn.MaxPool2d(2),
                                 block(2 * w, 3 * w), nn.MaxPool2d(2), block(3 * w, 4 * w))
        self.geo = nn.Sequential(nn.Linear(self.n_geo, 64), nn.ReLU(inplace=True), nn.Linear(64, 64),
                                 nn.ReLU(inplace=True))
        self.rel = nn.Embedding(n_rel, 16)
        self.head = nn.Sequential(nn.Linear(8 * w + 64 + 16, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(0.1), nn.Linear(256, n_out))
        self.register_buffer("temp", torch.ones(n_rel))

    def forward(self, img, geo, rel):
        x = self.cnn(img)
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        geo = geo[:, :self.n_geo]
        if self.geo_used < self.n_geo:
            geo = torch.cat([geo[:, :self.geo_used], geo.new_zeros(geo.shape[0], self.n_geo - self.geo_used)], 1)
        g = self.geo(geo.clamp(-20, 20))
        lo = self.head(torch.cat([x, g, self.rel(rel.clamp(max=self.n_rel - 1))], 1))
        if self.n_out < N_OUT:
            lo = torch.cat([lo, lo.new_full((lo.shape[0], N_OUT - self.n_out), -1e4)], 1)
        return lo


_MASK = {}


def rel_mask(device):
    if device not in _MASK:
        m = torch.full((N_REL, N_OUT), -1e4)
        for r, (o, c) in enumerate(zip(OFFS, N_CLS)):
            m[r, o:o + c] = 0
        _MASK[device] = m.to(device)
    return _MASK[device]


def masked_logits(model, img, geo, rel):
    lo = model(img, geo, rel)
    t = torch.cat([model.temp, model.temp.new_ones(N_REL - model.n_rel)]) if model.n_rel < N_REL else model.temp
    return lo / t[rel][:, None] + rel_mask(lo.device)[rel]


def probs(model, img, geo, rel):
    """-> list of numpy prob vectors, one per sample, over its relation's classes."""
    p = torch.softmax(masked_logits(model, img, geo, rel), 1).cpu().numpy()
    r = rel.cpu().numpy()
    return [p[k, OFFS[r[k]]:OFFS[r[k]] + N_CLS[r[k]]] for k in range(len(r))]


def to_input(img_u8, geo, rel, device):
    img = torch.as_tensor(img_u8, device=device).float().div_(255)
    return img, torch.as_tensor(geo, device=device).float(), torch.as_tensor(rel, device=device).long()


def load_data(dirs):
    """all parts of the data directories, filled into arrays allocated once (the crops of a
    round are ~10+ GB: concatenating would hold them twice)."""
    files = []
    for d in dirs.split(","):
        files += sorted(glob.glob(os.path.join(d, "part-*.npz")))
    metas = [json.load(open(f[:-4] + ".json")) for f in files]
    names = sorted({s for j in metas for s in j["sources"]})
    sizes = []
    for f in files:
        with np.load(f) as z:
            sizes.append(len(z["rel"]))
    n = sum(sizes)
    img = np.empty((n, G.N_CH, G.CROP, G.CROP), np.uint8)
    geo = np.empty((n, G.N_GEO), np.float32)
    rel = np.empty(n, np.uint8)
    tgt = np.empty(n, np.uint8)
    src = np.empty(n, np.int64)
    o = 0
    global GEO_USED
    GEO_USED = G.N_GEO
    for f, j, k in zip(files, metas, sizes):
        with np.load(f) as z:
            img[o:o + k] = z["img"]
            gz = z["geo"]
            GEO_USED = min(GEO_USED, gz.shape[1])
            geo[o:o + k] = 0
            geo[o:o + k, :gz.shape[1]] = gz
            rel[o:o + k] = z["rel"]
            tgt[o:o + k] = z["tgt"]
            src[o:o + k] = [names.index(j["sources"][i]) for i in z["src"]]
        o += k
    return img, geo, rel, tgt, src, names


def weights(rel, src, names, real, src_w, real_share, rel_floor):
    """per-sample sampling weight; -> (w, report)."""
    w = np.zeros(len(rel), np.float64)
    is_real = np.array([names[s] in real for s in src])
    rep = {}
    for side, share in ((True, real_share), (False, 1 - real_share)):
        m = is_real == side
        if not m.any():
            continue
        sw = np.array([src_w.get(names[s], 1.0) for s in src[m]])
        # inside a side: source weights normalised per source, then relations balanced
        srcs = np.unique(src[m])
        tot = sum(src_w.get(names[s], 1.0) for s in srcs)
        ws = np.zeros(m.sum())
        for s in srcs:
            ms = src[m] == s
            rels_s = rel[m][ms]
            share_s = src_w.get(names[s], 1.0) / tot
            present = np.unique(rels_s)
            # each relation: max(its natural share, rel_floor) of the source
            nat = np.array([(rels_s == r).mean() for r in present])
            want = np.maximum(nat, rel_floor)
            want /= want.sum()
            wr = np.zeros(ms.sum())
            for r, wv in zip(present, want):
                mr = rels_s == r
                wr[mr] = wv / mr.sum()
            ws[ms] = wr * share_s
        del sw
        w[m] = ws * share
        rep["real" if side else "synthetic"] = round(float(share), 4)
    rep["per_source"] = {names[s]: round(float(w[src == s].sum() / w.sum()), 4) for s in np.unique(src)}
    return w / w.sum(), rep


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    # MIOpen's deterministic mode made a step ~10x slower (0.4 s at batch 512, 20 Dec 2026);
    # GPU training is not bit-reproducible anyway (the readings are evaluated on the CPU)
    torch.backends.cudnn.deterministic = a.deterministic
    torch.backends.cudnn.benchmark = not a.deterministic
    dev = a.device
    img, geo, rel, tgt, src, names = load_data(a.data)
    n = len(rel)
    # validation: every sample whose index hash falls below val share (parts are staff-ordered,
    # so neighbouring samples come from one staff: hash blocks of 64 samples)
    blk = np.arange(n) // 64
    hv = np.array([zlib.crc32(f"{b}".encode()) % 1000 for b in range(blk.max() + 1)])[blk]
    val = hv < int(a.val * 1000)
    tr = ~val
    real = set(a.real.split(",")) if a.real else set()
    src_w = {}
    for x in (a.src_w or "").split(","):
        if x:
            k, v = x.split(":")
            src_w[k] = float(v)
    w, rep = weights(rel[tr], src[tr], names, real, src_w, a.real_share, a.rel_floor)
    os.makedirs(a.out, exist_ok=True)
    info = {"samples": int(n), "train": int(tr.sum()), "val": int(val.sum()), "sources": names,
            "real": sorted(real), "sampling": rep,
            "per_rel_train": {r: int((rel[tr] == k).sum()) for r, k in G.REL_ID.items()},
            "args": vars(a)}
    print(json.dumps(info, indent=1), flush=True)
    tri = np.flatnonzero(tr)
    model = PairNet(a.width, geo_used=GEO_USED).to(dev)
    info["geo_used"] = GEO_USED
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    # the crops stay in host memory (uint8; a batch is a few MB), the rest on the device
    t_img = torch.from_numpy(img)
    t_geo = torch.from_numpy(geo).to(dev)
    t_rel = torch.from_numpy(rel.astype(np.int64)).to(dev)
    t_tgt = torch.from_numpy(tgt.astype(np.int64)).to(dev)
    offs = torch.tensor(OFFS, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(a.seed)
    wt = torch.from_numpy(w)
    t_tri = torch.from_numpy(tri)
    log = open(os.path.join(a.out, "train.log"), "a")
    t0 = time.time()
    real_drawn = 0
    is_real_t = torch.tensor([names[s] in real for s in src], dtype=torch.bool)
    # every batch: exactly n_real real samples (two draws)
    rmask = is_real_t[t_tri]
    w_r, w_s = wt * rmask, wt * ~rmask
    n_real = int(round(a.batch * a.real_share)) if w_r.sum() > 0 and w_s.sum() > 0 else None
    src_t = torch.from_numpy(src)
    drawn_src = torch.zeros(len(names), dtype=torch.int64)
    real_min, real_max = a.batch, 0
    model.train()
    for step in range(1, a.steps + 1):
        if n_real is None:
            idx = t_tri[torch.multinomial(wt, a.batch, replacement=True, generator=gen)]
        else:
            idx = torch.cat([t_tri[torch.multinomial(w_r, n_real, replacement=True, generator=gen)],
                             t_tri[torch.multinomial(w_s, a.batch - n_real, replacement=True, generator=gen)]])
        nr = int(is_real_t[idx].sum())
        real_drawn += nr
        real_min, real_max = min(real_min, nr), max(real_max, nr)
        drawn_src += torch.bincount(src_t[idx], minlength=len(names))
        idd = idx.to(dev)
        x = t_img[idx].to(dev, non_blocking=True).float().div_(255)
        if a.flip_aug:
            pass
        r = t_rel[idd]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and dev.startswith("cuda")):
            lo = model(x, t_geo[idd], r)
        lo = lo.float() + rel_mask(dev)[r]
        loss = F.cross_entropy(lo, offs[r] + t_tgt[idd])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == a.steps or step == 50:
            msg = f"step {step} loss {loss.item():.4f} real_share_drawn {real_drawn / (step * a.batch):.4f} t {time.time() - t0:.0f}s"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
    model.eval()
    # per-relation temperature on the validation samples
    vi = np.flatnonzero(val)
    with torch.no_grad():
        los = []
        for k in range(0, len(vi), 4096):
            ic = torch.from_numpy(vi[k:k + 4096])
            ii = ic.to(dev)
            los.append(model(t_img[ic].to(dev).float().div_(255), t_geo[ii], t_rel[ii]).float())
        lo_v = torch.cat(los) + rel_mask(dev)[t_rel[torch.from_numpy(vi).to(dev)]]
    rv = t_rel[torch.from_numpy(vi).to(dev)]
    yv = offs[rv] + t_tgt[torch.from_numpy(vi).to(dev)]
    temps = torch.ones(N_REL, device=dev)
    for r in range(N_REL):
        m = rv == r
        if m.sum() < 50:
            continue
        lt = torch.zeros(1, device=dev, requires_grad=True)
        o2 = torch.optim.LBFGS([lt], lr=0.1, max_iter=100)
        lr_, yr = lo_v[m].detach(), yv[m]

        def clo():
            o2.zero_grad()
            ll = F.cross_entropy(lr_ / lt.exp(), yr)
            ll.backward()
            return ll
        o2.step(clo)
        temps[r] = lt.exp().detach().clamp(0.25, 4.0)
    model.temp.copy_(temps)
    with torch.no_grad():
        pred = (lo_v / temps[rv][:, None]).argmax(1)
        acc = {}
        for name, r in G.REL_ID.items():
            m = rv == r
            if m.any():
                acc[name] = {"n": int(m.sum()), "acc": round(float((pred[m] == yv[m]).float().mean()), 4),
                             "temp": round(float(temps[r]), 3)}
    info["val"] = acc
    info["real_share_drawn"] = round(real_drawn / (a.steps * a.batch), 4)
    info["real_share_batch_min_max"] = [round(real_min / a.batch, 4), round(real_max / a.batch, 4)]
    info["drawn_share"] = {names[k]: round(int(drawn_src[k]) / (a.steps * a.batch), 4) for k in range(len(names))}
    info["seconds"] = round(time.time() - t0)
    path = os.path.join(a.out, "graph.pt")
    torch.save({"model": model.state_dict(), "width": a.width, "rel": list(G.REL), "n_cls": N_CLS,
                "crop": G.CROP, "n_ch": G.N_CH, "n_geo": G.N_GEO, "geo_used": GEO_USED}, path)
    info["sha256"] = sha256(path)
    json.dump(info, open(os.path.join(a.out, "train.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps({"val": acc, "sha256": info["sha256"], "real_share_drawn": info["real_share_drawn"]},
                     indent=1), flush=True)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    k = len(ck["rel"])
    assert ck["rel"] == list(G.REL)[:k], "relation list is not a prefix of graph_nodes.REL"
    # checkpoints before geo_used was recorded (g1: 20 numbers; g2: 24 numbers of which the
    # training set ds4 had 20) used 20
    m = PairNet(ck["width"], n_rel=k, n_out=sum(ck["n_cls"]), n_geo=ck.get("n_geo", 20),
                geo_used=ck.get("geo_used") or 20)
    m.load_state_dict(ck["model"])
    m.eval()
    m.rels = list(ck["rel"])
    return m.to(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--real", default="")
    t.add_argument("--src-w", default="")
    t.add_argument("--real-share", type=float, default=0.5)
    t.add_argument("--rel-floor", type=float, default=0.04)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--val", type=float, default=0.03)
    t.add_argument("--device", default="cuda")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--flip-aug", action="store_true")
    t.add_argument("--deterministic", action="store_true")
    t.add_argument("--amp", action="store_true", help="bf16 autocast on the GPU")
    a = ap.parse_args()
    return {"train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
