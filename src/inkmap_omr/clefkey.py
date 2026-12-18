#!/usr/bin/env python3
"""Clef and key-signature reader for staff starts (18 Dec 2026, user: a reliable reader for every clef common in
choral and orchestral music since 1800, with all key signatures; part of inkmap, for homr too).

Input: the start of a staff strip as reader_data.strip cuts it (8 px per staff space, staff centre at mid height):
rows 16..112 (12 spaces), columns 0..176 (22 spaces: the clef and up to 7 accidentals), as CHANNELS of the
detector's class maps (v5: staff, heads, ledger, clef G / F / C / 8, time signature, key sharp / flat / natural,
bar line, accidentals, structure, text) plus the grey image.
Outputs: clef (CLEFS: sign + line, "none" = no clef printed, "perc"), octave mark (-1 / 0 / +1: an 8 below /
none / above) and key (-7..+7 fifths), each with its probability.

  data   build OUT.npz from label rows (JSONL: strips dir, page, j, clef_sign, clef_line, clef_octave|null, key|null,
         src) -> X uint8 [N, C, 96, 176], y_clef, y_oct, y_key (-1 = not labelled), src
  synth  label rows for clefkey_synth.py pages (labels/<page>.json against the strips found on the page: same
         count, all usable, else the page is left out)
  train  on one or more npz (gpuai), validation on held-out pages of every source; --grey-only: the grey channel
         alone (the variant homr runs on its own page image, homr --clef-key-model); --out model.pt
  eval   a model on an npz: accuracy per head and source, confusion of the errors, accuracy at p >= 0.9
  predict  every staff of a strips dir -> JSONL readings with probabilities
  export   ONNX of a model (for homr)
usage: clefkey.py data ROWS.jsonl OUT.npz | synth SYNTH_DIR RD_DIR OUT.jsonl | train --data A.npz,B.npz --out M.pt
       | predict --model M.pt --strips RD_DIR --out OUT.jsonl | export --model M.pt --out M.onnx
       | eval --model M.pt --data X.npz
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import numpy as np

CLEFS = ["G2", "G1", "C1", "C2", "C3", "C4", "C5", "F3", "F4", "F5", "perc", "none"]
OCT = [-1, 0, 1]
KEYS = list(range(-7, 8))
CHANNELS = [1, 2, 16, 10, 11, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 29, 30, 31]   # detector v5 class ids
Y0, Y1, W = 16, 112, 176


def crop(maps, grey):
    """(len(CHANNELS)+1, 96, 176) uint8 from a strip's maps [K, 128, w] and grey [128, w] (right-padded)"""
    x = np.zeros((len(CHANNELS) + 1, Y1 - Y0, W), np.uint8)
    w = min(W, maps.shape[2])
    for i, c in enumerate(CHANNELS):
        if c < maps.shape[0]:
            x[i, :, :w] = maps[c, Y0:Y1, :w]
    x[-1, :, :w] = 255 - grey[Y0:Y1, :w]          # ink high, as the maps
    return x


def clef_name(sign, line):
    if sign in ("none", "perc"):
        return sign
    if sign == "percussion":
        return "perc"
    n = f"{sign}{line}"
    return n if n in CLEFS else None


def cmd_data(a):
    rows = [json.loads(l) for l in open(a.rows)]
    X, yc, yo, yk, src, grp = [], [], [], [], [], []
    cache = {}
    for r in rows:
        f = os.path.join(r["strips"], "strips", r["page"] + ".npz")
        if f not in cache:
            cache.clear()
            cache[f] = np.load(f)
        z = cache[f]
        if f"m{r['j']}" not in z:
            continue
        X.append(crop(z[f"m{r['j']}"], z[f"g{r['j']}"]))
        c = clef_name(r.get("clef_sign"), r.get("clef_line")) if r.get("clef_sign") else None
        yc.append(CLEFS.index(c) if c in CLEFS else -1)
        yo.append(OCT.index(r["clef_octave"]) if r.get("clef_octave") in OCT else -1)
        yk.append(KEYS.index(r["key"]) if r.get("key") in KEYS else -1)
        src.append(r.get("src", "?"))
        grp.append(os.path.basename(os.path.normpath(r["strips"])) + "/" + r["page"])
    np.savez_compressed(a.out, X=np.stack(X), y_clef=np.array(yc, np.int64), y_oct=np.array(yo, np.int64),
                        y_key=np.array(yk, np.int64), src=np.array(src), grp=np.array(grp))
    print(a.out, len(X), Counter(src), "clef labelled", sum(1 for v in yc if v >= 0), "key labelled",
          sum(1 for v in yk if v >= 0))


def cmd_synth(a):
    meta = {}
    for f in glob.glob(os.path.join(a.rd, "pages-*.jsonl")):
        for line in open(f):
            m = json.loads(line)
            meta[m["id"]] = m
    out, c = open(a.out, "w"), Counter()
    for pid, m in sorted(meta.items()):
        lf = os.path.join(a.synth, "labels", pid + ".json")
        if not os.path.exists(lf):
            continue
        labs = [s for sys_ in json.load(open(lf)) for s in sys_]
        if len(labs) != len(m["staves"]) or not all(m["strip_ok"]):
            c["page left out (staff count / strip)"] += 1
            continue
        for j, lab in enumerate(labs):
            sign = {"percussion": "perc"}.get(lab["sign"], lab["sign"])
            out.write(json.dumps({"strips": a.rd, "page": pid, "j": j, "clef_sign": sign, "clef_line": lab["line"],
                                  "clef_octave": lab["octave"], "key": lab["key"], "src": "synth"}) + "\n")
            c["staffs"] += 1
        c["pages"] += 1
    print(dict(c))


def model_def(nin):
    import torch.nn as nn

    def block(i, o, s):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(block(nin, 32, 1), block(32, 48, 2), block(48, 64, 2), block(64, 96, 2),
                                   block(96, 128, 2))          # 96x176 -> 6x11
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(128 * 6 * 11, 256)
            self.h_clef = nn.Linear(256, len(CLEFS))
            self.h_oct = nn.Linear(256, len(OCT))
            self.h_key = nn.Linear(256, len(KEYS))

        def forward(self, x):
            h = self.f(x).flatten(1)
            h = nn.functional.relu(self.fc(self.drop(h)))
            return self.h_clef(h), self.h_oct(h), self.h_key(h)
    return Net()


def load_npz(paths, grey_only=False):
    """grey_only: the grey channel alone (a model homr can run on its own page image, without the detector)"""
    Xs, C, O, K, S, G = [], [], [], [], [], []
    for p in paths.split(","):
        z = np.load(p)
        x = z["X"]
        Xs.append(np.ascontiguousarray(x[:, -1:]) if grey_only else x)
        del x
        C.append(z["y_clef"]), O.append(z["y_oct"]), K.append(z["y_key"]), S.append(z["src"])
        G.append(z["grp"] if "grp" in z else np.array([f"{p}/{i}" for i in range(len(z["src"]))]))
    load_npz.groups = np.concatenate(G)
    return np.concatenate(Xs), np.concatenate(C), np.concatenate(O), np.concatenate(K), np.concatenate(S)


def cmd_train(a):
    import torch
    import torch.nn as nn
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    X, C, O, K, S = load_npz(a.data, a.grey_only)
    if a.exclude_groups:
        drop = set(open(a.exclude_groups).read().split())
        keep = np.array([g not in drop for g in load_npz.groups])
        X, C, O, K, S = X[keep], C[keep], O[keep], K[keep], S[keep]
        load_npz.groups = load_npz.groups[keep]
        print("left out", int((~keep).sum()), "rows of excluded groups", flush=True)
    n = len(X)
    # validation: a fixed share of the pages of every source (a page's staffs are all on one side)
    groups = load_npz.groups
    ug = sorted(set(groups))
    vg = {g for g in ug if int.from_bytes(__import__("hashlib").sha1(f"{a.seed}{g}".encode()).digest()[:4],
                                          "big") / 2 ** 32 < a.val}
    isval = np.array([g in vg for g in groups])
    va, tr = np.flatnonzero(isval), np.flatnonzero(~isval)
    w = np.ones(n, np.float64)
    for s_, f in (s.split("=") for s in a.src_weight.split(",") if s):
        w[S == s_] = float(f)
    p = w[tr] / w[tr].sum()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = model_def(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    Xt = torch.from_numpy(X)

    amp = dev == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def batch(ids, aug):
        x = Xt[torch.from_numpy(ids)].to(dev).float().div_(255)    # uint8 to the device, then float
        if aug:
            # shifts of up to 1.5 staff spaces across (homr's staff grid starts the staff up to a space or two off
            # the detector's staff finder) and 2 px up/down (the strip's centre line), ink strength
            dx, dy = rng.integers(-a.shift, a.shift + 1), rng.integers(-2, 3)
            x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
            x = x * float(rng.uniform(0.7, 1.15))
            if a.scale > 0:
                # another staff-space estimate (homr's) scales the piece around its centre line
                f = float(rng.uniform(1 - a.scale, 1 + a.scale))
                h, w = x.shape[2], x.shape[3]
                y = torch.nn.functional.interpolate(x, scale_factor=f, mode="bilinear", align_corners=False)
                out = torch.zeros_like(x)
                yh, yw = y.shape[2], y.shape[3]
                top = (yh - h) // 2
                if top >= 0:
                    out[:, :, :, :min(w, yw)] = y[:, :, top:top + h, :min(w, yw)]
                else:
                    out[:, :, -top:-top + yh, :min(w, yw)] = y[:, :, :, :min(w, yw)]
                x = out
        return (x.to(dev), torch.from_numpy(C[ids]).to(dev), torch.from_numpy(O[ids]).to(dev),
                torch.from_numpy(K[ids]).to(dev))

    for step in range(a.steps):
        net.train()
        ids = rng.choice(tr, a.batch, p=p)
        x, c, o, k = batch(ids, True)
        # float16 where it is safe (3x faster on gpuai's GPU, 18 Dec), the losses in float32
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            lc, lo, lk = net(x)
        loss = ce(lc.float(), c) + 0.5 * ce(lo.float(), o) + ce(lk.float(), k)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 500 == 0 or step == a.steps - 1:
            acc = evaluate(net, X, C, O, K, S, va, dev)
            net.train()
            print(step, round(float(loss), 4), json.dumps(acc), flush=True)
    torch.save({"state": net.state_dict(), "nin": X.shape[1], "grey_only": a.grey_only, "clefs": CLEFS, "oct": OCT, "keys": KEYS,
                "channels": CHANNELS, "crop": [Y0, Y1, W], "data": a.data, "steps": a.steps, "seed": a.seed}, a.out)


def predict(net, X, dev, bs=256):
    import torch
    net.eval()
    outs = [[], [], []]
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).float().div_(255).to(dev)
            for h, o in zip(outs, net(x)):
                h.append(torch.softmax(o, 1).cpu().numpy())
    return [np.concatenate(o) for o in outs]


def evaluate(net, X, C, O, K, S, ids, dev):
    pc, po, pk = predict(net, X[ids], dev)
    res = {}
    for s_ in sorted(set(S[ids])):
        m = S[ids] == s_
        r = {}
        for name, p, y in (("clef", pc, C[ids]), ("oct", po, O[ids]), ("key", pk, K[ids])):
            mm = m & (y >= 0)
            if mm.any():
                r[name] = f"{(p[mm].argmax(1) == y[mm]).mean():.4f}/{int(mm.sum())}"
        res[s_] = r
    return res


def cmd_eval(a):
    import torch
    ck = torch.load(a.model, map_location="cpu")
    net = model_def(ck["nin"])
    net.load_state_dict(ck["state"])
    X, C, O, K, S = load_npz(a.data, ck.get("grey_only", False))
    pc, po, pk = predict(net, X, "cpu")
    for name, p, y, labels in (("clef", pc, C, CLEFS), ("oct", po, O, OCT), ("key", pk, K, KEYS)):
        m = y >= 0
        if not m.any():
            continue
        pred = p.argmax(1)
        print(name, f"{(pred[m] == y[m]).mean():.4f}", int(m.sum()))
        conf = Counter((labels[y[i]], labels[pred[i]]) for i in np.flatnonzero(m) if pred[i] != y[i])
        print("  errors (truth, read):", conf.most_common(12))
        # reliability: accuracy when the probability is >= 0.9
        hi = m & (p.max(1) >= 0.9)
        if hi.any():
            print(f"  p>=0.9: {(pred[hi] == y[hi]).mean():.4f} of {int(hi.sum())} ({hi.sum() / m.sum():.1%})")


def cmd_predict(a):
    """Every staff of a strips dir (reader_real strips: pages-*.jsonl, strips/<page>.npz) -> JSONL {page, j, clef,
    clef_p, octave, octave_p, key, key_p, p_clef: [...], p_key: [...]} (probabilities rounded to 4 places)"""
    import torch
    ck = torch.load(a.model, map_location="cpu")
    net = model_def(ck["nin"])
    net.load_state_dict(ck["state"])
    torch.set_num_threads(a.threads)
    pages = []
    for f in sorted(glob.glob(os.path.join(a.strips, "pages-*.jsonl"))):
        pages += [json.loads(l)["id"] for l in open(f)]
    with open(a.out, "w") as fo:
        for pid in sorted(set(pages)):
            z = np.load(os.path.join(a.strips, "strips", pid + ".npz"))
            js = sorted(int(k[1:]) for k in z.files if k.startswith("m"))
            if not js:
                continue
            X = np.stack([crop(z[f"m{j}"], z[f"g{j}"]) for j in js])
            if ck.get("grey_only"):
                X = np.ascontiguousarray(X[:, -1:])
            pc, po, pk = predict(net, X, "cpu")
            for i, j in enumerate(js):
                fo.write(json.dumps({"page": pid, "j": j, "clef": CLEFS[int(pc[i].argmax())],
                                     "clef_p": round(float(pc[i].max()), 4), "octave": OCT[int(po[i].argmax())],
                                     "octave_p": round(float(po[i].max()), 4), "key": KEYS[int(pk[i].argmax())],
                                     "key_p": round(float(pk[i].max()), 4),
                                     "p_clef": [round(float(v), 4) for v in pc[i]],
                                     "p_key": [round(float(v), 4) for v in pk[i]]}) + "\n")
    print(a.out, len(set(pages)), "pages")


def cmd_export(a):
    """ONNX for homr (--clef-key-model): input x float [N, C, 96, 176] (ink high, 0..1), outputs the three heads'
    logits clef [N, 12], octave [N, 3], key [N, 15]"""
    import torch
    ck = torch.load(a.model, map_location="cpu")
    net = model_def(ck["nin"])
    net.load_state_dict(ck["state"])
    net.eval()
    x = torch.zeros(1, ck["nin"], Y1 - Y0, W)
    torch.onnx.export(net, x, a.out, input_names=["x"], output_names=["clef", "octave", "key"],
                      dynamic_axes={"x": {0: "n"}, "clef": {0: "n"}, "octave": {0: "n"}, "key": {0: "n"}},
                      opset_version=17, dynamo=False)
    print(a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("rows")
    d.add_argument("out")
    s = sub.add_parser("synth")
    s.add_argument("synth")
    s.add_argument("rd")
    s.add_argument("out")
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=8000)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--val", type=float, default=0.05)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--src-weight", default="", help="sampling weight per source, e.g. synth=1,real=2")
    t.add_argument("--grey-only", action="store_true", help="the grey channel alone (for homr)")
    t.add_argument("--shift", type=int, default=8, help="random shift across, px (8 px = 1 staff space)")
    t.add_argument("--scale", type=float, default=0.0, help="random scale around the centre line, e.g. 0.1")
    t.add_argument("--exclude-groups", default="", help="file of page groups (strips-dir/page) to leave out")
    t.add_argument("--no-amp", action="store_true", help="float32 throughout (default on a GPU: float16 autocast)")
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--data", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--model", required=True)
    pr.add_argument("--strips", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--threads", type=int, default=4)
    x = sub.add_parser("export")
    x.add_argument("--model", required=True)
    x.add_argument("--out", required=True)
    a = ap.parse_args()
    {"predict": cmd_predict, "export": cmd_export, "data": cmd_data, "synth": cmd_synth, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
