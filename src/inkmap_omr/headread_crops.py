#!/usr/bin/env python3
"""Crops of sampled bars for the error taxonomy of the head reader (20 Dec 2026).

From a headread_score --dump file: a seeded sample of bars of one kind (default: the head reader
answered and is wrong), each drawn as its grey strip segment (the bar +- 2 spaces, x3) with the
head reader's candidates marked (green note, blue rest, red false, grey grace) and three text
lines: label, head reader, M9.  Montages of 5 bars per PNG.

usage: headread_crops.py --dump BARS.jsonl --labels DIR[,DIR] --model M.pt --out DIR [--n 30]
                         [--seed 20261220] [--state answered_wrong|wrong_not_agreed|agree_wrong|caught|false_alarm]
"""
import argparse
import json
import os
import random
import sys

import numpy as np


def main():
    import cv2
    from . import headread as H
    from . import headread_model as HM
    from . import reader_markeval as ME
    from . import reader_real as R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", default="20261220")
    ap.add_argument("--state", default="answered_wrong")
    ap.add_argument("--src-prefix", default="", help="only rows whose src starts with this")
    a = ap.parse_args()
    rows = {(r.get("src"), r["id"], r["j"]): r for r in ME.load_rows(a.labels)}
    bars = [json.loads(l) for l in open(a.dump)]
    bars = [b for b in bars if (b.get("src") or "").startswith(a.src_prefix)]
    if a.state == "answered_wrong":
        pick = [b for b in bars if "new" in b and not b.get("open") and not b["new_right"]]
    elif a.state == "wrong_not_agreed":
        pick = [b for b in bars if "new" in b and not b.get("open") and not b["new_right"]
                and b.get("state") != "agree"]
    elif a.state == "agree_wrong":
        pick = [b for b in bars if b.get("state") == "agree" and not b.get("m9_right")]
    elif a.state == "caught":
        pick = [b for b in bars if b.get("state") in ("disagree", "open") and b.get("m9_right") is False]
    else:
        pick = [b for b in bars if b.get("state") in ("disagree",) and b.get("m9_right")]
    pick.sort(key=lambda b: (b["src"] or "", b["id"], b["j"], b["bar"]))
    random.Random(a.seed).shuffle(pick)
    pick = pick[:a.n]
    os.makedirs(a.out, exist_ok=True)
    model, _ck = HM.load(a.model)
    tiles, listing = [], []
    col = {"note": (0, 160, 0), "note2": (0, 160, 160), "rest": (200, 80, 0), "false": (0, 0, 220),
           "grace": (150, 150, 150)}
    for k, b in enumerate(pick):
        r = rows[(b["src"], b["id"], b["j"])]
        z = np.load(R.strip_file(r["_dir"], r["id"]))
        maps, grey = z[f"m{r['j']}"], z[f"g{r['j']}"]
        objs, cuts = H.propose(maps)
        pr = HM.probs_of(model, maps, grey, objs, cuts)
        ucuts = [int(round(x)) for x, ok, _c in H.bar_decisions(objs, pr) if ok] if pr is not None else cuts
        edges = [0] + ucuts + [maps.shape[2]]
        x0 = max(0, edges[b["bar"]] - 16)
        x1 = min(maps.shape[2], edges[min(b["bar"] + 1, len(edges) - 1)] + 16)
        img = cv2.cvtColor(grey[:, x0:x1], cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        for i, o in enumerate(objs):
            if o["typ"] == H.TYP_BAR or not x0 <= o["x"] < x1 or pr is None:
                continue
            kind = H.KINDS[int(pr["kind"][i][:H.K_BAR].argmax())]
            cv2.circle(img, (int((o["x"] - x0) * 3), int(o["y"] * 3)), 14, col[kind], 2)
        if pr is not None:
            # barline candidates: green = bar boundary, red = not (round-2 models)
            for x, ok, _c in H.bar_decisions(objs, pr):
                if x0 <= x < x1:
                    cv2.line(img, (int((x - x0) * 3), 4), (int((x - x0) * 3), 30), (0, 160, 0) if ok else (0, 0, 220), 3)
        W = max(img.shape[1], 900)
        tile = np.full((img.shape[0] + 66, W, 3), 255, np.uint8)
        tile[:img.shape[0], :img.shape[1]] = img
        txt = [f"{k + 1} {b['src']} {b['id']} j{b['j']} b{b['bar']}  lab: {' '.join(b['lab'])}",
               f"new: {' '.join(b.get('new') or [])}  conf {b.get('conf')}",
               f"m9: {' '.join(b.get('m9') or [])}"]
        for t_, s_ in enumerate(txt):
            cv2.putText(tile, s_[:150], (4, img.shape[0] + 18 + 22 * t_), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1)
        tiles.append(tile)
        listing.append({"n": k + 1, **{x: b.get(x) for x in ("src", "id", "j", "bar", "lab", "new", "m9",
                                                               "conf", "open", "state")}})
    for g in range(0, len(tiles), 5):
        grp = tiles[g:g + 5]
        W = max(t.shape[1] for t in grp)
        grp = [np.pad(t, ((0, 6), (0, W - t.shape[1]), (0, 0)), constant_values=255) for t in grp]
        cv2.imwrite(os.path.join(a.out, f"crops-{g // 5 + 1:02d}.png"), np.concatenate(grp, 0))
    with open(os.path.join(a.out, "list.jsonl"), "w") as f:
        for x in listing:
            f.write(json.dumps(x) + "\n")
    print(len(tiles), "bars")


if __name__ == "__main__":
    sys.exit(main())
