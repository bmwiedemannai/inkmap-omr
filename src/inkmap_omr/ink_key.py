#!/usr/bin/env python3
"""Key signatures printed inside a line, seen in the ink (strand b9wrong, 1 Jan 2027; work/b9wrong/REPORT.md).

All vote readers turn their places into pitches with the key homr gives the line.  Where a new signature stands behind a
double bar inside the line and homr does not take it over, homr and the readers agree on wrong signs, and +keyw / +keyc
look at the line's start only.  The detector (v5 classes) marks signature signs wherever they stand; this module groups
them staff by staff, without homr and without the readers.

  parts(cls, found, sp)     the sharp / flat / natural components of every found staff, left to right
  groups(row)               the signatures among them (place, signs, key)
  page_check(...)           per bar of homr's manifest: must it stay open? (reader_job +keyin)

Deterministic; no model of its own.
"""
import numpy as np

from .ink_clef import in_line, on_staves, plain, staff_y

KINDS = {"s": (23, 29), "f": (24, 30), "n": (25, 31)}      # sharp, flat, natural: signature class, accidental class
BARS = (26, 27, 28)
HEADS = (2, 16)
KEEP = 0.12          # sp²: the smallest component looked at
REACH = 3.4          # sp: a part belongs to the staff whose centre is this near
HIGHEST = 6.0        # sp: the same for a note head


def parts(cls, found, sp):
    """found: reader_data.find_staves -> per staff [[x0, x1, y0, y1 (sp; x from the staff's left end, y from its centre, down),
    kind, share of its pixels that are signature class, area in sp²]], and the barline pieces [[x0, x1, y0, y1, "b", share of
    double or repeat bar, area]] and the note heads (kind "h"), by x"""
    import cv2
    out = [[] for _ in found]
    for kind, ids in [*KINDS.items(), ("b", BARS), ("h", HEADS)]:
        n, lab, st, cen = cv2.connectedComponentsWithStats(np.isin(cls, ids).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            a = st[i][4] / (sp * sp)
            if a < KEEP:
                continue
            x, y = float(cen[i][0]), float(cen[i][1])
            x0, x1, y0, y1 = int(st[i][0]), int(st[i][0] + st[i][2] - 1), int(st[i][1]), int(st[i][1] + st[i][3] - 1)
            box = lab[y0:y1 + 1, x0:x1 + 1] == i
            c = cls[y0:y1 + 1, x0:x1 + 1]
            share = round(float((np.isin(c, ids[1:]) if kind == "b" else c == ids[0])[box].sum()) / int(st[i][4]), 2)
            for k, s in enumerate(found):
                if not s[0] - sp <= x <= s[1] + 2 * sp:
                    continue
                yc = staff_y(s, x)
                if abs(y - yc) <= (HIGHEST if kind == "h" else REACH) * sp if kind != "b" else y0 <= yc + sp and y1 >= yc - sp:
                    out[k].append([round((x0 - s[0]) / sp, 2), round((x1 - s[0]) / sp, 2), round((y0 - yc) / sp, 2),
                                   round((y1 - yc) / sp, 2), kind, share, round(float(a), 2)])
    return [sorted(r) for r in out]


# ---- the signatures ------------------------------------------------------------------------------------------------
GAP = 0.6            # sp: signs of one signature stand this close
BEHIND = 2.0         # sp: a signature inside a line starts this near behind a barline
AHEAD = 5.0          # sp: or ends this near before one (a repeat sign after it), not in the line's first INSIDE spaces
INSIDE = 10.0
CLEAR = 0.6          # sp: and this far before the next note head (an accidental stands at its head)
SHARE = 0.5          # smallest mean share of signature-class pixels
OFF = 0.6            # sp: a sign may stand this far from its place
FLAT_UP = 0.6        # sp: the middle of a flat's box lies above its place
WIDE = {"s": 1.06, "f": 0.92, "n": 0.75}      # sp: a sign's width
SHARPS = "FCGDAEB"
HIGH = {"s": (4, 1, 5, 2, -1, 3, 0), "f": (0, 3, -1, 2, -2, 1, -3)}      # G clef: steps above the middle line
DOWN = {"G2": 0, "F4": 2, "C3": 1, "C4": -1}            # other clefs are not read
# where a clef's signature does not simply follow the G clef's
ALSO = {"C4": {"s": (-2, 2, -1, 3, 0, 4, 1)}}


def sig(key):
    """{step: alteration} of a key (fifths)"""
    k = key or 0
    return {**dict.fromkeys("ABCDEFG", 0), **dict.fromkeys(SHARPS[:max(k, 0)], 1), **dict.fromkeys(SHARPS[::-1][:max(-k, 0)], -1)}


def turns(notes, key, other):
    """does a note take its sign from `key` where `other` gives its step another one?"""
    a, b = sig(key), sig(other)
    return any(not n.get("rest") and n.get("step") in a and int(n.get("alter") or 0) == a[n["step"]] != b[n["step"]] for n in notes)


def count(p):
    """how many signs a part holds: signs that touch are one component"""
    return max(1, int(round((p[1] - p[0]) / WIDE[p[4]])))


def on_place(signs, clef):
    """do the sharps or flats stand where a signature of this clef has them, in its order?"""
    if clef not in DOWN:
        return False
    kind = signs[0][4]
    if sum(map(count, signs)) > 7:
        return False
    for places in ([p - DOWN[clef] for p in HIGH[kind]], ALSO.get(clef, {}).get(kind)):
        if not places:
            continue
        ok, i = True, 0
        for g in signs:
            own = places[i:i + count(g)]
            i += count(g)
            mid = -(min(own) + max(own)) / 4 - (FLAT_UP if kind == "f" else 0)         # the middle of the box around them
            ok = ok and abs((g[2] + g[3]) / 2 - mid) <= OFF
        if ok:
            return True
    return False


def groups(row):
    """row: parts() of a staff.  The next note is the detector's head: homr's notes stand up to some staff spaces beside theirs.
    -> [{"x0", "x1", "signs": [parts]}] behind a barline and clear of the next note, or right before one, left to right"""
    bars, heads, out = [p for p in row if p[4] == "b"], [p[0] for p in row if p[4] == "h"], []
    for p in row:
        if p[4] in "bh":
            continue
        if out and p[0] - out[-1]["x1"] <= GAP:
            out[-1]["signs"].append(p)
            out[-1]["x1"] = max(out[-1]["x1"], p[1])
        else:
            out.append({"x0": p[0], "x1": p[1], "signs": [p]})
    good = []
    for g in out:
        nxt = min((h for h in heads if h > g["x0"]), default=None)
        if any(-0.3 <= g["x0"] - b[1] <= BEHIND or (g["x0"] >= INSIDE and -0.3 <= b[0] - g["x1"] <= AHEAD and (nxt is None or nxt > b[0] - 1)) for b in bars) and (nxt is None or nxt - g["x1"] >= CLEAR) \
                and sum(p[5] for p in g["signs"]) / len(g["signs"]) >= SHARE:
            good.append(g)
    return good


def key_of(signs, clef, before):
    """the key a group gives after the key `before`; None: not read as a signature"""
    new = [p for p in signs if p[4] != "n"]
    if new:
        if len({p[4] for p in new}) > 1 or not on_place(new, clef):
            return None
        n = sum(map(count, new))
        return n if new[0][4] == "s" else -n
    n = sum(map(count, signs))                                     # naturals only: they take signs away
    if not before or n > abs(before):
        return None
    return (abs(before) - n) * (1 if before > 0 else -1)


def check(bars, st, sp, row):
    """one line: {bar id: {"ink": the printed key, "homr": homr's, "x": the signature's place on the page}} of the bars that must
    not be accepted"""
    bs, out = in_line(bars), {}
    if not bs:
        return out
    gs, key, at, used = groups(row), bs[0][2].get("key"), None, 0
    for x0, _x1, b in bs:
        while used < len(gs) and st[0] + gs[used]["x0"] * sp < x0:
            k = key_of(gs[used]["signs"], plain(b.get("clef")), key)
            if k is not None:
                key, at = k, round(st[0] + gs[used]["x0"] * sp, 1)
            used += 1
        if at is not None and (b.get("key") or 0) != key and turns(b["notes"], b.get("key"), key):
            out[b["id"]] = {"ink": key, "homr": b.get("key"), "x": at}
    return out


def page_check(bars, cls, found, sp, rows=None):
    """-> {bar id: None (no doubt) | check's record} for the bars that stand on a found staff; a bar that is not here was not
    looked at"""
    out = {}
    for k, bs in sorted(on_staves(bars, found, sp).items()):
        rows = parts(cls, found, sp) if rows is None else rows
        bad = check(bs, found[k], sp, rows[k])
        out.update({b["id"]: bad.get(b["id"]) for b in bs})
    return out
