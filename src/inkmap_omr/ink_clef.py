#!/usr/bin/env python3
"""Clef changes printed inside a line, seen in the ink (strand clefline, 28 Dec 2026; work/clefline/REPORT.md).

All vote readers turn their positions into pitches with homr's clef.  Where homr misses a clef printed inside a line,
every bar after it is read in the wrong clef by homr and the readers alike, and a wrong bar is accepted.  The
detector (v5 classes) marks clef glyphs by kind (18 G, 19 F, 20 C) wherever they stand; this module reads them off
the page's class map, staff by staff, without homr and without the readers.

  signs(cls, found, sp)   the clef-like groups of every found staff, left to right
  looks(gray, st, sp, cuts)  the places that look like one of the clef cuts of clef_cuts.npz, for signs the detector misses
  page_check(...)         per bar of homr's manifest: must it stay open? (reader_job +clefin)
  name(sign)              G2 / F4 / C1 / C3 / C4 ..., None where the kind or the line is not clear

Deterministic; no model of its own.
"""
import os

import numpy as np

KINDS = {18: "g", 19: "f", 20: "c"}
KEEP = 0.08          # sp²: the smallest clef-class component looked at
GAP = 0.5            # sp: pieces of one sign (a C clef falls into bars and curls, an F clef into body and dots)
REACH = 3.6          # sp: a piece belongs to the staff whose centre is this near
DOTS = 1.2           # sp: a dot this near right of the group counts as an F clef's


def staff_y(st, x):
    return float(np.interp(x, st[2], st[3]))


def signs(cls, found, sp):
    """found: reader_data.find_staves.  -> per staff a list of {"x0","x1","y0","y1" (staff spaces: x from the staff's left end,
    y from the staff's centre, down), "px" (x centre on the page), "g","f","c" (class areas in sp²), "ink" (share of the
    symbol pixels of the box that are clef pixels), "dots" (dot components of the F clef's place)}, by x."""
    import cv2
    mask = np.isin(cls, list(KINDS))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    parts = [[] for _ in found]
    for i in range(1, n):
        if st[i][4] < KEEP * sp * sp:
            continue
        x, y = float(cen[i][0]), float(cen[i][1])
        best = None
        for k, s in enumerate(found):
            if s[0] - 2 * sp <= x <= s[1] + 2 * sp:
                d = abs(staff_y(s, x) - y)
                if d <= REACH * sp and (best is None or d < best[0]):
                    best = (d, k)
        if best is not None:
            parts[best[1]].append(i)
    nd, _l, sd, cd = cv2.connectedComponentsWithStats((cls == 6).astype(np.uint8), connectivity=8)
    dots = [(float(cd[i][0]), float(cd[i][1])) for i in range(1, nd) if 0.02 <= sd[i][4] / (sp * sp) <= 0.5]
    out = []
    for k, ids in enumerate(parts):
        s, groups = found[k], []
        for i in sorted(ids, key=lambda i: (int(st[i][0]), i)):
            x0, x1 = int(st[i][0]), int(st[i][0] + st[i][2] - 1)
            if groups and x0 - groups[-1][1] <= GAP * sp:
                groups[-1][1] = max(groups[-1][1], x1)
                groups[-1][2].append(i)
            else:
                groups.append([x0, x1, [i]])
        row = []
        for x0, x1, m in groups:
            y0 = min(int(st[i][1]) for i in m)
            y1 = max(int(st[i][1] + st[i][3] - 1) for i in m)
            box = cls[y0:y1 + 1, x0:x1 + 1]
            own = np.isin(lab[y0:y1 + 1, x0:x1 + 1], m)
            px = (x0 + x1) / 2
            yc = staff_y(s, px)
            row.append({"x0": round((x0 - s[0]) / sp, 2), "x1": round((x1 - s[0]) / sp, 2),
                        "y0": round((y0 - yc) / sp, 2), "y1": round((y1 - yc) / sp, 2), "px": round(px, 1),
                        **{v: round(float((box[own] == c).sum()) / (sp * sp), 3) for c, v in KINDS.items()},
                        "ink": round(float(own.sum()) / max(1, int((box > 1).sum())), 3),
                        "dots": sum(1 for d in dots if x1 - 0.5 * sp <= d[0] <= x1 + DOTS * sp
                                    and -2.0 * sp <= d[1] - yc <= 0.6 * sp)})
        out.append(row)
    return out


# ---- the second look: clef cuts compared with the grey page ----------------------------------------------------------
# The detector misses a clef that touches heads or a barline, and forms it hardly learned (the old "|3|" C clef, Novello's
# spiral F clef).  CUTS are cuts of such signs, PX px a staff space, staff lines included, each with its clef's place on
# the staff; a C clef is the same cut one line pair up or down.  Only prints that are neither Brahms nor Winterreise.
PX = 8
MARGIN = 0.15        # sp around the sign in a cut
SLACK = 0.3          # sp a cut may stand higher or lower
CUTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clef_cuts.npz")
# the smallest score that counts, by the cut's form (work/clefline, half A of the pages, no Brahms): the old C clef is small
# and like a "3" or an accidental, the modern F and G clefs score .6 on chords, the modern C and the spiral F on nothing else
LEAST = {"C": 0.60, "C old": 0.74, "F": 0.73, "F old": 0.60, "G": 0.67}
SHIFT = {"C1": 3.0, "C3": 1.0, "C4": 0.0}      # sp below the place of C4


def strip(gray, st, sp):
    """the staff straightened, PX px a staff space, 6 spaces above and below its centre, from 1 space before its left end"""
    import cv2
    cx = st[0] + np.arange(int(-sp), int(st[1] - st[0] + 2 * sp))
    r = np.arange(-int(6 * sp), int(6 * sp))
    yc = np.interp(cx, st[2], st[3])
    # only the staff's part of the page: remap takes no picture of 32767 px or more
    x0, x1 = max(0, int(cx[0]) - 2), int(cx[-1]) + 3
    y0, y1 = max(0, int(yc.min() + r[0]) - 2), max(1, int(yc.max() + r[-1]) + 3)
    s = cv2.remap(gray[y0:y1, x0:x1], np.broadcast_to(cx[None] - x0, (len(r), len(cx))).astype(np.float32),
                  (yc[None] + r[:, None] - y0).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return cv2.resize(s, (max(1, int(len(cx) / sp * PX)), 12 * PX), interpolation=cv2.INTER_AREA)


def cut(gray, st, sp, box):
    """a cut for CUTS: box = x0, x1 (from the staff's left end), y0, y1 (from its centre) in sp -> (cut, its top row)"""
    s = strip(gray, st, sp)
    x0, x1 = int((box[0] + 1 - MARGIN) * PX), int((box[1] + 1 + MARGIN) * PX)
    y0, y1 = int((box[2] + 6 - MARGIN) * PX), int((box[3] + 6 + MARGIN) * PX)
    return s[y0:y1, x0:x1].copy(), y0


def load_cuts(path=CUTS):
    """[(clef, cut, top row, form, source)]; a C clef's cut also at the other C lines"""
    z = np.load(path)
    out = []
    for i, (clef, form, src) in enumerate(zip(z["clef"], z["form"], z["src"])):
        c, y0 = z[f"cut{i}"], int(z["top"][i])
        if str(clef)[0] == "C":
            out += [(k, c, y0 + int(round((d - SHIFT[str(clef)]) * PX)), str(form), str(src)) for k, d in SHIFT.items()]
        else:
            out.append((str(clef), c, y0, str(form), str(src)))
    return out


def looks(gray, st, sp, cuts, keep=0.5, skip=None):
    """places on the staff that look like a cut: [[px (page), clef, score, form, source]] by x, the best (over
    LEAST) within 1.2 sp of each other.
    skip: a source (page) whose cuts are not used."""
    import cv2
    s = strip(gray, st, sp)
    slack, peaks = int(round(SLACK * PX)), []
    for clef, c, y0, form, src in cuts:
        if src == skip:
            continue
        lo, hi = max(0, y0 - slack), min(s.shape[0], y0 + c.shape[0] + slack)
        if hi - lo < c.shape[0] or s.shape[1] < c.shape[1]:
            continue
        m = cv2.matchTemplate(s[lo:hi], c, cv2.TM_CCOEFF_NORMED).max(0)
        for x in np.flatnonzero(m >= keep):
            if m[x] >= m[max(0, x - PX):x + PX + 1].max():
                v = round(float(m[x]), 3)
                peaks.append((round(LEAST[form] - v, 3), round(st[0] + ((x + c.shape[1] / 2) / PX - 1) * sp, 1), clef, v, form, src))
    out = []
    for _d, x, clef, v, form, src in sorted(peaks):
        if all(abs(x - o[0]) > 1.2 * sp for o in out):
            out.append([x, clef, v, form, src])
    return sorted(out)


# ---- the witness ---------------------------------------------------------------------------------------------------
BOTTOM = {"G2": 30, "F4": 18, "C1": 28, "C2": 26, "C3": 24, "C4": 22, "C5": 20, "F3": 20}   # diatonic step of the bottom line
START = 6.0          # sp: the first sign this near to the staff's left end is the line's first clef (checked at the line start, +clefw)
FIRST = 4.0          # sp: ... and up to here whatever clef it is
NEXT = 2.5           # sp: a second sign at least this far from it is a change printed at once
# a printed clef's size by kind: smallest area (sp²), smallest / largest height, smallest width (a change is printed at about 2/3)
SIZE = {"g": (2.0, 3.6, 8.0, 1.4), "f": (1.2, 1.8, 4.4, 1.4), "c": (2.8, 2.6, 5.2, 1.4)}
INK = 0.6            # smallest share of the box's symbol pixels that are clef pixels
MIN_NOTES = 1        # notes needed to say the clef homr's pitches stand on from their places


def kind(s):
    return max("gfc", key=lambda c: (s[c], c))


def strong(s):
    """is the group a clef by its size?"""
    k = kind(s)
    a, h0, h1, w = SIZE[k]
    return s[k] >= a and h0 <= s["y1"] - s["y0"] <= h1 and s["x1"] - s["x0"] >= w and s["ink"] >= INK


def name(s):
    """the clef of a sign: G2, F4 or F3, C1 ... C5"""
    k, mid = kind(s), (s["y0"] + s["y1"]) / 2
    if k == "g":
        return "G2"
    if k == "f":
        return "F4" if mid < 0.4 else "F3"
    line = int(round(3 - mid))
    return f"C{min(5, max(1, line))}"


def conf(s):
    """how sure the group is a clef of its kind: the kind's share of the clef pixels times the ink share"""
    t = s["g"] + s["f"] + s["c"]
    return round(s[kind(s)] / t * s["ink"], 3) if t else 0.0


def places(row, st, sp, seen=(), first=None):
    """the clef signs of a staff inside the line, by x: [(px, clef, conf, "detector" | "look")], without the line's first clef.
    row: signs() of the staff, seen: looks() of the staff, first: homr's clef of the line's first bar
    (another clef a little further in is a change printed at once where the line's own clef was not seen)"""
    s = [((x["x0"] + x["x1"]) / 2, x["px"], name(x), conf(x), "detector") for x in row if strong(x)]
    for x, clef, v, form, _src in seen:
        at = (x - st[0]) / sp
        if v >= LEAST[form] and all(abs(at - q[0]) > 2.0 for q in s):
            s.append((at, x, clef, v, "look"))
    s.sort()
    if s and s[0][0] < (START if first is None or s[0][2] == first else FIRST):
        s = [q for q in s[1:] if q[0] - s[0][0] >= NEXT]
    return [q[1:] for q in s]


def plain(c):
    """homr's clef without its octave mark (G2-8 = G2), None where unknown"""
    c = (c or "").split("-")[0]
    return c if c in BOTTOM else None


def bottom(c):
    """the bottom-line step of homr's clef as its notes are written: sounding, so with the octave mark (G2-8 = 23)"""
    base, _, mark = (c or "").replace("+", "-").partition("-")
    if base not in BOTTOM:
        return None
    return BOTTOM[base] + (1 if "+" in c else -1) * {"": 0, "8": 7, "15": 14}.get(mark, 0)


def stands_on(notes, st, sp):
    """the bottom-line step homr's pitches stand on by their places on the staff (median over the notes), None with too few"""
    v = [n["octave"] * 7 + "CDEFGAB".index(n["step"]) - (4 - 2 * (float(n["y"]) - staff_y(st, float(n["x"]))) / sp)
         for n in notes if not n.get("rest") and n.get("x") is not None and n.get("y") is not None and n.get("step")]
    return float(np.median(v)) if len(v) >= MIN_NOTES else None


def fits(notes, st, sp, clef, other):
    """do homr's pitches stand on `clef` rather than on `other`, homr's clef with its octave mark, by the notes' places?
    (None: cannot say)"""
    b = stands_on(notes, st, sp)
    if b is None or clef not in BOTTOM:
        return None
    d, o = abs(b - BOTTOM[clef]), bottom(other)
    return d <= 1.0 and (o is None or d < abs(b - o))


def in_line(bars):
    """the bars that have notes, in their order on the staff: [(first x, last x, bar)]; a bar of rests has no pitch to get wrong"""
    bs = []
    for b in bars:
        xs = [float(n["x"]) for n in b.get("notes", []) if n.get("x") is not None]
        if xs and any(not n.get("rest") for n in b["notes"]):
            bs.append((min(xs), max(xs), b))
    return sorted(bs, key=lambda t: (t[0] + t[1], t[2]["id"]))


def check(bars, st, sp, row, seen=(), resume=False, only=True):
    """One line.  bars: homr's bars on the found staff `st` ({"id", "clef", "notes"} of the manifest), row: signs(), seen: looks() of the staff.
    -> ({bar id: {"why", "ink", "homr", "x", "conf"}}: the bars that must not be accepted, [events]).
    why: missed    the ink shows a clef homr's bars after it do not stand in (from the sign's bar on)
         only_homr homr changes the clef where the ink shows none (from that bar on)
         last      a sign inside the last bar with notes after it, homr's clef there not known (that bar only)
    A sign inside a bar opens only that bar where homr's next bar has the sign's clef.  Known limit: of two signs inside
    one bar only the notes after the last are looked at.
    From the first such place to the end of the line; resume: only up to the bar where a new sign, or a new clef of
    homr's, brings the two together again; only: False = no only_homr, a change only homr has is believed."""
    bs = in_line(bars)
    if not bs or plain(bs[0][2].get("clef")) is None:
        return {}, []
    sg = places(row, st, sp, seen, plain(bs[0][2].get("clef")))
    out, events, doubt = {}, [], None
    ink, c_ink, by = plain(bs[0][2].get("clef")), None, None
    homr_before = ink
    used = 0
    for i, (x0, x1, b) in enumerate(bs):
        homr = plain(b.get("clef"))
        new = None
        while used < len(sg) and sg[used][0] < x0:          # signs before this bar's first note
            new = sg[used]
            ink, c_ink, by = new[1:]
            used += 1
        if i == 0 and new is not None:                      # a second clef before the first note: homr's bar has it or not
            homr_before = None
        agree = homr == ink or fits(b.get("notes", []), st, sp, ink, b.get("clef")) is True
        if agree:
            if doubt is not None and resume and (new is not None or homr != homr_before):
                doubt = None
        elif doubt is None:
            if new is not None or homr == homr_before:
                doubt = {"why": "missed", "ink": ink, "homr": homr, "x": round(new[0], 1) if new else None, "conf": c_ink, "by": by}
            elif not only:                                  # homr's change is believed
                ink, c_ink, by = homr, None, None
            else:
                doubt = {"why": "only_homr", "ink": ink, "homr": homr, "x": None, "conf": c_ink, "by": by}
            if doubt is not None:
                events.append(dict(doubt, bar=b["id"]))
        homr_before = homr
        if doubt is not None:
            out[b["id"]] = doubt
        here = []
        while used < len(sg) and sg[used][0] <= x1:         # signs between this bar's notes
            here.append(sg[used])
            used += 1
        if not here:
            continue
        ink, c_ink, by = here[-1][1:]
        nxt = plain(bs[i + 1][2].get("clef")) if i + 1 < len(bs) else None
        if doubt is not None:
            if resume and nxt == ink:                       # the way back is printed inside this bar: it stays open, the next is right
                doubt = None
            continue
        after = [n for n in b["notes"] if n.get("x") is not None and float(n["x"]) > here[-1][0]]
        ok = fits(after, st, sp, ink, b.get("clef"))
        if ink == homr or ok is True or (nxt == ink and ok is None) or all(n.get("rest") for n in after):
            continue
        d = {"why": "missed" if nxt is not None else "last", "ink": ink, "homr": homr, "x": round(here[-1][0], 1), "conf": c_ink, "by": by}
        events.append(dict(d, bar=b["id"]))
        if nxt not in (None, ink) and fits(bs[i + 1][2].get("notes", []), st, sp, ink, bs[i + 1][2].get("clef")) is not True:
            doubt = d
        out[b["id"]] = d
    return out, events


def on_staves(bars, found, sp):
    """homr's bars -> {index of found: [bar]}: the staff nearest to the median of the bar's notes, within 6 sp; of a staff
    that got the bars of two parts only the part with most bars that have notes"""
    out = {}
    for b in bars:
        notes = [n for n in b.get("notes", []) if n.get("x") is not None and n.get("y") is not None]
        notes = [n for n in notes if not n.get("rest")] or notes
        if not notes or not found:
            continue
        x, y = (float(np.median([float(n[k]) for n in notes])) for k in "xy")
        d = [abs(staff_y(s, x) - y) if s[0] - 2 * sp <= x <= s[1] + 2 * sp else 1e9 for s in found]
        k = int(np.argmin(d))
        if d[k] <= 6 * sp:
            out.setdefault(k, []).append(b)
    for k, bs in out.items():
        count = {}
        for b in bs:
            line = b["id"].rsplit("/", 1)[0]
            count[line] = count.get(line, 0) + any(not n.get("rest") for n in b["notes"])
        best = max(count, key=lambda q: count[q])
        out[k] = [b for b in bs if b["id"].rsplit("/", 1)[0] == best]
    return out


def page_check(bars, gray, cls, found, sp, cuts=None, resume=True, only=False):
    """-> {bar id: None (no doubt) | check's record} for the bars that stand on a found staff; a bar that is not here was
    not looked at"""
    cuts = load_cuts() if cuts is None else cuts
    out, row = {}, None
    for k, bs in sorted(on_staves(bars, found, sp).items()):
        line = in_line(bs)
        if (line and plain(line[0][2].get("clef")) is None) or found[k][1] - found[k][0] > 32000:
            continue                                        # a clef check() does not know, or a staff too wide for strip()
        row = signs(cls, found, sp) if row is None else row
        bad, _events = check(bs, found[k], sp, row[k], looks(gray, found[k], sp, cuts), resume, only)
        out.update({b["id"]: bad.get(b["id"]) for b in bs})
    return out
