#!/usr/bin/env python3
"""Print-aware rules on real reader labels (relabel round r5, 20 Dec 2026).

The real label builders (reader_orchlabels, reader_real labels, reader_n9 labels and the Haydn
scripts built on reader_n9) force a bar's notes to a text and leave what the text does not say
(ties over the barline, the printed accidentals, the split and order of rests, fermatas, how a
note is split into printed heads) to the label model.  The training-label check of 20 Dec 2026
(work/readerx/trainlabels) found about 5.3 % of M9's trained bars wrong, most of them there.
These rules correct a decoded label row with evidence the label model did not use: the checked
BWV 248 text's tie flags and the detector maps of the staff's own strip.  Every rule is off
unless asked for; a row without rules is returned unchanged.

  tie_text     the text's tie on a bar's notes (graph_labels.text_ties, inkmap-graph 1b72ecf; the
               text bar is the measure whose notes, tied ones joined or not, equal the row's
               truth).  A "direct" print (the NBA, the source of the text; a clone, whose ties
               are the print's own) takes the text's tie as it is.  Any other print (BGA, vocal
               scores, parts) keeps a text tie only where the detector shows an arc next to the
               note: over the barline for the bar's last note, between the two heads inside the
               bar; otherwise the bar is left unknown (not trained).  A label tie the text does
               not have: dropped in a direct print when no arc is seen; kept where an arc is seen
               in another print; else the bar is unknown.  Calibration (M9's sets): the arc is
               found at 916 of 917 NBA text ties the label lacked and at 4 of 1,599 untied
               same-pitch bar ends.
  tie_acc      the sign on the first note of a bar that continues a tie from the bar before is
               dropped where the detector shows no accidental left of that head (the NBA never
               repeats it: 11 + 12 checked bars; the Sibley vocal score sometimes does), and in a
               direct print also where the bar's heads cannot be matched; a later note of the bar
               on the same staff position gets the sign, so every pitch stays.
  acc_print    a sign the key and the bar already give (a courtesy sign) is dropped where the
               detector shows no accidental left of its head (heads matched to the label one by
               one).  The detector shows 98 % of the signs the pitch needs (NBA 6,282 of 6,400;
               most misses are the tie-carried signs above) and 96 % of the label's redundant
               ones.
  pickup_rest  the movement's first bar, labelled as the metre's whole-bar rest, gets a rest
               of the pickup's length when the text's first measure (its longest part that holds
               a note) is shorter than the metre.
  rest_form    the rests of a bar as printed: the detector's rest glyphs (count; kind: block =
               whole / half rest, "e" = 8th rest, "q" = quarter, 16th and shorter; dots) in the
               bar, the kind of each value measured per print (REST_KINDS).  A label whose rests
               do not fit them is rewritten when exactly one split of the same total fits; a
               garbled label (3+ rests in a row, a dotted rest shorter than an 8th, a 32nd/64th
               rest next to a rest) or a label with another number of pieces is left unknown
               when no single split fits; same number of pieces, no fit: the detector's kind is
               taken for noise, the label stays.
  rest_ferm    a bar that is one rest with one fermata arc right over the rest glyph gets "^"
               after the rest (a looser test, ink_fermata's arc anywhere in the bar, caught beams
               and brackets of other staves in the NBA).
  ferm_print   a fermata of a print that may differ from the text is kept only where the
               detector shows a fermata arc in its bar (ink_fermata; 99 % of the NBA's text
               fermatas show one); else it is dropped (the Breitkopf parts' "8......" octave lines
               and the text's chorale fermatas in parts and vocal scores).
  heads_print  a print that may differ from the text: fewer heads on and near the staff than the
               label has (wide zone, 6.5 spaces) -> unknown (the NBA never shows fewer heads than
               its labels); exactly one head more, one tie arc (detector tie share >= 0.5) inside
               the bar from a head to the next on the same position: that label note becomes two
               tied heads (dotted value: the plain value and the dot's length; quarter, 8th,
               16th: two halves).  Other head counts: the label stays.
  reg_rest     a bar labelled as one rest in which the detector shows 2+ note heads on the
               staff (within two ledger lines) is left unknown (a part or bar mapped to the
               wrong staff).

Bars are placed on the strip by the detector's barlines (Evidence.cuts): only where their number
fits the label's bars and the bars' head counts mostly fit the label (else the row's rules that
need bar evidence do nothing, and a text tie of another print leaves its bar unknown).

A changed or unknown bar records its rule, a confidence and the reason in the bar's "r5" list
(rule, conf, why, was = the bar's tokens before; unknown: true).  An unknown bar keeps its tokens
and gets forced False, so reader_real.bar_weight leaves it out.  apply_overrides then puts the
checked corrections of trainlabels on top (stale rule).  Deterministic: no randomness, fixed
thresholds, rows in their input order.

Round r6 (23 Dec 2026), both off unless asked for:
  --checked-wins  a checked override line decides its bar also where a rule has changed the bar
                  since (r5 left such lines out as stale: 3 checked bars stayed wrong, each with a
                  sign the print lacks next to a tie the rules had added).  The line still has to
                  fit the bar's label before the rules.
  --screen FILE   lines {set, src, id, j, bar, label, readers, why}: a trained bar whose label
                  two readers of different kinds read otherwise, both alike (work/round4/
                  labels-r6/screen.py).  The bar is left unknown (rule "screen") where its label
                  still equals the line's and no checked override line covers it: the print is
                  not viewed, so the label is not replaced.

CLI (inkmap reader-relabel): --labels DIR --out DIR --rules all [--bwv-text D | --clone-text D]
[--overrides overrides-train.jsonl --set NAME [--checked-wins]] [--screen FILE]; without --rules,
--overrides and --screen the label files are copied byte for byte.  reader_orchlabels and reader_n9 take --r5-rules / --r5-text
(--r5-clone-text) and apply the same rules to each row they write.
"""
import json
import os
from fractions import Fraction

import numpy as np

from . import reader_tokens as T

RULES = ("tie_text", "tie_acc", "acc_print", "pickup_rest", "rest_form", "rest_ferm", "ferm_print",
         "heads_print", "reg_rest")

# detector classes (detector_train.PIX_CLASSES_V5)
HEAD_CLS = (2, 16)
REST_CLS = 5
DOT_CLS = 6
SCRIPT_CLS = 7
SLUR_CLS, TIE_CLS = 12, 15
BARLINES = (26, 27, 28)
SURE = 128

# confidences (Wilson lower bounds of the checks behind each rule, rounded)
CONF = {"tie_text_direct": 0.85, "tie_text_arc": 0.9, "tie_drop_direct": 0.75,
        "tie_acc": 0.85, "pickup_rest": 0.85, "pickup_rest_split": 0.7, "rest_form": 0.8,
        "rest_ferm": 0.8, "ferm_print": 0.8, "heads_split": 0.7, "acc_print": 0.8}


# ------------------------------------------------------------------ the BWV 248 text

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def name_midi(n):
    """"F#3" -> 54 (print_register.name_midi)."""
    import re
    m = re.fullmatch(r"([A-G])(#{1,2}|b{1,2}|-{1,2})?(-?\d+)", n)
    if not m:
        return None
    acc = m[2] or ""
    return 12 * (int(m[3]) + 1) + STEP[m[1]] + acc.count("#") - acc.count("b") - acc.count("-")


def truth_key(t):
    """a label row's truth string -> sorted ((onset, midi, quarters), ...) of its pitched notes,
    or None.  Two formats: note names "r/3 G3/1/2 F#3/1/2" (reader_real, reader_orchlabels; ties
    joined) and "onset:midi/quarters ..." (reader_n9)."""
    if t is None or t == "R":
        return None
    toks = t.split()
    if not toks:
        return None
    out = []
    if ":" in toks[0]:
        for tok in toks:
            o, md = tok.split(":", 1)
            m, d = md.split("/", 1)
            if m.lstrip("-").isdigit():
                out.append((Fraction(o), int(m), Fraction(d)))
        return tuple(sorted(out)) or None
    on = Fraction(0)
    for tok in toks:
        if "/" not in tok:
            return None
        name, du = tok.split("/", 1)
        du = Fraction(du)
        if name not in ("r", "R"):
            m = name_midi(name)
            if m is None:
                return None
            out.append((on, m, du))
        on += du
    return tuple(sorted(out)) or None


def merged_key(bar):
    """raw text bar [(onset, midi or None, quarters, tie)] -> sorted ((onset, midi, quarters), ...)
    with same-pitch tied notes that touch joined (print_register.merge_ties)."""
    out, open_ = [], {}
    for o, m, d, tie in sorted(x for x in bar if x[1] is not None):
        i = open_.pop(m, None)
        if i is not None and out[i][0] + out[i][2] == o:
            out[i] = (out[i][0], m, out[i][2] + d)
            if tie:
                open_[m] = i
            continue
        out.append((o, m, d))
        if tie:
            open_[m] = len(out) - 1
    return tuple(sorted(out))


def plain_key(bar):
    """raw text bar -> sorted ((onset, midi, quarters), ...) of its notes, ties not joined (the
    orchestra truth keeps tied notes of one pitch inside a bar apart)."""
    return tuple(sorted((o, m, d) for o, m, d, _t in bar if m is not None))


class BwvText:
    """The checked BWV 248 text with its tie flags (graph_labels.BwvText, inkmap-graph 1b72ecf):
    DIR/<mvt:02d>/voices/<part>.json (measures of [onset, midi, quarters, tie]) and
    DIR/<mvt:02d>/orch/orch.json (per measure and part the layers of [onset, [pitch names],
    quarters, tie]), with the ties of orch/marks.json and ties.txt (bwv_text, 21 Dec 2026).  bar(mvt, part, n, truth) -> the raw text bar a label bar was built from:
    the measure near n - 1 (+-3: the measure lists hold bars the registration deletes) whose
    joined notes equal the row's truth; None when none does."""

    def __init__(self, d):
        self.d, self.cache = d, {}

    def bars(self, mvt, part):
        """the part's measures with the printed score's ties (bwv_text.text_bars: orch.json, the marks
        layer's "tie" / "tie>", ties.txt)."""
        k = (mvt, part)
        if k not in self.cache:
            from .bwv_text import text_bars
            self.cache[k] = text_bars(self.d, mvt, part)
        return self.cache[k]

    def bar(self, mvt, part, n, truth=None):
        b = self.bars(mvt, part)
        if b is None or n is None:
            return None
        want = truth_key(truth)
        if want is None:
            return None
        for off in (0, -1, 1, -2, 2, -3, 3):
            i = n - 1 + off
            if 0 <= i < len(b) and want in (merged_key(b[i]), plain_key(b[i])):
                return b[i]
        return None

    def first_fill(self, mvt):
        """the length in quarters of the movement's first measure: the longest of its parts'
        first measures that hold a note (a resting part's measure says nothing about the
        length; reader_orchlabels.pickup_lengths), or None."""
        best = None
        d = os.path.join(self.d, f"{mvt:02d}", "voices")
        names = sorted(os.listdir(d)) if os.path.isdir(d) else []
        for f in names:
            if f.endswith(".json"):
                ms = json.load(open(os.path.join(d, f)))["measures"]
                if ms and ms[0] and any(e[1] is not None for e in ms[0]):
                    q = max(Fraction(e[0]) + Fraction(e[2]) for e in ms[0])
                    best = q if best is None else max(best, q)
        of = os.path.join(self.d, f"{mvt:02d}", "orch", "orch.json")
        if os.path.exists(of):
            ms = json.load(open(of))["measures"]
            if ms:
                for layers in ms[0].values():
                    for layer in layers:
                        if layer and any(e[1] for e in layer):
                            q = max(Fraction(e[0]) + Fraction(e[2]) for e in layer)
                            best = q if best is None else max(best, q)
        return best


class CloneText:
    """The clone pages' own transcription (work/clone/out-real: staves.jsonl + voices/<page>.json,
    per "<staff>@<system>" the measures [onset, midi, quarters, tie, ...]) in BwvText's interface:
    the clone describes the print itself, so its ties are the print's."""

    def __init__(self, d):
        self.sys = {}
        for line in open(os.path.join(d, "staves.jsonl")):
            r = json.loads(line)
            self.sys[(r["mvt"], r["part"])] = (r["page"], r["k"], r["first"])
        self.d, self.cache = d, {}

    def bars(self, mvt, part):
        k = self.sys.get((mvt, part))
        if k is None:
            return None
        page, sysk, first = k
        if page not in self.cache:
            f = os.path.join(self.d, "voices", page + ".json")
            self.cache[page] = json.load(open(f)) if os.path.exists(f) else {}
        v = self.cache[page].get(f"{part.split('@')[0]}@{sysk}")
        if v is None:
            return None
        ms = [[(Fraction(e[0]), e[1], Fraction(e[2]), bool(e[3])) for e in m] if m else []
              for m in v["measures"]]
        return [[]] * (first - 1) + ms          # bar n is measures[n - 1]

    def bar(self, mvt, part, n, truth=None):
        b = self.bars(mvt, part)
        if b is None or n is None or not 1 <= n <= len(b):
            return None
        want = truth_key(truth)
        if want is None or want not in (merged_key(b[n - 1]), plain_key(b[n - 1])):
            return None
        return b[n - 1]

    def first_fill(self, mvt):
        return None


def text_ties(events, tbar):
    """{event index: tied} of a label bar's single-head notes from the text bar
    (graph_labels.text_ties): the text note sounding at the event's onset: tied when it lasts
    beyond the event (a printed piece of one text note) or ends with it and is tied to the next
    note; events the text does not settle (no single note there, chords) are left out; {} when
    the bar's length differs from the text bar's."""
    if tbar is None:
        return {}
    notes = [n for n in tbar if n[1] is not None]
    on, out = Fraction(0), {}
    for k, e in enumerate(events):
        d = T.quarters(e["value"], e.get("dots", 0), e.get("tup", 0))
        if e["kind"] == "note" and len(e.get("heads") or []) == 1:
            here = [n for n in notes if n[0] <= on < n[0] + n[2]]
            if len(here) == 1:
                o_n, _p, d_n, tie = here[0]
                end, ev_end = o_n + d_n, on + d
                if end > ev_end:
                    out[k] = True
                elif end == ev_end:
                    out[k] = tie
        on += d
    fill = max((n[0] + n[2] for n in tbar), default=None)
    if fill is not None and on != fill:
        return {}
    return out


# ------------------------------------------------------------------ detector evidence

def _boxes(mask, merge=None):
    """[(x0, y0, x1, y1, area)] (x1, y1 exclusive) of the mask's 8-connected components, sorted;
    merge = (gx, gy) in pixels: components whose boxes come within gx horizontally and gy
    vertically are one glyph (the detector cuts an 8th rest into its blob and its stroke)."""
    import cv2
    n, _lab, st, _c = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = sorted([int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2]),
                    int(st[i, 1] + st[i, 3]), int(st[i, 4])] for i in range(1, n))
    if not merge:
        return [tuple(b) for b in boxes]
    gx, gy = merge
    out = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if max(a[0], b[0]) - min(a[2], b[2]) <= gx and max(a[1], b[1]) - min(a[3], b[3]) <= gy:
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4] + b[4]]
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return sorted(tuple(b) for b in out)


class Evidence:
    """What the detector maps of one reader strip show (128 px high, staff centre at mid height,
    8 px per staff space; maps uint8 (C, H, W) with the v5 classes)."""

    def __init__(self, maps):
        self.h, self.w = maps.shape[1], maps.shape[2]
        self.sp = self.h / 16
        self.c = self.h / 2
        self.cls = maps.argmax(0)
        self.sure = maps.max(0) >= SURE
        from .reader_unexplained import bar_edges
        self.edges = list(bar_edges(self.cls, self.sp))
        self._heads = self._rests = self._arcs = self._blobs = self._dots = None
        self._blob_cy = {}

    def cuts(self, n_bars):
        """x of the bar boundaries [0, ..., width] for a staff of n_bars bars, or None when the
        detector's barlines do not fit (as ink_heads.head_counts)."""
        sp, e = self.sp, self.edges
        if len(e) == n_bars and e and self.w - e[-1] <= 5 * sp:
            cuts = [0] + e
        elif len(e) == n_bars - 1 and (not e or self.w - e[-1] >= 4 * sp):
            cuts = [0] + e + [self.w]          # no final barline (the staff runs on)
        else:
            return None
        if any(b - a < 2 * sp for a, b in zip(cuts[1:], cuts[2:])):
            return None
        return cuts

    def y_of(self, pos):
        """strip y of a staff position (p0 bottom line, p4 middle line, p8 top line)."""
        return self.c - (pos - 4) * self.sp / 2

    def heads(self, wide=False):
        """[(x centre, y centre, count)] of the note heads on the staff (classes 2 + 16, sure, at
        least 0.3 sp^2, centre within 4.6 spaces of the staff centre: up to two ledger lines; the
        neighbouring staves' notes reach into the strip beyond that; wide: within 6.5 spaces,
        three ledger lines and some of the neighbours' notes);
        a component wider than 1.3 spaces counts as round(width / 1.3) heads."""
        if wide:
            return self._heads_wide
        if self._heads is None:
            sp = self.sp
            out = []
            for x0, y0, x1, y1, a in _boxes(np.isin(self.cls, HEAD_CLS) & self.sure):
                if a < 0.3 * sp * sp:
                    continue
                cy = (y0 + y1) / 2
                if abs(cy - self.c) > 6.5 * sp:
                    continue
                out.append(((x0 + x1) / 2, cy, max(1, round((x1 - x0) / (1.3 * sp)))))
            self._heads_wide = out
            self._heads = [h for h in out if abs(h[1] - self.c) <= 4.6 * sp]
        return self._heads

    def rests(self):
        """[(x0, x1, w sp, h sp, cy sp from centre, kind, dotted)] of the rest glyphs on the staff:
        class 5 components (sure, at least 0.12 sp^2, centre within 2.6 spaces of the centre) merged
        when they come within 0.3 spaces horizontally and 0.5 vertically; kind "block" (a whole or
        half rest: at most 0.95 spaces high), "e" (an 8th rest, 1.2-2.45 high), "q" (a quarter,
        16th or shorter rest, 2.45-4.2 high), "x" (anything else); dotted: a dot (class 6)
        right of the glyph within 1.2 spaces, between 1.5 spaces above and below its centre."""
        if self._rests is None:
            sp = self.sp
            out = []
            dots = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1, a in
                    _boxes((self.cls == DOT_CLS) & self.sure) if a >= 0.04 * sp * sp]
            g = 0.3 * sp
            for x0, y0, x1, y1, a in _boxes((self.cls == REST_CLS) & self.sure, merge=(g, 0.5 * sp)):
                if a < 0.12 * sp * sp:
                    continue
                cy = (y0 + y1) / 2
                if abs(cy - self.c) > 2.6 * sp:
                    continue                   # rests sit on the staff; figures above it do not count
                w, h = (x1 - x0) / sp, (y1 - y0) / sp
                kind = "block" if h <= 0.95 else ("e" if 1.2 <= h <= 2.45 else
                                                  ("q" if 2.45 < h <= 4.2 else "x"))
                dotted = any(x1 - 0.2 * sp <= dx <= x1 + 1.2 * sp and abs(dy - cy) <= 1.5 * sp
                             for dx, dy in dots)
                out.append((x0, x1, round(w, 2), round(h, 2), round((cy - self.c) / sp, 2), kind, dotted))
            self._rests = out
        return self._rests

    def arcs(self):
        """[(x0, y0, x1, y1, tie share)] of the tie / slur arcs (classes 15 + 12, sure), the mask
        closed horizontally over 1 space so that a barline crossing an arc does not cut it."""
        if self._arcs is None:
            import cv2
            sp = self.sp
            m = (np.isin(self.cls, (SLUR_CLS, TIE_CLS)) & self.sure).astype(np.uint8)
            k = np.ones((1, int(sp) + 1), np.uint8)
            mc = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
            tie = (self.cls == TIE_CLS) & self.sure
            n, lab, st, _c = cv2.connectedComponentsWithStats(mc, connectivity=8)
            out = []
            for i in range(1, n):
                x0, y0, w, h, a = (int(v) for v in st[i])
                if w < 0.8 * sp or a < 0.2 * sp * sp:
                    continue
                sel = lab == i
                tot = int((sel & (m > 0)).sum())
                share = float((sel & tie).sum()) / tot if tot else 0.0
                out.append((x0, y0, x0 + w, y0 + h, round(share, 3)))
            self._arcs = sorted(out)
        return self._arcs

    def arc_over(self, x, pos, last=False):
        """Is there an arc over the barline at x next to a head at staff position pos?  An arc
        that starts left of x (by 0.3 spaces) and ends right of it (by 0.3 spaces; the staff's
        last bar: or reaches within 2 spaces of the strip's end), its vertical extent within 3
        spaces of the head."""
        sp, y = self.sp, self.y_of(pos)
        for x0, y0, x1, y1, _s in self.arcs():
            if x0 < x - 0.3 * sp and (x1 > x + 0.3 * sp or (last and x1 >= self.w - 2 * sp)) \
                    and y0 - 3 * sp <= y <= y1 + 3 * sp:
                return True
        return False

    def arcs_inside(self, x0, x1):
        """arcs lying inside the bar [x0, x1) (both ends inside, by 0.3 spaces)."""
        sp = self.sp
        return [a for a in self.arcs() if a[0] >= x0 + 0.3 * sp and a[2] <= x1 - 0.3 * sp]

    def ferm_blobs(self):
        if self._blobs is None:
            self._blobs = script_blobs_from(self)
        return self._blobs

    def fermata(self, x0, x1):
        """the fermata evidence of the bar [x0, x1]: "arc" (a fermata arc, ink_fermata's test),
        "ink" (script ink there, no arc) or "none"."""
        from .ink_fermata import ARC_W, ARC_RATIO
        inb = [b for b in self.ferm_blobs() if x0 <= b[0] <= x1]
        if any(w >= ARC_W and w >= ARC_RATIO * h for _x, w, h in inb):
            return "arc"
        return "ink" if inb else "none"

    def fermata_over_rest(self, x0, x1):
        """a fermata arc right over (or under) the bar's one rest glyph: the bar holds exactly one
        rest glyph and one script blob of fermata shape (ink_fermata's test, at most 3 spaces
        wide), its centre within 1.5 spaces of the glyph's in x and 2.5-4.5 spaces from the staff
        centre in y, and no other script blob in the bar."""
        from .ink_fermata import ARC_W, ARC_RATIO
        gl = self.rests_in(x0, x1)
        inb = [b for b in self.ferm_blobs() if x0 <= b[0] <= x1]
        if len(gl) != 1 or len(inb) != 1:
            return False
        x, w, h = inb[0]
        if not (w >= ARC_W and w >= ARC_RATIO * h and w <= 3.0):
            return False
        gx = (gl[0][0] + gl[0][1]) / 2
        return abs(x - gx) <= 1.5 * self.sp and 2.5 <= abs(self.ferm_cy(inb[0])) <= 4.5

    def ferm_cy(self, blob):
        return self._blob_cy.get(blob, 0.0)

    def acc_left(self, x, pos):
        """the printed accidental left of a head at strip x and staff position pos: the kind
        ("#", "b", "n", "other") of the in-measure accidental pixels (classes 29-31, 4; sure) in
        the box 0.4-2.6 spaces left of the head's centre and 1.6 spaces above and below it (at
        least 0.25 sp^2), or None."""
        sp, y = self.sp, self.y_of(pos)
        x0, x1 = int(max(0, x - 2.6 * sp)), int(max(0, x - 0.4 * sp))
        y0, y1 = int(max(0, y - 1.6 * sp)), int(min(self.h, y + 1.6 * sp))
        if x1 <= x0 or y1 <= y0:
            return None
        c = self.cls[y0:y1, x0:x1][self.sure[y0:y1, x0:x1]]
        # the key-signature kinds (23-25) count too: a courtesy sign right after the barline is
        # sometimes classed as one
        n = {k: int(np.isin(c, v).sum()) for k, v in (("#", (29, 23)), ("b", (30, 24)), ("n", (31, 25)),
                                                       ("other", (4,)))}
        k = max(n, key=lambda q: (n[q], q))
        return k if n[k] >= 0.25 * sp * sp else None

    def heads_in(self, x0, x1, wide=False):
        self.heads()
        return sum(k for x, _y, k in self.heads(wide) if x0 <= x < x1)

    def rests_in(self, x0, x1):
        return [r for r in self.rests() if x0 <= (r[0] + r[1]) / 2 < x1]


def script_blobs_from(ev):
    """ink_fermata.script_blobs on an Evidence's class map (same zone and size rules)."""
    import cv2
    from .ink_fermata import SCRIPT, SURE as FS, MIN_AREA, ZONE
    sp, h = ev.sp, ev.h
    n, _, st, _ = cv2.connectedComponentsWithStats(((ev.cls == SCRIPT) & ev.sure).astype(np.uint8),
                                                   connectivity=8)
    assert FS == SURE
    out = []
    ev._blob_cy = {}
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if a < MIN_AREA * sp * sp:
            continue
        cy = (y + hh / 2 - h / 2) / sp
        if not ZONE[0] <= abs(cy) <= ZONE[1]:
            continue
        b = (x + w / 2, w / sp, hh / sp)
        ev._blob_cy[b] = cy
        out.append(b)
    return out


# ------------------------------------------------------------------ bar tokens

MARKISH = ("a:", "dyn:")


def events_of(toks):
    """one bar's tokens (ending with "|") -> its events (reader_tokens.parse) with the token
    ranges "s" (first token: voice, accidental or head; graces before it), "ce" (after the value,
    dots and triplet mark) and "e" (after the event's ~ ^ a:* dyn:*); None when the bar does not
    parse into one bar."""
    bars = T.parse(list(toks))[3]
    if len(bars) != 1 and not (not bars and toks == ["|"]):
        return None
    evs = bars[0] if bars else []
    for e in evs:
        i = e["i"]
        while i < len(toks) and not (toks[i][0] == "d" and toks[i][1:].isdigit()):
            i += 1
        i += 1
        while i < len(toks) and toks[i] in (".", "..", "t3"):
            i += 1
        e["ce"] = i
        while i < len(toks) and (toks[i] in ("~", "^") or toks[i].startswith(MARKISH)):
            i += 1
        e["s"], e["e"] = e["i"], i
    return evs


def sounding(bars, clef, key, bar_q=None):
    """bar token lists of one staff -> per bar the sorted ((onset, midi, quarters), ...) of its
    notes with tied notes of one pitch inside the bar joined (reader_tokens.to_measures: the
    accidental and tie-carry rules; merged_key); None when a bar does not parse."""
    parsed = []
    for b in bars:
        p = T.parse(list(b))[3]
        if len(p) > 1:
            return None
        parsed.append(p[0] if p else [])
    ms, _t = T.to_measures(parsed, clef, key, bar_q)
    return [merged_key([(Fraction(m[0]), m[1], Fraction(m[2]), bool(m[3])) for m in mm])
            for mm in ms]


def midis(bars, clef, key, bar_q=None):
    """per bar the MIDI of each note event (first head), events in order, rests None."""
    out = []
    parsed = [(T.parse(list(b))[3] or [[]])[0] for b in bars]
    ms, _t = T.to_measures(parsed, clef, key, bar_q)
    for evs, mm in zip(parsed, ms):
        row, k = [], 0
        for e in evs:
            n = len(e.get("heads") or []) if e["kind"] == "note" else 1
            row.append(mm[k][1] if e["kind"] == "note" and k < len(mm) else None)
            k += n
        out.append(row)
    return out


def bar_len(row):
    """the bar length in quarters of the row's ctx token, or None."""
    for t in row["sets"]["truth"]["ids"]:
        v = T.VOCAB[t]
        if v.startswith("ctx:") and "/" in v:
            num, den = (int(x) for x in v[4:].split("/"))
            return Fraction(4 * num, den)
        if v.startswith("clef:"):
            break
    return None


def rest_tokens(q, whole_ok=False):
    """a rest of q quarters as tokens: one piece where one value (at most one dot) fills it,
    else the pieces largest first; None when it cannot be written."""
    for v in (1, 2, 4, 8, 16, 32, 64):
        if v == 1 and not whole_ok:
            continue
        if T.quarters(v) == q:
            return ["r", f"d{v}"], 1
        if v > 1 and T.quarters(v, 1) == q:
            return ["r", f"d{v}", "."], 1
    out, rem, n = [], Fraction(q), 0
    for v in (2, 4, 8, 16, 32, 64):
        while rem >= T.quarters(v):
            out += ["r", f"d{v}"]
            rem -= T.quarters(v)
            n += 1
    return (out, n) if rem == 0 else (None, 0)


def garbled(evs):
    """trainlabels' garbled-rest pattern: 3+ rests in a row, a dotted rest shorter than an 8th,
    a 32nd/64th rest next to another rest."""
    run = best = 0
    for e in evs:
        run = run + 1 if e["kind"] == "rest" else 0
        best = max(best, run)
    if best >= 3:
        return True
    for i, e in enumerate(evs):
        if e["kind"] != "rest":
            continue
        if e.get("dots") and e["value"] >= 16:
            return True
        if e["value"] >= 32 and any(0 <= i + d < len(evs) and evs[i + d]["kind"] == "rest"
                                    for d in (-1, 1)):
            return True
    return False


# the detector glyph kind of each rest value (Evidence.rests), and per print where it differs:
# measured on M9's trained bars whose rest pieces and rest glyphs agree in number (a kind
# taken by at least 8 % of a value's glyphs); the old quarter rest of the Sibley and Choudens
# vocal scores is short (a mirrored 8th rest), Franz's dotted half rest sometimes merges with
# its dot
REST_KINDS = {1: ("block",), 2: ("block",), 4: ("q",), 8: ("e",), 16: ("q",), 32: ("q",), 64: ("q",)}
PRINT_REST_KINDS = {"sibley": {4: ("q", "e")}, "frvs": {4: ("q", "e")}, "franz": {2: ("block", "e")}}


def rest_kinds(value, src=None):
    return (PRINT_REST_KINDS.get(src) or {}).get(value) or REST_KINDS.get(value, ())


def rest_fits(pieces, glyphs, src=None):
    """[(value, dots)] against the detector glyphs [(.., kind, dotted)] in order: the same number,
    each glyph of a kind the value takes in this print, a dotted piece only on a dotted glyph."""
    return len(pieces) == len(glyphs) and all(
        g[5] in rest_kinds(v, src) and (not d or g[6]) for (v, d), g in zip(pieces, glyphs))


def rest_splits(q, glyphs, whole_ok=False, src=None):
    """every split of a rest of q quarters into len(glyphs) pieces that fits the glyphs (a piece
    is dotted only where its glyph shows a dot)."""
    out = []

    def go(k, rem, acc):
        if k == len(glyphs):
            if rem == 0:
                out.append(tuple(acc))
            return
        g = glyphs[k]
        for v in (1, 2, 4, 8, 16, 32, 64):
            if v == 1 and not whole_ok:
                continue
            if g[5] not in rest_kinds(v, src):
                continue
            for d in ((0, 1) if g[6] and v not in (1, 64) else (0,)):
                qq = T.quarters(v, d)
                if qq <= rem:
                    go(k + 1, rem - qq, acc + [(v, d)])

    if len(glyphs) <= 5:
        go(0, Fraction(q), [])
    return out


# ------------------------------------------------------------------ the row

def _rec(bar, rule, conf, why, unknown=False, was=None):
    r = {"rule": rule, "conf": conf, "why": why}
    if unknown:
        r["unknown"] = True
    if was is not None:
        r["was"] = was
    bar.setdefault("r5", []).append(r)


def relabel_row(row, maps=None, text=None, direct=False, rules=RULES, stat=None):
    """Apply the rules to one label row (reader_real's format: sets.truth ids / spans / forced,
    bars with bar / truth).  maps: the staff's detector maps (None: the rules that need them do
    nothing, except that a print that is not direct then cannot confirm a text tie); text:
    BwvText or CloneText (None: no tie / pickup rules); direct: the print is the text's source.
    -> a new row; the input row is not changed.  stat: a Counter for per-rule counts."""
    import copy
    from collections import Counter
    stat = stat if stat is not None else Counter()
    rules = set(rules)
    if not rules:
        return row
    row = copy.deepcopy(row)
    s = row["sets"]["truth"]
    toks = [T.VOCAB[t] for t in s["ids"]]
    spans = [tuple(x) for x in s["spans"]]
    bars = [toks[lo:hi + 1] for lo, hi in spans]
    gaps = [toks[:spans[0][0]]] + [toks[spans[i][1] + 1:spans[i + 1][0]] for i in range(len(spans) - 1)] \
        + [toks[spans[-1][1] + 1:]]
    nb = len(bars)
    forced = list(s["forced"])
    free = list(s.get("free") or [True] * nb)
    binfo = row["bars"]
    use = [bool(forced[b] and binfo[b].get("truth") is not None) for b in range(nb)]
    clef, key = row.get("clef"), row.get("key") or 0
    if clef not in T.CLEF_BOTTOM:
        return row
    bq = bar_len(row)
    evs = [events_of(b) for b in bars]
    if any(e is None for e in evs) or sounding(bars, clef, key, bq) is None:
        stat["rows_unparsed"] += 1
        return row
    ev = Evidence(maps) if maps is not None else None
    cuts = ev.cuts(nb) if ev is not None else None
    if cuts is not None:
        # the cuts fit the bar count; they must also fit the bars' contents: a missed and a
        # spurious barline shift every bar between them (heads per bar against the label)
        ok = 0
        for b in range(nb):
            lh = sum(len(x.get("heads") or []) for x in evs[b] if x["kind"] == "note")
            h = ev.heads_in(cuts[b], cuts[b + 1])
            ok += abs(h - lh) <= max(1, lh // 4)
        if ok < 0.7 * nb:
            cuts = None
            stat["rows_cuts_inconsistent"] += 1
    stat["rows"] += 1
    stat["rows_cuts"] += cuts is not None
    mvt, part = int(row.get("mvt") or 0), row.get("voice") or ""
    src = row.get("src")
    tbars = [None] * nb
    if text is not None:
        for b in range(nb):
            if binfo[b].get("truth") is not None:
                tbars[b] = text.bar(mvt, part, binfo[b].get("bar"), binfo[b].get("truth"))

    def unknown(b, rule, why):
        if forced[b]:
            forced[b] = False
            use[b] = False
            _rec(binfo[b], rule, None, why, unknown=True)
            stat[f"{rule}:unknown"] += 1

    def change(b, new, rule, conf, why):
        _rec(binfo[b], rule, conf, why, was=bars[b])
        bars[b] = new
        evs[b] = events_of(new)
        stat[f"{rule}:changed"] += 1

    def keeps_sound(b_lo, b_hi, new_bars):
        """do the sounding notes of bars b_lo..b_hi stay the same with new_bars in place?"""
        old = sounding(bars[max(0, b_lo - 1):b_hi + 1], clef, key, bq)
        trial = list(bars)
        for k, v in new_bars.items():
            trial[k] = v
        new = sounding(trial[max(0, b_lo - 1):b_hi + 1], clef, key, bq)
        return new is not None and old == new

    def inner_arc(b, k):
        """an arc inside bar b from the head of note event k to the next note's head (the
        detector's heads matched to the label's notes one by one), or None when they do not
        match."""
        e = evs[b]
        notes = [i for i, x in enumerate(e) if x["kind"] == "note"]
        if any(len(e[i]["heads"]) != 1 for i in notes):
            return None
        hs = sorted((x, y) for x, y, c in ev.heads() if cuts[b] <= x < cuts[b + 1] for _ in range(c))
        if len(hs) != len(notes) or k not in notes or notes.index(k) + 1 >= len(hs):
            return None
        i = notes.index(k)
        sp = ev.sp
        return any(abs(a[0] - hs[i][0]) <= 1.6 * sp and abs(a[2] - hs[i + 1][0]) <= 1.6 * sp
                   for a in ev.arcs_inside(cuts[b], cuts[b + 1]))

    # -- pickup_rest
    if "pickup_rest" in rules and text is not None and bq is not None:
        for b in range(nb):
            if use[b] and binfo[b].get("bar") == 1 and bars[b] == ["r", "d1", "|"]:
                ff = text.first_fill(mvt)
                if ff is not None and ff < bq:
                    rt, n = rest_tokens(ff)
                    if rt:
                        change(b, rt + ["|"], "pickup_rest",
                               CONF["pickup_rest" if n == 1 else "pickup_rest_split"],
                               f"pickup of {ff} quarters in a bar of {bq}")
    # -- reg_rest
    if "reg_rest" in rules and cuts is not None:
        for b in range(nb):
            e = evs[b]
            if use[b] and len(e) == 1 and e[0]["kind"] == "rest":
                h = ev.heads_in(cuts[b], cuts[b + 1])
                if h >= 2:
                    unknown(b, "reg_rest", f"one rest labelled, {h} heads on the staff")
    # -- rest_form
    if "rest_form" in rules:
        for b in range(nb):
            if not use[b]:
                continue
            e = evs[b]
            if not any(x["kind"] == "rest" for x in e):
                continue
            g = garbled(e)
            if cuts is None:
                if g:
                    unknown(b, "rest_form", "garbled rests, no bar evidence")
                continue
            x0, x1 = cuts[b], cuts[b + 1]
            gl = ev.rests_in(x0, x1)
            pieces = [(x["value"], x["dots"]) for x in e if x["kind"] == "rest"]
            if rest_fits(pieces, gl, src):
                stat["rest_form:confirmed"] += 1
                continue
            if len(e) == 1 and pieces == [(1, 0)] and not any(r[5] in ("e", "q") for r in gl):
                # the whole-bar rest: a block (or a glyph merged with a staff line) and specks
                stat["rest_form:confirmed_whole" if gl else "rest_form:whole_no_glyph"] += 1
                continue
            # runs of rests and the glyphs between their neighbouring notes
            runs, k = [], 0
            while k < len(e):
                if e[k]["kind"] == "rest":
                    m = k
                    while m < len(e) and e[m]["kind"] == "rest":
                        m += 1
                    runs.append((k, m))
                    k = m
                else:
                    k += 1
            notes = [k for k, x in enumerate(e) if x["kind"] == "note"]
            gl_runs = None
            if len(runs) == 1:
                gl_runs = [gl]
            else:
                hx = sorted(x for x, _y, c in ev.heads() if x0 <= x < x1 for _ in range(c))
                lh = sum(len(e[k].get("heads") or []) for k in notes)
                if len(hx) == lh and all(len(e[k].get("heads") or []) == 1 for k in notes):
                    xs = dict(zip(notes, hx))
                    gl_runs = []
                    for a, m in runs:
                        lo = xs[a - 1] if a > 0 else x0 - 1
                        hi = xs[m] if m < len(e) else x1 + 1
                        gl_runs.append([r for r in gl if lo < (r[0] + r[1]) / 2 < hi])
                    if sum(len(x) for x in gl_runs) != len(gl):
                        gl_runs = None
            if gl_runs is None:
                if g:
                    unknown(b, "rest_form", "garbled rests, rest glyphs not placeable")
                continue
            new = list(bars[b])
            bad = False
            for (a, m), gr in reversed(list(zip(runs, gl_runs))):
                pcs = [(x["value"], x["dots"]) for x in e[a:m]]
                if rest_fits(pcs, gr, src):
                    continue
                if any(new[i] == "^" or new[i].startswith(MARKISH) or new[i] in ("sm", "g")
                       for i in range(e[a]["s"], e[m - 1]["e"])):
                    bad = True
                    break
                q = sum(T.quarters(v, d) for v, d in pcs)
                whole = len(e) == 1 and pcs == [(1, 0)]
                if whole:
                    q = bq or q
                cand = rest_splits(q, gr, whole_ok=whole, src=src)
                if len(cand) == 1:
                    rt = []
                    for v, d in cand[0]:
                        rt += ["r", f"d{v}"] + (["."] if d else [])
                    new[e[a]["s"]:e[m - 1]["e"]] = rt
                elif tuple(pcs) in cand:
                    continue
                elif not cand and len(pcs) == len(gr) and not g:
                    stat["rest_form:kind_noise_kept"] += 1      # the detector's kind, not the split
                    continue
                else:
                    bad = True
                    break
            if bad:
                if g or len(gl) > 0:
                    unknown(b, "rest_form", f"rests {pieces} against glyphs "
                            f"{[(r[5], int(r[6])) for r in gl]}: no single split fits")
                continue
            if new != bars[b] and keeps_sound(b, b, {b: new}):
                change(b, new, "rest_form", CONF["rest_form"],
                       f"rest glyphs {[(r[5], int(r[6])) for r in gl]}")
    # -- rest_ferm
    if "rest_ferm" in rules and cuts is not None:
        for b in range(nb):
            e = evs[b]
            if use[b] and len(e) == 1 and e[0]["kind"] == "rest" and not e[0].get("ferm") \
                    and ev.fermata_over_rest(cuts[b], cuts[b + 1]):
                new = bars[b][:e[0]["ce"]] + ["^"] + bars[b][e[0]["ce"]:]
                change(b, new, "rest_ferm", CONF["rest_ferm"], "fermata arc over the bar's rest")
    # -- ferm_print
    if "ferm_print" in rules and not direct and ev is not None:
        from .ink_fermata import ARC_W, ARC_RATIO
        n_arcs = sum(1 for _x, w, h in ev.ferm_blobs() if w >= ARC_W and w >= ARC_RATIO * h)
        n_ferm = sum(1 for b in range(nb) for x in evs[b] if x.get("ferm"))
        for b in range(nb):
            e = evs[b]
            if not use[b] or not any(x.get("ferm") for x in e):
                continue
            if cuts is not None:
                fe = ev.fermata(cuts[b], cuts[b + 1])
            elif n_arcs >= n_ferm:
                fe = "arc"                     # bars not placeable: as many arcs as fermatas
            elif n_arcs == 0:
                fe = "none (staff)"
            else:
                fe = "strip"
            if fe == "arc":
                stat["ferm_print:confirmed"] += 1
                continue
            if fe == "strip":
                unknown(b, "ferm_print", f"fermata, bars not placeable, {n_arcs} arcs for {n_ferm} fermatas")
                continue
            new = [t for t in bars[b] if t != "^"]
            change(b, new, "ferm_print", CONF["ferm_print"], f"no fermata arc in the bar ({fe})")
    # -- heads_print
    if "heads_print" in rules and not direct and cuts is not None:
        for b in range(nb):
            if not use[b]:
                continue
            e = evs[b]
            notes = [k for k, x in enumerate(e) if x["kind"] == "note"]
            lh = sum(len(e[k].get("heads") or []) for k in notes)
            h = ev.heads_in(cuts[b], cuts[b + 1])
            if h == lh:
                continue
            hw = ev.heads_in(cuts[b], cuts[b + 1], wide=True)
            if hw < lh:
                unknown(b, "heads_print", f"{hw} heads on and near the staff, {lh} in the label")
                continue
            if h < lh:
                continue
            if h != lh + 1 or any(len(e[k]["heads"]) != 1 for k in notes):
                stat["heads_print:more_kept"] += 1
                continue
            # the extra head: a tie arc (detector tie share >= 0.5) inside the bar from one head
            # to the next on the same staff position, where the label has one note
            hs = sorted((x, y) for x, y, c in ev.heads() if cuts[b] <= x < cuts[b + 1] for _ in range(c))
            sp = ev.sp
            cand = []
            for ax0, _ay0, ax1, _ay1, share in ev.arcs_inside(cuts[b], cuts[b + 1]):
                if share < 0.5:
                    continue
                for i in range(len(hs) - 1):
                    if abs(ax0 - hs[i][0]) <= 1.6 * sp and abs(ax1 - hs[i + 1][0]) <= 1.6 * sp \
                            and abs(hs[i][1] - hs[i + 1][1]) <= 0.35 * sp and i not in cand:
                        cand.append(i)
            ok = False
            if len(cand) == 1 and cand[0] < len(notes):
                k = notes[cand[0]]
                x = e[k]
                pos = x["heads"][0][0]
                v, dots = x["value"], x["dots"]
                if abs(ev.y_of(pos) - hs[cand[0]][1]) <= 0.6 * sp and not x.get("tup") and not x.get("tie") \
                        and ((dots == 1 and v <= 8) or (dots == 0 and v in (4, 8, 16))):
                    v1, v2 = (v, 2 * v) if dots else (2 * v, 2 * v)
                    body = bars[b][x["s"]:x["ce"]]
                    vtok = f"d{v}"
                    head = body[:body.index(vtok)]
                    pos_tok = [t for t in head if t.startswith("p")][-1]
                    new = bars[b][:x["s"]] + head + [f"d{v1}", "~", pos_tok, f"d{v2}"] + bars[b][x["ce"]:]
                    if keeps_sound(b, b, {b: new}):
                        change(b, new, "heads_print", CONF["heads_split"],
                               f"{h} heads on the staff, {lh} in the label, a tie arc between two heads "
                               f"on one position: note {cand[0] + 1} as two tied heads")
                        ok = True
            if not ok:
                stat["heads_print:more_kept"] += 1
    # -- tie_text
    if "tie_text" in rules and text is not None:
        for b in range(nb):
            if not use[b] or tbars[b] is None:
                continue
            e = evs[b]
            tt = text_ties(e, tbars[b])
            notes = [k for k, x in enumerate(e) if x["kind"] == "note"]
            if not notes:
                continue
            last = notes[-1]
            add, drop, why_u = [], [], None
            for k, txt in sorted(tt.items()):
                lab = bool(e[k].get("tie"))
                if txt == lab:
                    continue
                pos = e[k]["heads"][0][0]
                arc = None                     # over the barline: the bar's last event only
                if cuts is not None and k == len(e) - 1:
                    arc = ev.arc_over(cuts[b + 1], pos, last=(b == nb - 1))
                elif cuts is not None and k + 1 < len(e) and e[k + 1]["kind"] == "note":
                    arc = inner_arc(b, k)
                if txt:
                    # the next note must sound the same pitch
                    if k != last:
                        nxt_ok = k + 1 < len(e) and e[k + 1]["kind"] == "note"
                    elif b + 1 < nb:
                        nx = evs[b + 1]
                        nxt_ok = bool(nx) and nx[0]["kind"] == "note" and len(nx[0]["heads"]) == 1
                        if nxt_ok:
                            mm = midis(bars[b:b + 2], clef, key, bq)
                            nxt_ok = mm[0][k] == mm[1][0]
                    else:
                        nxt_ok = True
                    if not nxt_ok:
                        why_u = "text tie, the next label note differs"
                    elif direct or arc:
                        add.append((k, CONF["tie_text_arc"] if arc else CONF["tie_text_direct"],
                                    ("text tie" if k == len(e) - 1 else "text tie inside the bar")
                                    + (", arc in the print" if arc else "")))
                    else:
                        why_u = ("text tie, no arc over the barline" if k == len(e) - 1 else
                                 "text tie inside the bar, no arc") if arc is False else \
                            "text tie, no bar evidence"
                else:
                    if arc:
                        if not direct:
                            stat["tie_text:kept_print_tie"] += 1
                            continue
                        why_u = "label tie, not in the text, arc seen"
                    elif direct and arc is False:
                        drop.append((k, CONF["tie_drop_direct"], "label tie, not in the text, no arc"))
                    else:
                        why_u = "label tie, not in the text, no arc" if arc is False else \
                            "label tie, not in the text, no bar evidence"
            if why_u:
                unknown(b, "tie_text", why_u)
                continue
            if not add and not drop:
                continue
            new = list(bars[b])
            for k, _c, _w in sorted(add + drop, key=lambda x: -x[0]):
                x = e[k]
                if (k, _c, _w) in add:
                    new[x["ce"]:x["ce"]] = ["~"]
                else:
                    i = new.index("~", x["ce"], x["e"])
                    del new[i]
            conf = min(c for _k, c, _w in add + drop)
            change(b, new, "tie_text", conf, "; ".join(w for _k, _c, w in add + drop))
            stat["tie_text:added"] += len(add)
            stat["tie_text:dropped"] += len(drop)
    # -- tie_acc
    if "tie_acc" in rules:
        for b in range(1, nb):
            if not use[b]:
                continue
            pe, e = evs[b - 1], evs[b]
            if not pe or not e or e[0]["kind"] != "note" or len(e[0]["heads"]) != 1:
                continue
            pn = [x for x in pe if x["kind"] == "note"]
            if not pn or pe[-1] is not pn[-1] or not pn[-1].get("tie") or len(pn[-1]["heads"]) != 1:
                continue
            pos, acc = e[0]["heads"][0]
            if acc is None or pn[-1]["heads"][0][0] != pos:
                continue
            seen = None                        # the detector's accidental left of the first head
            if cuts is not None:
                notes_b = [x for x in e if x["kind"] == "note"]
                hs = sorted(x for x, _y, c in ev.heads() if cuts[b] <= x < cuts[b + 1] for _ in range(c))
                if len(hs) == sum(len(x["heads"]) for x in notes_b) and all(len(x["heads"]) == 1 for x in notes_b):
                    seen = ev.acc_left(hs[0], pos) is not None
            if seen or (seen is None and not direct):
                stat["tie_acc:printed" if seen else "tie_acc:no_evidence"] += 1
                continue                       # the print repeats the sign (or nothing shows it does not)
            new = list(bars[b])
            ai = e[0]["s"]
            while new[ai] not in T.ACCS:
                ai += 1
            del new[ai]
            # later notes on the same position that relied on the sign get it printed
            for _try in range(4):
                if keeps_sound(b, b, {b: new}):
                    break
                trial = events_of(new)
                old_m = midis(bars[b - 1:b + 1], clef, key, bq)[1]
                new_m = midis([bars[b - 1], new], clef, key, bq)[1]
                fix = next((k for k in range(1, len(trial)) if trial[k]["kind"] == "note"
                            and old_m[k] != new_m[k]), None)
                if fix is None or len(trial[fix]["heads"]) != 1 or trial[fix]["heads"][0][1] is not None:
                    break
                alt = old_m[fix] - T.midi_of(T.CLEF_BOTTOM[clef] + trial[fix]["heads"][0][0], 0)
                if alt not in T.ACC_TOK or abs(alt) > 2:
                    break
                new[trial[fix]["s"]:trial[fix]["s"]] = [T.ACC_TOK[alt]]
            if keeps_sound(b, b, {b: new}):
                change(b, new, "tie_acc", CONF["tie_acc"], "sign on a note tied from the bar before")
            else:
                stat["tie_acc:kept"] += 1
    # -- acc_print
    if "acc_print" in rules and cuts is not None:
        kalt = T.key_alter(key)
        for b in range(nb):
            if not use[b]:
                continue
            e = evs[b]
            notes = [x for x in e if x["kind"] == "note"]
            if not notes or any(len(x["heads"]) != 1 for x in notes) or \
                    not any(x["heads"][0][1] is not None for x in notes):
                continue
            hx = sorted(x for x, _y, k in ev.heads() if cuts[b] <= x < cuts[b + 1] for _ in range(k))
            if len(hx) != len(notes):
                continue
            pe = evs[b - 1] if b > 0 else []
            tied_in = bool(pe) and pe[-1]["kind"] == "note" and pe[-1].get("tie")
            state, drop = {}, []
            for k, (x, xh) in enumerate(zip(notes, hx)):
                pos, acc = x["heads"][0]
                d = T.CLEF_BOTTOM[clef] + pos
                implied = state.get(d, kalt[T.LETTERS[d % 7]])
                if acc is None:
                    continue
                state[d] = acc
                if acc != implied or (k == 0 and e[0] is x and tied_in):
                    continue                  # a sign the pitch needs (or tie_acc's case)
                if ev.acc_left(xh, pos) is None:
                    drop.append(x)
            if drop:
                new = list(bars[b])
                for x in sorted(drop, key=lambda y: -y["s"]):
                    ai = x["s"]
                    while new[ai] not in T.ACCS:
                        ai += 1
                    del new[ai]
                if keeps_sound(b, b, {b: new}):
                    change(b, new, "acc_print", CONF["acc_print"],
                           f"{len(drop)} sign(s) the key and the bar already give, none printed")
    # -- back into the row
    out = list(gaps[0])
    nsp = []
    for b in range(nb):
        nsp.append([len(out), len(out) + len(bars[b]) - 1])
        out += bars[b] + gaps[b + 1]
    s["ids"] = [T.TOK[t] for t in out]
    s["spans"] = nsp
    s["forced"] = forced
    row["r5"] = {"rules": sorted(rules), "direct": bool(direct), "cuts": cuts is not None}
    return row


# ------------------------------------------------------------------ checked overrides

def transplant_marks(old, new):
    """the new bar with the old bar's marks (a:*, dyn:* after an event, graces and sm before it)
    put on its events one by one; None when the two bars do not have the same events (number and
    kind: note / rest)."""
    eo, en = events_of(old), events_of(new)
    if eo is None or en is None or len(eo) != len(en) or \
            any(a["kind"] != b["kind"] for a, b in zip(eo, en)):
        return None
    out, po, pn = [], 0, 0
    for o, e in zip(eo, en):
        pre_o, pre_n = old[po:o["s"]], new[pn:e["s"]]
        out += pre_o if any(t in ("g", "sm") for t in pre_o) else pre_n
        out += [t for t in new[e["s"]:e["e"]] if not t.startswith(MARKISH)]
        out += [t for t in old[o["ce"]:o["e"]] if t.startswith(MARKISH)]
        po, pn = o["e"], e["e"]
    return out + ["|"]


def override_conf(x):
    """the confidence of a checked override line: its own, else from how it was decided."""
    if x.get("confidence") is not None:
        return x["confidence"]
    return {"r1": 0.9, "2of3": 0.8, "3of3": 0.95, "manual": 0.8}.get(x.get("decided"), 0.8)


def _agnostic(toks):
    """a bar's tokens without marks (a:* dyn:* sm, graces with their heads and value)."""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t == "g":
            i += 1
            while i < len(toks) and (toks[i] in T.ACCS or toks[i][:1] == "p" and toks[i][1:].lstrip("-").isdigit()):
                i += 1
            i += 1
            continue
        if not (t.startswith(MARKISH) or t == "sm"):
            out.append(t)
        i += 1
    return out


def row_bars(row):
    """the token lists of a row's bars (sets.truth)."""
    s = row["sets"]["truth"]
    toks = [T.VOCAB[t] for t in s["ids"]]
    return [toks[lo:hi + 1] for lo, hi in s["spans"]]


def apply_screen(row, lines, stat, checked=()):
    """the reader screen's lines on one row (module text, --screen): a trained bar whose label
    still equals the line's label is left unknown, unless a checked override line covers it
    (`checked`: bar indices)."""
    if not lines:
        return row
    s = row["sets"]["truth"]
    bars = row_bars(row)
    for x in sorted(lines, key=lambda y: y["bar"]):
        b = x["bar"]
        if b >= len(bars) or bars[b] != x["label"]:
            stat["screen:stale"] += 1
            continue
        if b in checked:
            stat["screen:checked_bar"] += 1
            continue
        if not (s["forced"][b] and row["bars"][b].get("truth") is not None):
            stat["screen:not_trained"] += 1
            continue
        s["forced"][b] = False
        _rec(row["bars"][b], "screen", None, x.get("why") or "two readers of different kinds agree "
             "with each other, not with the label", unknown=True)
        stat["screen:unknown"] += 1
    return row


def apply_overrides(row, lines, stat, orig=None, checked_wins=False):
    """trainlabels' overrides (overrides-train.jsonl, keyed to M9's sets: set, src, id, j, bar =
    the row's bar index) on one row, each only where the bar's label still equals the line's
    "label" (labelfix's stale rule).  A checked line (kind cand / random / tie) decides the bar:
    label_right keeps the label and trains the bar, label_wrong / variant put the readers' reading
    in its place (the old label's marks carried over event by event on a marks-aware row; a bar
    whose marks cannot be carried is not trained), unclear leaves the bar out.  A text_tie line
    (not viewed) applies only to a bar that is still trained.  Records rule "override".
    checked_wins (r6) with orig = the bars' tokens before the rules: a checked line whose label
    equals the bar's tokens before the rules decides the bar also where a rule has changed it
    (label_right: the label before the rules comes back; label_wrong / variant: the checked
    reading replaces the rules' result unless that already equals it, marks apart)."""
    if not lines:
        return row
    s = row["sets"]["truth"]
    toks = [T.VOCAB[t] for t in s["ids"]]
    spans = [tuple(x) for x in s["spans"]]
    bars = [toks[lo:hi + 1] for lo, hi in spans]
    gaps = [toks[:spans[0][0]]] + [toks[spans[i][1] + 1:spans[i + 1][0]] for i in range(len(spans) - 1)] \
        + [toks[spans[-1][1] + 1:]]
    forced = list(s["forced"])
    changed = False
    for x in sorted(lines, key=lambda y: y["bar"]):
        b = x["bar"]
        if b >= len(bars):
            stat["override:missing"] += 1
            continue
        checked = x.get("kind") in ("cand", "random", "tie")
        if bars[b] != x["label"]:
            fx = x.get("fixed")
            wins = checked_wins and checked and orig is not None and b < len(orig) and \
                orig[b] == x["label"] and x["action"] in ("keep", "replace", "variant") and \
                not (fx and _agnostic(bars[b]) == _agnostic(fx))
            if not wins:
                stat["override:stale_already" if fx and bars[b] == fx else "override:stale"] += 1
                continue
            # the checked line fits the label before the rules: undo the rules' change of this bar
            _rec(row["bars"][b], "override", override_conf(x), "checked line over a rule's change", was=bars[b])
            bars[b] = list(orig[b])
            stat["override:checked_wins"] += 1
            changed = True
        bi = row["bars"][b]
        if not checked and not (forced[b] and bi.get("truth") is not None):
            stat["override:text_tie_on_unknown"] += 1
            continue
        conf = override_conf(x)
        act = x["action"]
        if act == "keep":
            if not forced[b] and bi.get("truth") is not None:
                forced[b] = True
            _rec(bi, "override", conf, f"checked: label right ({x.get('decided')})")
            stat["override:keep"] += 1
        elif act in ("replace", "variant"):
            new = list(x["fixed"])
            mk = any(t.startswith(MARKISH) or t in ("sm", "g") for t in bars[b])
            mk_new = any(t.startswith(MARKISH) or t in ("sm", "g") for t in new)
            ok = True
            if row.get("marks") and mk and not mk_new:
                tr = transplant_marks(bars[b], new)
                if tr is None:
                    ok = False
                else:
                    new = tr
            _rec(bi, "override", conf, f"{x['verdict']}: {x.get('cause') or ''}".strip(), was=bars[b])
            bars[b] = new
            if ok:
                if bi.get("truth") is not None:
                    forced[b] = True
                stat[f"override:{x['verdict']}"] += 1
            else:
                forced[b] = False
                _rec(bi, "override", None, "the marks of the old label do not fit the reading",
                     unknown=True)
                stat["override:marks_unknown"] += 1
            changed = True
        elif act == "drop":
            forced[b] = False
            _rec(bi, "override", None, "checked: unclear", unknown=True)
            stat["override:drop"] += 1
    out, nsp = list(gaps[0]), []
    for b in range(len(bars)):
        nsp.append([len(out), len(out) + len(bars[b]) - 1])
        out += bars[b] + gaps[b + 1]
    s["ids"] = [T.TOK[t] for t in out]
    s["spans"] = nsp
    s["forced"] = forced
    return row


# ------------------------------------------------------------------ label directories

DIRECT_SRC = ("nba", "nba2", "clone", "pfs")


def is_direct(row):
    """Is the row's print the source of its text?  The NBA (nba, nba2: the BWV 248 text is its
    re-engraving), the clone pages (their labels are the print's own transcription) and the
    Peters full score (pfs: the Schöpfung text follows it)."""
    return row.get("src") in DIRECT_SRC


def parse_rules(spec):
    """"all" | "" | "none" | comma list -> tuple of rule names (order of RULES)."""
    if spec in (None, "", "none"):
        return ()
    want = set(RULES) if spec == "all" else set(spec.split(","))
    bad = want - set(RULES)
    if bad:
        raise SystemExit(f"unknown rules: {sorted(bad)} (known: {', '.join(RULES)})")
    return tuple(r for r in RULES if r in want)


def load_text(bwv_text=None, clone_text=None):
    if clone_text:
        return CloneText(clone_text)
    if bwv_text:
        return BwvText(bwv_text)
    return None


def main():
    """reader-relabel: apply the rules to every row of a label directory (the last step of a
    label build).  Rows keep their files and order; the strips are linked."""
    import argparse
    import glob
    from collections import Counter, defaultdict
    from . import reader_real as R
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--labels", required=True, help="label directory (labels-*.jsonl, strips)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rules", default="", help="all, or a comma list of: " + ", ".join(RULES))
    ap.add_argument("--bwv-text", default=None, help="the BWV 248 text dir (tie flags)")
    ap.add_argument("--clone-text", default=None, help="work/clone/out-real (clone sets)")
    ap.add_argument("--direct", default="auto", choices=["auto", "yes", "no"],
                    help="is the print the text's source (auto: is_direct by the row's src)")
    ap.add_argument("--overrides", default=None,
                    help="overrides-train.jsonl: checked corrections, applied after the rules where "
                    "the label still equals the line's label (stale rule)")
    ap.add_argument("--set", default=None, help="the set's name in --overrides / --screen (e.g. nbaorch2)")
    ap.add_argument("--checked-wins", action="store_true",
                    help="r6: a checked override line decides its bar also where a rule changed the bar")
    ap.add_argument("--screen", default=None,
                    help="r6: reader-screen lines (set, src, id, j, bar, label): the bar is left unknown")
    a = ap.parse_args()
    ov, scr = defaultdict(list), defaultdict(list)
    if a.overrides:
        for line in open(a.overrides):
            x = json.loads(line)
            if x["set"] == a.set:
                ov[(x.get("src"), x["id"], x["j"])].append(x)
    if a.screen:
        for line in open(a.screen):
            x = json.loads(line)
            if x["set"] == a.set:
                scr[(x.get("src"), x["id"], x["j"])].append(x)
    rules = parse_rules(a.rules)
    text = load_text(a.bwv_text, a.clone_text)
    os.makedirs(a.out, exist_ok=True)
    st = os.path.join(a.out, "strips")
    src_st = os.path.join(a.labels, "strips")
    if os.path.exists(src_st) and not os.path.lexists(st):
        os.symlink(os.path.realpath(src_st), st)
    stat = Counter()
    for f in sorted(glob.glob(os.path.join(a.labels, "labels-*.jsonl"))):
        with open(os.path.join(a.out, os.path.basename(f)), "w") as out:
            for line in open(f):
                if not rules and not ov and not scr:
                    out.write(line)
                    continue
                r = json.loads(line)
                orig = row_bars(r)
                d = is_direct(r) if a.direct == "auto" else a.direct == "yes"
                maps = None
                sf = R.strip_file(a.labels, r["id"])
                if rules and os.path.exists(sf):
                    maps = np.load(sf)[f"m{r['j']}"]
                nr = relabel_row(r, maps, text, d, rules, stat)
                k = (r.get("src"), r["id"], r["j"])
                nr = apply_overrides(nr, ov.get(k), stat, orig=orig, checked_wins=a.checked_wins)
                if scr.get(k):
                    if nr is r:
                        import copy
                        nr = copy.deepcopy(r)
                    nr = apply_screen(nr, scr[k], stat,
                                      checked={x["bar"] for x in ov.get(k, ())
                                               if x.get("kind") in ("cand", "random", "tie")})
                out.write(json.dumps(nr, sort_keys=True) + "\n")
    for f in sorted(glob.glob(os.path.join(a.labels, "*.stat.json"))) + \
            sorted(glob.glob(os.path.join(a.labels, "barlen-stat.json"))):
        import shutil
        shutil.copyfile(f, os.path.join(a.out, os.path.basename(f)))
    info = {"rules": list(rules), "overrides": os.path.basename(a.overrides) if a.overrides else None,
            "stat": dict(sorted(stat.items()))}
    if a.checked_wins:
        info["checked_wins"] = True
    if a.screen:
        info["screen"] = os.path.basename(a.screen)
    json.dump(info,
              open(os.path.join(a.out, "relabel-stat.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(sorted(stat.items())), sort_keys=True))


if __name__ == "__main__":
    main()
