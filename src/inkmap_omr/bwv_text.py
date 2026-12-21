"""The checked BWV 248 text (partitur BWV248/gemeinfrei data/, or a copy of it) with its ties as the printed score
shows them (21 Dec 2026).

The score takes a note's tie from three places; the BwvText copies (label_rules, graph_labels, headread_text) read
only the first and missed the others (the text-tie check of the r5 candidates: 18 "missing" ties were all printed):

  orch/orch.json   the instrument note's tie flag (e[3]);
  orch/marks.json  the marks layer, rows [bar, layer, onset, pitches, marks] per instrument: "tie" in a row ties the
                   note (ly_book.staff_marks -> staff_voices: tie = e[3] or the mark's), the row at the note's bar,
                   layer and onset whose pitches equal the note's (rows at the same bar / layer / onset are merged
                   into the first one, which keeps its pitches and takes the later rows' marks);
                   "tie>" is a tie into the next movement (attacca, Nr. 49 -> 50; LilyPond \\laissezVibrer):
                   the note counts as tied; "<tie" (\\repeatTie, the tie arriving from the movement before) changes
                   nothing here: a label ties the note a tie starts at;
  ties.txt         the vocal parts' ties over a system break, 'V BAR' (build.py tie_bars): the last note of the
                   voice's bar BAR is tied over the barline (voices/V.json measures, BAR counted from 1).

text_bars(d, mvt, part) -> per measure [(onset, midi or None, quarters, tied)], chords as one entry per pitch,
the layers of an instrument one after the other (as the BwvText copies read orch.json), or None.  A part name
"Oba1/Vl1" (a shared staff) reads its first instrument: ly_book takes the first instrument's marks for a staff in
unison.  Not modelled: bars ly_book leaves empty because their notes overrun the bar (staff_voices), which print
no notes at all."""
import json
import os
import re
from fractions import Fraction

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def name_midi(n):
    """"F#3" -> 54."""
    m = re.fullmatch(r"([A-G])(#{1,2}|b{1,2}|-{1,2})?(-?\d+)", n)
    if not m:
        return None
    acc = m[2] or ""
    return 12 * (int(m[3]) + 1) + STEP[m[1]] + acc.count("#") - acc.count("b") - acc.count("-")


def tie_bars(d, mvt):
    """{(voice, bar)} of data/NN/ties.txt (build.py tie_bars: '#' at the line start or after a blank starts a
    comment)."""
    path = os.path.join(d, f"{mvt:02d}", "ties.txt")
    out = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            f = re.sub(r"(^|\s)#.*$", "", line).split()
            if len(f) == 2:
                out.add((f[0], int(f[1])))
    return out


def mark_ties(d, mvt, inst):
    """{(bar, layer, onset): (sorted pitches, tied)} of instrument inst's rows in orch/marks.json: tied = "tie" or
    "tie>" among the marks of the row ly_book attaches at that bar / layer / onset (the first row there, with the
    marks of later rows at the same place)."""
    f = os.path.join(d, f"{mvt:02d}", "orch", "marks.json")
    if not os.path.exists(f):
        return {}
    rows = {}
    for r in json.load(open(f, encoding="utf-8")).get("marks", {}).get(inst, []):
        k = (int(r[0]), int(r[1]), Fraction(r[2]))
        if k in rows:
            rows[k][1].update(r[4])
        else:
            rows[k] = (sorted(r[3]), set(r[4]))
    return {k: (p, "tie" in ms or "tie>" in ms) for k, (p, ms) in rows.items()}


def text_bars(d, mvt, part):
    """the text's measures of one part with the printed score's ties (module text), or None."""
    vf = os.path.join(d, f"{mvt:02d}", "voices", f"{part}.json")
    of = os.path.join(d, f"{mvt:02d}", "orch", "orch.json")
    if os.path.exists(vf):
        tb = tie_bars(d, mvt)
        out = []
        for b, m in enumerate(json.load(open(vf, encoding="utf-8"))["measures"], start=1):
            last = max((i for i, e in enumerate(m) if e[1] is not None), default=None)
            out.append([(Fraction(e[0]), e[1], Fraction(e[2]),
                         bool(e[3]) or (i == last and (part, b) in tb)) for i, e in enumerate(m)])
        return out
    if not os.path.exists(of):
        return None
    ms = json.load(open(of, encoding="utf-8"))["measures"]
    p = part.split("/")[0]
    if not any(p in m for m in ms):
        return None
    mk = mark_ties(d, mvt, p)
    out = []
    for b, m in enumerate(ms, start=1):
        row = []
        for li, layer in enumerate(m.get(p) or []):
            for e in layer:
                tied = bool(e[3])
                if e[1] and not tied:
                    r = mk.get((b, li, Fraction(e[0])))
                    tied = r is not None and r[1] and r[0] == sorted(e[1])
                for pn in (e[1] or [None]):
                    row.append((Fraction(e[0]), name_midi(pn) if pn else None, Fraction(e[2]), tied))
        out.append(row)
    return out
