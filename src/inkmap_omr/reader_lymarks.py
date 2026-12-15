#!/usr/bin/env python3
"""Marks labels of the real BWV 248 staves from the checked text (15 Dec 2026).

The truth labels of reader_real.py force the notes of every bar to the
edition's checked reading, but leave the fermata to the reader's own guess
and carry no other marks.  The BWV 248 text (partitur/BWV248/gemeinfrei, the
re-engraving after the NBA, < 0.3 errors per page) records the fermatas
(on notes and rests) and trills of the vocal staves; it has no dynamics,
articulations, grace or small notes there, so for a staff of the NBA print
"no such mark" is also known.

  extract  MusicXML files of the vocal movements -> lymarks.json:
           per movement, part (S/A/T/B by the first letter of the part
           name; a movement can have two parts of one letter) and bar:
           the bar in reader_real's truth format and its marks
           [[onset, mark], ...] (onset in quarters, mark "ferm" | "tr")
  apply    labels-*.jsonl of a real dir -> the same rows in OUT with the
           mark tokens of the NBA rows rewritten from the text: existing
           ^ / a:* / dyn:* are dropped, ^ and a:tr put on the events whose
           onset carries them.  A row is rewritten only when every bar
           with a truth reading matches a part's bar of the text exactly
           (same fmt string; the bar numbers may be shifted by one offset
           per row, -3..3, the one that matches most bars) and every mark
           onset hits an event onset of
           the label; such a row gets "marks": "ly" (reader_finetune.py
           trains it marks-aware).  Other rows are copied unchanged
           (marks-agnostic).  BGA / bga2 rows stay agnostic: their marks
           may differ from the NBA's.  The strips are linked, not copied.
           stat.json: rows rewritten / skipped (reason), and per print how
           the reader's own ^ in the old labels agree with the text.

Usage:
  reader_lymarks.py extract XML_DIR OUT.json
  reader_lymarks.py apply REAL_DIR LYMARKS.json OUT_DIR [--src nba]
"""
import argparse
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction

from . import reader_tokens as T
from . import baralign as merge

TRILLS = ("trill-mark", "mordent", "inverted-mordent")
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def part_bars(part):
    """{bar number: (fmt, [[onset, mark], ...])} of one MusicXML part
    (first voice only; backup/forward kept in step)."""
    div = 1
    out = {}
    for m in part.findall("measure"):
        d = m.find("attributes/divisions")
        if d is not None:
            div = int(d.text)
        t = Fraction(0)
        ev, marks = [], []
        last_on = None
        for x in m:
            if x.tag == "backup":
                t -= Fraction(int(x.find("duration").text), div)
            elif x.tag == "forward":
                t += Fraction(int(x.find("duration").text), div)
            elif x.tag == "note":
                if x.find("grace") is not None or x.find("cue") is not None:
                    raise ValueError("grace/cue note")      # none in the text
                v = x.find("voice")
                du = Fraction(int(x.find("duration").text), div)
                chord = x.find("chord") is not None
                on = last_on if chord else t
                if v is not None and v.text not in ("1", None):
                    if not chord:
                        t += du
                    continue
                if not chord:
                    if x.find("rest") is not None:
                        p = None
                    else:
                        pi = x.find("pitch")
                        al = pi.find("alter")
                        p = (STEP[pi.find("step").text]
                             + (int(float(al.text)) if al is not None else 0)
                             + 12 * (int(pi.find("octave").text) + 1))
                    ev.append((on, p, du, False))
                for n in x.findall("notations"):
                    if n.find("fermata") is not None:
                        marks.append([str(on), "ferm"])
                    if any(n.find(f"ornaments/{o}") is not None
                           for o in TRILLS):
                        marks.append([str(on), "tr"])
                if not chord:
                    last_on = t
                    t += du
        k = merge.key(ev)
        out[int(m.get("number"))] = (merge.fmt(k), sorted(
            {tuple(x) for x in marks}, key=lambda x: (Fraction(x[0]), x[1])))
    return out


def cmd_extract(a):
    res = {}
    for f in sorted(glob.glob(os.path.join(a.xml_dir, "BWV248-*.musicxml"))):
        mo = re.match(r"BWV248-(\d+)-", os.path.basename(f))
        if not mo:
            continue
        mvt = int(mo.group(1))
        root = ET.parse(f).getroot()
        names = {sp.get("id"): (sp.findtext("part-name") or "")
                 for sp in root.iter("score-part")}
        parts = defaultdict(list)
        for p in root.findall("part"):
            letter = names.get(p.get("id"), "")[:1]
            if letter in "SATB" and letter:
                bars = part_bars(p)
                parts[letter].append({"name": names[p.get("id")],
                                      "bars": {str(b): [fm, mk] for b, (fm, mk)
                                               in sorted(bars.items())}})
        res[str(mvt)] = parts
    json.dump(res, open(a.out, "w"), indent=0, sort_keys=True)
    n = Counter()
    for mv in res.values():
        for plist in mv.values():
            for p in plist:
                for fm, mk in p["bars"].values():
                    for _o, k in mk:
                        n[k] += 1
    print(json.dumps({"movements": len(res), "marks": n}, sort_keys=True))


def ev_onsets(bar_toks):
    """Token strings of one bar (ending with |) -> [(onset, start, end)] of
    its events (end = index after the event's last token), or None when the
    bar has two voices or an event without a value."""
    _c, _k, _t, bars = T.parse(bar_toks)
    if len(bars) != 1:
        return None
    evs = bars[0]
    out = []
    on = Fraction(0)
    for i, e in enumerate(evs):
        if e.get("voice") or e.get("graces"):
            return None
        q = Fraction(8) if e["value"] == T.BREVE else Fraction(4, e["value"])
        q *= {0: 1, 1: Fraction(3, 2), 2: Fraction(7, 4)}[e.get("dots", 0)]
        if e.get("tup"):
            q *= Fraction(2, 3)
        end = evs[i + 1]["i"] if i + 1 < len(evs) else len(bar_toks) - 1
        out.append((on, e["i"], end))
        on += q
    return out


DROP = {"^"} | set(T.MARK_TOKENS)


def grace_tokens(g, clef, key):
    """"g:VALUE:PITCH" (PITCH as A4, C#5, B-4) -> the grace's tokens.  The
    printed accidental is the one the key signature does not give (the
    carry of an earlier accidental in the bar is not modelled: a grace
    after a sharpened note of its letter gets its sign again)."""
    _g, value, pitch = g.split(":")[:3]
    m = re.fullmatch(r"([A-G])(#{1,2}|-{1,2}|b{1,2})?(-?\d)", pitch)
    acc = m.group(2) or ""
    alt = acc.count("#") - acc.count("-") - acc.count("b")
    d = int(m.group(3)) * 7 + T.LETTERS.index(m.group(1))
    out = ["g"]
    if alt != T.key_alter(key)[m.group(1)]:
        out.append(T.ACC_TOK[alt])
    pos = max(T.POS_MIN, min(T.POS_MAX, d - T.CLEF_BOTTOM[clef]))
    return out + [f"p{pos}", f"d{int(value)}"]


def rewrite_bar(toks, marks, clef=None, key=None):
    """toks: one bar's tokens (ending with |); marks [[onset, kind]] with
    kind ferm | tr | st | ac | te | dyn:X | g:VALUE:PITCH (graces need clef
    and key) -> new tokens in event_tokens' order (graces before the event,
    then ^, a:st a:ac a:te a:tr, dyn), or None when a mark onset hits no
    event."""
    evs = ev_onsets(toks)
    if evs is None:
        return None
    want = defaultdict(list)
    for o, k in marks:
        if k not in want[Fraction(o)]:
            want[Fraction(o)].append(k)
    if not set(want) <= {o for o, _s, _e in evs}:
        return None
    out = list(toks[:evs[0][1]]) if evs else []
    for o, s, e in evs:
        ks = want.pop(o, [])        # a tied pair: the first piece only
        body = [t for t in toks[s:e] if t not in DROP]
        pre = []
        for k in ks:
            if k.startswith("g:"):
                pre += grace_tokens(k, clef, key)
        if "ferm" in ks:
            body.append("^")
        for x in T.ARTS:
            if x in ks:
                body.append(f"a:{x}")
        for k in ks:
            if k.startswith("dyn:"):
                body.append(k)
                break
        out += pre + body
    return out + ["|"]


def old_ferm(toks):
    evs = ev_onsets(toks)
    if evs is None:
        return None
    return {str(o) for o, s, e in evs if "^" in toks[s:e]}


def cmd_apply(a):
    lm = json.load(open(a.lymarks))
    srcs = set(a.src.split(","))
    os.makedirs(a.out, exist_ok=True)
    st = Counter()
    ferm = defaultdict(Counter)     # print -> agreement of the old ^
    for f in sorted(glob.glob(os.path.join(a.real, "labels-*of*.jsonl"))):
        fo = open(os.path.join(a.out, os.path.basename(f)), "w")
        for line in open(f):
            r = json.loads(line)
            parts = lm.get(str(r["mvt"]), {}).get(r["voice"], [])
            new, why = rewrite_row(r, parts, ferm[r["src"]])
            if r["src"] in srcs:
                if new is None:
                    st[f"skip:{why}"] += 1
                else:
                    r["sets"] = new
                    r["marks"] = "ly"
                    st["rewritten"] += 1
                    st["bars_rewritten"] += len(r["bars"])
            else:
                st[f"agnostic:{r['src']}"] += 1
            fo.write(json.dumps(r, sort_keys=True) + "\n")
        fo.close()
    for d in ("strips",):
        s_, o_ = os.path.join(a.real, d), os.path.join(a.out, d)
        if os.path.isdir(s_) and not os.path.exists(o_):
            os.symlink(os.path.abspath(s_), o_)
    for npz in sorted(glob.glob(os.path.join(a.real, "*.npz"))):
        o_ = os.path.join(a.out, os.path.basename(npz))
        if not os.path.exists(o_):
            os.symlink(os.path.abspath(npz), o_)
    out = {"rows": dict(sorted(st.items())),
           "old_fermata_vs_text": {k: dict(sorted(v.items()))
                                   for k, v in sorted(ferm.items())}}
    json.dump(out, open(os.path.join(a.out, "lymarks-stat.json"), "w"),
              indent=1, sort_keys=True)
    print(json.dumps(out, sort_keys=True))


def rewrite_row(r, parts, fstat):
    """-> (new sets, None) or (None, reason).  fstat counts, over the bars
    that match the text, the old ^ against the text's fermatas."""
    if not parts:
        return None, "no_part"
    # the corpus numbers some movements one off the text (an upbeat counted
    # as bar 1): the offset under which most truth bars match the text
    def hits(off):
        return sum(any((p["bars"].get(str(b["bar"] + off)) or [None])[0]
                       == b["truth"] for p in parts)
                   for b in r["bars"] if b["truth"] is not None)
    off = max(range(-3, 4), key=lambda o: (hits(o), -abs(o)))
    sets = {}
    for g, s in r["sets"].items():
        toks = [T.VOCAB[i] for i in s["ids"]]
        nt, spans = list(toks[:s["spans"][0][0]]) if s["spans"] else [], []
        for bi, (lo, hi) in enumerate(s["spans"]):
            b = r["bars"][bi]
            bt = toks[lo:hi + 1]
            if b["truth"] is None:
                nb = bt
            else:
                hit = [p["bars"].get(str(b["bar"] + off)) for p in parts]
                hit = [h for h in hit if h and h[0] == b["truth"]]
                if not hit:
                    return None, "bar_differs"
                if any(h[1] != hit[0][1] for h in hit):
                    return None, "parts_ambiguous"
                nb = rewrite_bar(bt, hit[0][1])
                if nb is None:
                    return None, "onset_miss"
                if g == "truth":
                    of = old_ferm(bt)
                    tf = {o for o, k in hit[0][1] if k == "ferm"}
                    for o in of | tf:
                        fstat["both" if o in of and o in tf else
                              "reader_only" if o in of else "text_only"] += 1
            spans.append([len(nt), len(nt) + len(nb) - 1])
            nt += nb
        tail = toks[s["spans"][-1][1] + 1:] if s["spans"] else []
        nt += tail
        ns = dict(s)
        ns["ids"] = [T.TOK[t] for t in nt]
        ns["spans"] = spans
        sets[g] = ns
    return sets, None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("xml_dir")
    p.add_argument("out")
    p = sub.add_parser("apply")
    p.add_argument("real")
    p.add_argument("lymarks")
    p.add_argument("out")
    p.add_argument("--src", default="nba")
    a = ap.parse_args()
    {"extract": cmd_extract, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
