#!/usr/bin/env python3
"""E11c reader as a second opinion in production: read every staff of the
pages of an omrpipe job and say, per bar of the reading, whether the map
reader reads the same notes.

Input is the checker's manifest (omrpipe assemble writes out/manifest.json,
format of check.py --manifest): per page image the bars of each
staff of the reading, with clef, key and the notes and their positions.

Per page: detector v5 (class maps), staves found in its staff mask
(reader_data.find_staves), every staff read by the reader (bar-fill repair
with the part's usual bar length as the valid one), the reader's staff
positions turned into pitches with the clef the reader reads most often on
the part's staves (so a clef the reading got wrong is not copied; --clef
reading: the reading's; --part-clefs P5=C1,...: the work manifest's clef
of the part, which wins over both) and the reading's key (--key own: the one the reader
reads most often; --key N: given, e.g. by the work manifest).  The whole
staff is moved by the octave that makes most of its bars agree (tenor:
treble or treble_8 is not worth a mark on every bar).  Measured on BWV 248
held-out bga/sibley pages (30 Nov 2026): with the reading's clef the reader
agrees with 61 bars homr has wrong (C clefs, key), with its own clef 41; its
own key is worse than the reading's (both misread BGA's soprano signature).
A manifest bar belongs to the found staff nearest to its notes; the
bars of a staff (the reading's bars from the first to the last bar placed
there, bars without notes as rests) are aligned with the reader's bars by
their notes (edit distance, as reader_eval.align_sets), so a bar the reader
splits or skips costs only its neighbours.  A bar is its set of
(onset, midi, duration), ties not compared.

Bars the reading has only rests in (the manifest's "empty" list per page,
which the checker does not read) are placed by their rests and get a word
too: a bar homr read as empty where the reader reads notes disagrees.

Staffs: where the page's homr layout file lies next to its image
(page/pNNN-tT.layout.json), every staff found in the detector's mask is
matched with homr's staffs (centre lines within MATCH staff spaces at the
middle of the found staff). A found staff homr has none for is "missing"
(homr did not read it: a single staff under a two-staff piece, a staff
of a system it cut short); a homr staff none of the found ones matches is
"extra" (the finder missed it, or homr read something that is no staff).

Output (--out): {"version": 1, "model": path, "model_sha256": ...,
 "bars": {manifest bar id: {"agrees": bool, "reading": text,
                            "fill_ok": bool, "conf": float,
                            "confirm": bool | None, "why": "confirm_differs" |
                            "confirm_missing" (only where it unset agrees)}},
 "confirm_model", "confirm_model_sha256" (the second reader; --confirm none: these
 three keys are absent and the output is the first reader's alone),
 "ledger_check": true (--ledger-check on: an agreed bar with a ledger-line mismatch
 has agrees false and why "ledger"; --ledger-check off: the key is absent),
 "head_check": true (--head-check on, default: per bar with a run of 3+ equal notes
 "heads_ok" (the detector's head count in the bar equals the reading's), an agreed bar
 with heads_ok false has agrees false and why "heads"; off: neither key),
 "run_repair": {"bar_q": {part: bar length in quarters}} (--run-repair on: the length the
 repairs measured the part's bars by where the reading names no metre; a part not listed:
 such bars left alone),
 "onsets": "manifest" (the manifest gives its notes' onsets, "onset" in quarters from the
 start of the bar, and the reading's bars were compared with them: a second voice entering
 inside a bar stands where the reading has it; a manifest without onsets: the key is absent,
 the onsets run per voice and the output is what it always was),
 "pages": [{"image", "staves_found", "staves_used", "bars", "bars_placed",
            "bars_aligned", "staves_layout", "missing": [bbox], "extra": [bbox]}]}
--vote RULE (reader_vote.py): M9, v4 (--confirm), the head reader (--vote-head) and the graph
reader (--vote-graph) read the same maps; the bars are M9's, "agrees" is the rule's decision
(accepted), "why" the reason of an open bar, and per bar "vote": {"agree": readers whose reading
is the accepted one, "reason", "conf" (weakest link), "status": {reader: agrees / differs / open /
low_conf / missing}}, "readers": {reader: {"reading", "conf", "open", "homr"}}, "checks": {"fill",
"heads", "ledger"}, "confirm" (v4 = homr); top level "vote": {"rule", "spec", "readers": models}.
Every reader's bar carries, in vote mode only, "ctx" (clef/key its positions became pitches with),
"reading_t" (its reading with "~" after a note tied to the next, a bar's last note into the next
bar included) and "homr_t" (that tie-aware reading equals homr's: reader_vote +tie).
A rule with check flags makes the read run those checks and say so: top level "checks_run" (of
dots, hrange, keyd, lfit); per bar "checks" then also has "heads_rng" (+hrange), "ledger_fit" and
"ledger_off" (+lfit: the verdict without the notes whose head does not fit, and how far those
stand off), "dots" / "dots_why" (+dots; null = no placed note), "key_check" (+keyd / +keyl: ok /
doubt / not_checked:WHY with WHY of no_layout, no_line_starts, no_staffs, no_notes, no_staff,
no_key, no_page) and "key_doubt".  "heads" and "ledger" are the production verdicts always.  A
check that did not look at a bar says so there and does not refuse it; a rule whose check the
read did not run is refused by reader_vote (vote_job, combine, rejudge).
--checked-clef: every reader's bar also carries "ctx_src", "ctx_own", "ctx_line",
"ctx_confirmed" and "ctx_unchecked" (see the option).
A bar without an entry has no reader opinion (no staff found near it, a
clef the reader cannot write, or no partner in the alignment): that is not
"agrees".

Lines that print no clef (old prints leave clef and key out on later systems): omrpipe
carry decides where their clef and key come from and the manifest's bars carry it as
"start" (omr-service omrpipe/carry.py): {"state": "carried", "clef", "key", "conf",
"from": {...}} — every reader turns the staff into pitches with that clef and key (a
clef told by --part-clefs and a key given by --key N still win), so all readers and the
reading stand on the same carried values; or {"state": "none", "why"} — nothing could
be carried: every bar of the staff is left open, "why": "no clef/key at system start"
(with --vote the rule's decision is overruled the same way; the readers' opinions stay
in "readers"); or {"state": "doubt", "why", ...} — the line prints a clef but its reading
does not stand on it (the clef model and the reading differ, or a second clef repeats
the one in effect): read as always, every bar left open, "why": "clef at system start in
doubt".  What the readers agree on under a guessed clef or key is no
confirmation (Breitkopf 1812, K. 626: 166 of 1,523 accepted bars wrong by a missing
key, 25 Dec 2026).  Each bar of such a staff has the mark as "start" in the output.

Usage: reader_job.py --manifest out/manifest.json --out out/reader.json
           [--model reader.pt] [--det detector.pt] [--threads 4] [--cache DIR] [--det-runtime onnx]
           [FILE...]
FILE: the page images and layout files the manifest names, given only so that
music-farm uploads them with the task (they are read through the manifest).
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from . import reader_tokens as T  # noqa: E402
from . import reader_data as D  # noqa: E402
from .reader_confirm import confirm  # noqa: E402
VETO_DEBUG = os.environ.get("INKMAP_VETO_DEBUG") == "on"   # strand vetoes: out["veto_debug"]
DOTS_EV = os.environ.get("INKMAP_DOTS_EV") == "on"         # strand wrongbars: keep every bar's dot evidence
# INKMAP_DOTS2_RECORD=1 (round 6): run the +dots2 check whatever the rule ("dots2_ok" / "dots2_why" per bar,
# "dots2" in checks_run), so that one reading can be voted with and without +dots2
DOTS2_RECORD = os.environ.get("INKMAP_DOTS2_RECORD", "") not in ("", "0", "off")
# INKMAP_WRONGBARS_RECORD=1 (strand wrongbars2): run +breve, +fdot and +vfill whatever the rule, so that one
# reading can be voted with and without them; the vote itself changes only with the flags
WRONGBARS_RECORD = os.environ.get("INKMAP_WRONGBARS_RECORD", "") not in ("", "0", "off")
# INKMAP_SHAREDERR_RECORD=1 (strand sharederr): the same for +hstem, +tupl and +halfb
SHAREDERR_RECORD = os.environ.get("INKMAP_SHAREDERR_RECORD", "") not in ("", "0", "off")
from . import dot_repair, ink_breve, ink_clef, ink_dots, ink_key, ink_stem  # noqa: E402
from .ink_heads import bar_places, head_counts, reading_heads, run_length, RUN_MIN, \
    repair_runs, repair_32nds  # noqa: E402


def ink_by_bar(r, maps, grey):
    """--ink-report: reader_unexplained on the decoded staff: {bar index among all bars of the
    reading (ink_heads.bar_places): sorted reasons of ink the reading does not account for}, or
    None when the detector's bars do not match."""
    from .reader_unexplained import ink_items, explain
    toks = [T.VOCAB[i] for i in r["ids"]]
    bars, cur = [], []
    for t in toks:
        if t == "|":
            bars.append(cur)
            cur = []
        elif not t.startswith(("ctx:", "clef:", "key:", "time:", "<")):
            cur.append(t)
    items, edges, sp = ink_items(maps, grey)
    rep, why = explain(items, edges, sp, bars, maps.shape[2])
    if why:
        return None
    out = {}
    for it in rep:
        out.setdefault(it["bar"], set()).add(it["why"])
    return {b: sorted(v) for b, v in out.items()}


# --repair-bar-q usual: the part's usual bar length is the repairs' bar length only where it
# clearly is the part's metre: at least this share of homr's bars of the part have it (BWV 248
# held-out and Ricordi jobs: 0.92-1.0 in single-metre movements; chorales with fermata and
# pickup bars 0.50-0.71, a Gloria movement mixing 4 and 6 quarters 0.44-0.67)
USUAL_SHARE = 0.9


def apply_run_repair(r, maps, bar_q=None):
    """--run-repair: ink_heads.repair_runs and repair_32nds on a decoded staff, in place (ids
    and the per-token p / alt / altp; an inserted token gets the values of the token before it).
    bar_q: the bar length of the bars whose metre the reading does not name (read forces ctx:?,
    so all bars before a printed time signature).  -> number of bars repaired."""
    toks = [T.VOCAB[i] for i in r["ids"]]
    _new, edits = repair_runs(toks, maps, bar_q=bar_q)
    for _b, pos, ins in sorted(edits, key=lambda e: -e[1]):
        r["ids"][pos:pos] = [T.TOK[t] for t in ins]
        for k in ("p", "alt", "altp"):
            v = r.get(k)
            if v is not None and len(v) >= pos and pos > 0:
                v[pos:pos] = [v[pos - 1]] * len(ins)
    if edits:
        r["runs_repaired"] = len(edits)
    toks = [T.VOCAB[i] for i in r["ids"]]
    _new, e32 = repair_32nds(toks, bar_q=bar_q)
    for _b, pos in e32:
        for p in pos:
            r["ids"][p] = T.TOK["d32"]
    if e32:
        r["b32_repaired"] = len(e32)
    return len(edits) + len(e32)

# reader M7 (16 Dec 2026): v4 -> round A -> marks rounds M1-M7 (vocabulary v6: marks,
# dynamics, "?" flags), confirmed by reader v4 (v3 fine-tuned on v9gen2 maps with real
# BWV, Gloria and Requiem bars).  Wrong among agreed on BWV 248 held-out + Ricordi
# Gloria: M7 alone 0.82 %, v4 alone 0.48 %, M7 confirmed by v4 0.31 % (reader_confirm.py)
# reader M9 (17 Dec 2026, default since): M7 + rounds M8/M9 (runs, 32nds, ledger lines, rebuilt
# labels, page clones).  BWV held-out confirmed by v4: right 1210/1258 (M7 1208/1261), wrong
# among agreed 1/1022 (M7 1/1023); Ricordi m. 1/2/12: right 625/679 (M7 614), wrong among
# agreed 0/549 (M7 0/541); NBA heldout4 as read reads it (ctx:?): all right 96.18 %, with the
# repairs and the usual bar length 97.37 % (metre given, reader_markeval: 96.34 / 97.99 %).
DEFAULT_MODEL = D.paths.model("synth", "e11c", "model_m9", "reader.pt")
CONFIRM_MODEL = D.paths.model("synth", "e11c", "model_v4", "reader.pt")
CLEF = {"G2": "treble", "F4": "bass", "C1": "soprano", "C3": "alto",
        "C4": "tenor", "G2-8": "treble_8"}
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NO_START = "no clef/key at system start"   # why of a bar on a line without clef nothing was carried to
DOUBT_START = "clef at system start in doubt"   # ... on a line whose reading does not stand on its printed clef
OPEN_START = {"none": NO_START, "doubt": DOUBT_START}


def staff_start(bars):
    """The "start" mark of a staff from its manifest bars (omrpipe carry: the line prints no
    clef), None where no bar has one.  Bars of one printed line share their mark; where the
    bars placed on one found staff disagree, nothing is taken as carried."""
    marks = sorted({json.dumps(b["start"], sort_keys=True) for b in bars if b.get("start")})
    if not marks:
        return None
    if len(marks) > 1:
        return {"state": "none", "why": "bars of lines with different marks on one staff"}
    start = json.loads(marks[0])
    if start.get("state") == "carried" and CLEF.get(start.get("clef")) is None:
        return {"state": "none", "why": f"the carried clef {start.get('clef')} is not one the reader writes"}
    return start


def staff_clef(told, start, own, homr, mode="own", checked=False, starts=None, confirmed=None):
    """The clef a staff's positions become pitches with, and where it comes from:
    (clef, source); source = told / carried / homr / own / reading.
      told     the work manifest's clef of the part (--part-clefs)
      start    the line's mark (staff_start): "carried" gives the carried clef
      own      the clef the reader reads most often on the part's staves (None: it read none)
      homr     the clef the reading has at the staff's first bar (None: one the reader cannot write)
      mode     --clef: "own" (the reader's, the reading's where it read none) or "reading"
      checked  --checked-clef on, with --clef own: a line that prints its clef and has no mark
               is read with homr's clef, which its clef model checked at the line's start (homr
               --line-starts; omrpipe carry marks a line "doubt" where the model and the reading
               differ).  A line with a mark other than "carried" (doubt, none) keeps the
               reader's own clef as without the option (its bars stay open anyway), and so does
               a page whose layout has no line starts or that has no readable layout (starts
               False / None: nothing was checked; only starts True counts).
               source "homr" = the checked clef, "reading" = homr's clef unchecked.
      confirmed  --checked-clef confirmed: False where the readers of the job do not witness
               homr's clef on the line itself (clef_confirmed): the line keeps the reader's own
               clef."""
    if told is not None:
        return told, "told"
    if start is not None and start.get("state") == "carried":
        return CLEF[start["clef"]], "carried"
    if mode == "own":
        if checked and start is None and starts is True and homr is not None \
                and confirmed is not False:
            return homr, "homr"
        if own is not None:
            return own, "own"
    return homr, "reading"


def plain_clef(c):
    """an octave clef counts as its clef (treble_8 = treble: the octave is settled per staff)."""
    return "treble" if c == "treble_8" else c


def clef_unchecked(start, starts, homr, confirmed):
    """--checked-clef: why a line is NOT read with homr's checked clef (None: it is): the output
    says it per bar ("ctx_unchecked"), a missing check is not passed off as one."""
    if start is not None:
        return "mark:" + str(start.get("state"))
    if starts is None:
        return "no_layout"
    if starts is False:
        return "no_line_starts"
    if homr is None:
        return "no_homr_clef"
    if confirmed is False:
        return "unconfirmed"
    return None


def clefs_inside(bars):
    """--checked-clef: does homr's reading change clef inside one line?  bars: the manifest bars
    of the line ({bar number: bar}, the bars of one found staff).  -> None (every bar stands on
    one clef; an octave clef counts as its clef), else {bar number: the reader's name of its
    clef (None: one the reader cannot write)}.  The manifest gives a bar the clef in force at
    its first note (omr-service assemble), so a change in the middle of a bar shows from the
    next bar on.  homr's layout names the changes too ("start": "clefs_inside"), but not where
    they are, and those of the lower staff of a grand staff not at all."""
    names = {n: CLEF.get(b.get("clef")) for n, b in bars.items()}
    if len({plain_clef(c) for c in names.values()}) <= 1:
        return None
    return names


def clef_passes(told, start, own, homr, mode, checked, starts, seen, sid, bars=None):
    """The clef(s) one line is turned into pitches with (read_steps' second step): a list of
    checked_ctx's result + (the bar numbers it holds for; None = every bar of the line).
    One entry, but for a line that takes homr's checked clef though homr's reading changes
    clef inside it (clefs_inside): what was checked is the clef at the line's START, so only
    the bars before the first change take it; the bars from the first change on are read as
    without the option (the reader's own clef) and say why: "ctx_unchecked" clefs_inside.
    Before 26 Dec 2026 such a line was read in homr's start clef as a whole (Mozart Requiem AMA
    p. 64, Bassi: tenor clef, bass clef from the second bar on; four readers a fifth up in the
    bass bars, which the vote had accepted without the option)."""
    one = checked_ctx(told, start, own, homr, mode, checked, starts, seen, sid)
    inside = clefs_inside(bars) if one[1] == "homr" and bars else None
    if inside is None:
        return [one + (None,)]
    first = plain_clef(inside[min(inside)])
    head = set()
    for n in sorted(inside):
        if plain_clef(inside[n]) != first:
            break
        head.add(n)
    clef0, src0 = staff_clef(told, start, own, homr, mode)
    return [one + (head,), (clef0, src0, one[2], one[3], "clefs_inside", set(inside) - head)]


def clef_confirmed(homr, sid, seen):
    """--checked-clef confirmed: do the job's readers witness homr's clef on the line itself?
    seen: {reader: {"line": {staff id: the clef the reader read at this staff's start, None =
    it read none (the graph reader found no clef: its "treble" is a default)}}}.  The witnesses
    are the independent readers (M9, v4, graph; the head reader's clef is M9's).  True when at
    least one of them reads homr's clef on this staff and none reads another one there.
    Before the review of 26 Dec 2026 one reader whose most frequent clef on the PART was homr's
    put all the others on it, and the graph reader's default counted as a reading: one reader
    (or none) against two then confirmed every treble line."""
    own = [c["line"].get(sid) for c in seen.values()]
    own = [plain_clef(c) for c in own if c is not None]
    return bool(own) and all(c == plain_clef(homr) for c in own)


def clef_witnesses(owns):
    """--checked-clef confirmed, first step of the vote read: the clefs every reader read
    ({reader: read_steps' first yield}) -> those of the witnesses (the head reader's clef is
    M9's: no witness of its own)."""
    return {name: own for name, own in owns.items() if name != "head"}


def checked_ctx(told, start, own, homr, mode, checked, starts, seen, sid):
    """One staff's clef in the --checked-clef flow (read_steps' second step, the same for every
    reader of the job): -> (clef, source, the clef without the option, confirmed, why the line
    is not read with homr's checked clef).  seen: clef_witnesses() with `confirmed`, else None."""
    confirmed = clef_confirmed(homr, sid, seen) if seen is not None and homr is not None else None
    clef, src = staff_clef(told, start, own, homr, mode, checked, starts, confirmed)
    clef0 = staff_clef(told, start, own, homr, mode)[0] if checked else None
    why = clef_unchecked(start, starts, homr, confirmed) \
        if checked and src not in ("homr", "told", "carried") else None
    return clef, src, clef0, confirmed, why


def line_starts(path):
    """Whether homr wrote line starts into a page's layout (--line-starts: every staff has a
    "start"): True / False; None without a readable layout.  A farm job gets the layout files
    that lie beside its page images (omrpipe reader.task_args, the page-job scripts ship them);
    they have line starts only where homr ran with --line-starts.  Only True lets
    --checked-clef take homr's clef (staff_clef)."""
    try:
        with open(path, encoding="utf-8") as f:
            lay = json.load(f)
    except (OSError, ValueError):
        return None
    staffs = [st for system in lay.get("systems", []) for st in system.get("staffs", [])]
    return bool(staffs) and all(st.get("start") is not None for st in staffs)


def layout_starts(path):
    """homr's staffs of a page with their line starts (--line-starts): ([(xs, ys of the centre
    line, start, staff space)], None), or (None, why): "no_layout" (no readable layout file),
    "no_line_starts" (a staff without "start": homr ran without --line-starts), "no_staffs"."""
    try:
        with open(path, encoding="utf-8") as f:
            lay = json.load(f)
    except (OSError, ValueError):
        return None, "no_layout"
    out = []
    for system in lay.get("systems", []):
        for st in system.get("staffs", []):
            if st.get("start") is None:
                return None, "no_line_starts"
            lines = st.get("lines") or []
            for g in range(0, len(lines) - 4, 5):
                mid = sorted(lines[g + 2])
                if len(mid) >= 2:
                    out.append(([float(p[0]) for p in mid], [float(p[1]) for p in mid], st["start"],
                                float(st.get("space") or 20.0)))
    return (out, None) if out else (None, "no_staffs")


KEY_SHARPS = "FCGDAEB"


def key_steps(k1, k2):
    """the steps two key signatures (fifths) alter differently."""
    def alt(k):
        return {s: 1 for s in KEY_SHARPS[:k]} if k > 0 else \
            {s: -1 for s in KEY_SHARPS[::-1][:-k]} if k < 0 else {}
    a, b = alt(k1), alt(k2)
    return {s for s in "CDEFGAB" if a.get(s, 0) != b.get(s, 0)}


def key_doubt(bar, staffs):
    """+keyd: the key of the bar's line is in doubt when homr's clef/key model reads another key
    signature at the line's start than the reading stands on (layout "start": "key" against
    "read"."key").  The readers take the key from homr, so they share a wrong one and confirm the
    bar (Taizé m133: reading one flat, model none; the B's a semitone low, accepted by three
    readers).  The line start of a bar: the layout staff nearest to its notes.
    -> (doubt, status).  status "ok": checked, the keys agree (doubt None); "doubt": doubt =
    {"key", "read", "p", "hit": a note of the bar stands on a step the two keys alter
    differently, "system": the reading's key was set against the model by the system's other
    staffs (homr's key guard)}; "not_checked:WHY": nothing to compare (doubt None): why (a
    string in place of staffs: layout_starts' reason), no_notes (no placed note), no_staff (no
    layout staff near the notes), no_key (the start has no key or no model reading)."""
    if not staffs or isinstance(staffs, str):
        return None, "not_checked:" + (staffs or "no_layout")
    pts = [(float(n["x"]), float(n["y"])) for n in bar.get("notes", [])
           if n.get("x") is not None and n.get("y") is not None]
    if not pts:
        return None, "not_checked:no_notes"
    mx = sum(p[0] for p in pts) / len(pts)
    best = None
    for xs, ys, start, space in staffs:
        if not xs[0] - 3 * space <= mx <= xs[-1] + 3 * space:
            continue
        d = abs(sum(p[1] - float(np.interp(p[0], xs, ys)) for p in pts) / len(pts))
        if best is None or d < best[0]:
            best = (d, start, space)
    if best is None or best[0] > 6 * best[2]:
        return None, "not_checked:no_staff"
    start = best[1]
    read = start.get("read") or {}
    if read.get("key") is None or start.get("key") is None:
        return None, "not_checked:no_key"
    if read["key"] == start["key"]:
        return None, "ok"
    steps = key_steps(read["key"], start["key"])
    return {"key": start["key"], "read": read["key"], "p": read.get("key_p"),
            "hit": any(n.get("step") in steps for n in bar.get("notes", []) if not n.get("rest")),
            "system": bool(start.get("key_against_system"))}, "doubt"


def layout_keys(path):
    """The line starts of a page layout with their place in the system, for the key witnesses:
    -> ([{"xs", "ys", "space", "start", "system", "grand"}], None) or (None, why) as layout_starts."""
    try:
        with open(path, encoding="utf-8") as f:
            lay = json.load(f)
    except (OSError, ValueError):
        return None, "no_layout"
    out = []
    for si, system in enumerate(lay.get("systems", [])):
        ti = -1
        for st in system.get("staffs", []):
            if st.get("start") is None:
                return None, "no_line_starts"
            lines = st.get("lines") or []
            for g in range(0, len(lines) - 4, 5):
                ti += 1
                mid = sorted(lines[g + 2])
                if len(mid) >= 2:
                    out.append({"xs": [float(p[0]) for p in mid], "ys": [float(p[1]) for p in mid],
                                "space": float(st.get("space") or 20.0), "start": st["start"],
                                "system": si, "staff": ti, "grand": bool(st.get("grand"))})
    return (out, None) if out else (None, "no_staffs")


def key_witness(bar, staffs):
    """What homr's side knows about the key signature of the bar's line (INKMAP_KEY_RECORD, +keyw):
    {"key": the key the reading stands on at the line's start, "read" / "p": homr's clef/key model on
    that line start, "brace": [[key, read, p], ...] the same of the other staves of the line's brace
    (a piano system prints one key signature on both staves), "near": the same of this staff's line
    in the system before and after on the page (systems of the same size), "system": the keys of the reading on
    the system's other staves, "at": [system, staff line of the system] in the layout} or None (no
    layout, no placed note, no staff near the notes)."""
    if not staffs or isinstance(staffs, str):
        return None
    pts = [(float(n["x"]), float(n["y"])) for n in bar.get("notes", [])
           if n.get("x") is not None and n.get("y") is not None]
    if not pts:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    best = None
    for i, st in enumerate(staffs):
        xs, ys, space = st["xs"], st["ys"], st["space"]
        if not xs[0] - 3 * space <= mx <= xs[-1] + 3 * space:
            continue
        d = abs(sum(p[1] - float(np.interp(p[0], xs, ys)) for p in pts) / len(pts))
        if best is None or d < best[0]:
            best = (d, i)
    if best is None or best[0] > 6 * staffs[best[1]]["space"]:
        return None
    me = staffs[best[1]]

    def trio(st):
        rd = st["start"].get("read") or {}
        p = rd.get("key_p")
        return [st["start"].get("key"), rd.get("key"), None if p is None else round(float(p), 4)]
    k, r, p = trio(me)
    others = [st for j, st in enumerate(staffs) if j != best[1] and st["system"] == me["system"]]
    size = Counter(st["system"] for st in staffs)
    near = [st for st in staffs if abs(st["system"] - me["system"]) == 1 and st["staff"] == me["staff"]
            and size[st["system"]] == size[me["system"]]]
    return {"key": k, "read": r, "p": p, "at": [me["system"], me["staff"]],
            "brace": [trio(st) for st in others if st["grand"]] if me["grand"] else [],
            "near": [trio(st) for st in near],
            "system": sorted({st["start"].get("key") for st in others
                              if st["start"].get("key") is not None})}


KEYW_P = 0.9        # +keyw: the clef/key model counts as a witness of a key from this probability


def bar_start(bar, staffs):
    """+clefw: the line start ("start" of the layout) of the staff a bar stands on, None without one"""
    kw = key_witness(bar, staffs)
    if kw is None:
        return None
    return next(st["start"] for st in staffs if [st["system"], st["staff"]] == kw["at"])


def save_maps(cf, cls):
    """write a page's class maps to the cache in one step: another job on the same page sees the whole file or none
    (mkstemp: jobs in containers can have the same process id)"""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(cf) or ".", prefix=os.path.basename(cf) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, cls=cls)
        os.chmod(tmp, 0o644)
        os.replace(tmp, cf)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def lift_records(man, outs, lifts, clef_starts):
    """What the vote's lifts need (vote_lifts), written into the readers' outputs: +sysfill "sys_fill" and
    +clefw "clef_wit" on M9's bars, +ctie "homr_tc" on every reader's bar.  clef_starts: bar_start of
    every bar."""
    from . import vote_lifts as L
    m9 = outs["m9"]["bars"]
    bars = L.bars_of(man)
    if "sysfill" in lifts:
        for k, v in L.system_fills(man, homr_bar).items():
            if k in m9:
                m9[k]["sys_fill"] = v
    if "ctie" in lifts:
        first = L.next_first(man, homr_bar)
        for k, (b, _image) in bars.items():
            ops = [e for o in outs.values() for e in (o["bars"].get(k), (o["bars"].get(k) or {}).get("clefw")) if e]
            ops += [e["mpick"] for e in ops if (e.get("mpick") or {}).get("reading_t")]
            key = homr_bar_ties(b["notes"])
            if key != ("R",):
                L.tie_verdicts(ops, key, homr_bar(b["notes"])[1], first.get(k))
    if "clefw" in lifts:
        for k, e in m9.items():
            if not any("clefw" in (o["bars"].get(k) or {}) for o in outs.values()):
                continue
            start = clef_starts.get(k)
            read = (start or {}).get("read") or {}
            lines = {}
            for name, o in outs.items():
                own = (o["bars"].get(k) or {}).get("ctx_line")
                if name != "head":
                    lines[name] = own.rsplit("/", 1)[0] if own else None
            e["clef_wit"] = L.clef_verdict(
                CLEF.get(bars[k][0].get("clef")),
                start and {"state": start.get("state"), "read": CLEF.get(read.get("clef")),
                           "p": read.get("clef_p"), "against_second": start.get("against_second")}, lines)


def key_verdict(kw, lines, steps):
    """+keyw: is the key the bar's reading stands on confirmed by a witness of its own?  kw: key_witness(),
    lines: {"m9": key, "v4": key} the keys the two sequence readers read on the line themselves (their
    pitches stand on homr's key, their own reading of the signature is not used otherwise), steps: the
    steps of homr's notes in the bar.  Measured on 1,238 line starts with a verified key (work/round6):
    the model at p >= 0.9 is right on 1,205 of 1,212, below on 18 of 26; M alone on 89 %, v4 on 90 %.
    Confirmed: the model reads the key at p >= KEYW_P; or both readers read it; or, where the model
    does not read another key at p >= KEYW_P: one reader reads it, or the line stands on the same key
    as its brace partner ("brace") or as its own line in the system before or after ("near") and the
    model reads that key there at p >= KEYW_P (one signature for a brace; a part keeps its signature
    from line to line).
    -> kw with "lines", "confirmed" (the witnesses that read the key), "state" ok / doubt, and for
    doubt "cand" (the other keys read: model, brace partner's model and key, the readers) and "hit" (a
    note of the bar stands on a step the key and a candidate alter differently; without a candidate:
    the bar has a note)."""
    k, p = kw.get("key"), kw.get("p") or 0.0
    model = kw.get("read") == k and p >= KEYW_P
    against = kw.get("read") is not None and kw.get("read") != k and p >= KEYW_P
    rd = sorted(n for n in ("m9", "v4") if n in lines and lines[n] == k)
    more = [w for w in ("brace", "near")
            if any(bk == k and br == k and (bp or 0.0) >= KEYW_P for bk, br, bp in kw.get(w) or [])]
    ok = k is not None and (model or len(rd) == 2 or (bool(rd or more) and not against))
    out = dict(kw, lines={n: lines.get(n) for n in ("m9", "v4")},
               confirmed=(["model"] if model else []) + rd + more, state="ok" if ok else "doubt")
    if not ok:
        cand = {kw.get("read"), lines.get("m9"), lines.get("v4")}
        for bk, br, _bp in kw.get("brace") or []:
            cand |= {bk, br}
        cand = sorted(c for c in cand if c is not None and c != k)
        out["cand"] = cand
        out["hit"] = any(s in key_steps(k or 0, c) for c in cand for s in steps) if cand else bool(steps)
    return out


def no_start(out):
    """Bars of lines without clef and without a carried one, and of lines whose clef is in
    doubt, are open: not "agrees"."""
    for b in out["bars"].values():
        why = OPEN_START.get((b.get("start") or {}).get("state"))
        if why and b.get("agrees"):
            b["agrees"] = False
            b["why"] = why
    return out
# INKMAP_KEY_RECORD=1: every reader's bar says the key the reader read on its line ("key_line"), for
# the key witness measurements (round 6); off: the output is unchanged
KEY_RECORD = os.environ.get("INKMAP_KEY_RECORD", "") not in ("", "0", "off")
# INKMAP_OPEN_RECORD=1 (vote_lifts): record what +sysfill, +ctie and +clefw need, whatever the rule, so that
# one reading can be voted with and without them; off and without the flags: the output is unchanged
OPEN_RECORD = os.environ.get("INKMAP_OPEN_RECORD", "") not in ("", "0", "off")
# INKMAP_MPICK_RECORD=1 (strand metrepick): M's metre pick ("mpick" per bar, metre_pick) whatever the rule, so that
# one reading can be voted with and without +mpick, or the pick shown as a suggestion on open bars
MPICK_RECORD = os.environ.get("INKMAP_MPICK_RECORD", "") not in ("", "0", "off")
NEAR = 5.0                 # a bar's notes within this many staff spaces of a staff
MATCH = 4.0                # a found staff and a homr staff: centres this close (spaces);
                           # staffs of a system lie 7 or more spaces apart, centre to centre


def sha256(path):
    if path.startswith("graph:"):           # the learned notation graph (graph_read)
        path = path[6:]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def has_onsets(man):
    """True where the manifest gives a note's onset ("onset": quarters from the start of the
    bar, the reading's own timing; omr-service's assemble writes it since 23 Dec 2026)."""
    return any(n.get("onset") is not None for part in ("pages", "empty")
               for page in man.get(part, ()) for b in page["bars"] for n in b["notes"])


def _timed(notes):
    """(onset, note) of a bar's manifest notes. A note with an "onset" stands there (the
    reading's own timing): a second voice that enters inside the bar is not moved to its first
    beat. Without one (manifests before 23 Dec 2026) the onsets run per voice in manifest
    order and a chord note shares the onset of the note before it, as always.  Also the
    bar's length in quarters: the latest end of a voice."""
    cur, last, out = defaultdict(Fraction), {}, []
    for n in notes:
        v, du = n.get("voice") or "1", Fraction(n["dur"])
        if n.get("onset") is not None:
            on = Fraction(n["onset"])
            cur[v] = max(cur[v], on + du)
        elif n.get("chord") and v in last:
            on = last[v]
        else:
            on = cur[v]
            cur[v] = on + du
        last[v] = on
        out.append((on, n))
    return out, max(cur.values(), default=Fraction(0))


def homr_bar(notes):
    """manifest notes of a bar -> (key, length in quarters): key = sorted
    tuple of (onset, midi, dur) of the notes, ("R",) without any; the onsets
    are the manifest's where it gives them, else they run per voice (_timed)."""
    timed, length = _timed(notes)
    out = []
    for on, n in timed:
        if not n.get("rest") and n.get("step"):
            midi = 12 * (n["octave"] + 1) + STEP[n["step"]] + (n.get("alter") or 0)
            out.append((on, midi, Fraction(n["dur"])))
    return (tuple(sorted(set(out))) or ("R",)), length


def voices_end(notes, q):
    """does every voice of a manifest bar end at q (homr_bar's length is that of the longest one)?"""
    end = {}
    for on, n in _timed(notes)[0]:
        v = str(n.get("voice") or "1")
        end[v] = max(end.get(v, 0), on + Fraction(n["dur"]))
    return bool(end) and all(x == q for x in end.values())


def part_lengths(man):
    """{part: Counter of homr's bar lengths in quarters} of a manifest; the most common one is
    the part's usual bar length (the valid fill)."""
    lengths = defaultdict(Counter)
    for page in man["pages"]:
        for b in page["bars"]:
            lengths[b["id"].split("/")[0]][homr_bar(b["notes"])[1]] += 1
    return lengths


def homr_fills(man):
    """reader_vote +fill: {bar id: "ok" / "under" / "over" / None} of homr's own bars against
    their part's usual bar length; None for a bar without notes (its rest has the bar's length
    by convention, no opinion)."""
    from .reader_vote import homr_fill
    usual = {p: c.most_common(1)[0][0] for p, c in part_lengths(man).items()}
    out = {}
    for page in man["pages"]:
        for b in page["bars"]:
            key, length = homr_bar(b["notes"])
            out[b["id"]] = homr_fill(None if key == ("R",) else length, usual.get(b["id"].split("/")[0]))
    return out


VFILL_MIN = 3        # +vfill: at least this many other staffs with notes in the same bar of the system


def system_fills(man, least=VFILL_MIN):
    """reader_vote +vfill: {bar id: "ok" / "under" / "over" / None} of homr's bars against the same bar of
    the other staffs (the ids agree behind the part): their common length, when at least `least` of them
    and more than half of those with notes have it.  None: no such length, or a bar without notes."""
    from .reader_vote import homr_fill
    length, same = {}, defaultdict(dict)
    for page in man["pages"]:
        for b in page["bars"]:
            key, q = homr_bar(b["notes"])
            length[b["id"]] = None if key == ("R",) else q
            if key != ("R",):
                part, place = b["id"].split("/", 1)
                same[place][part] = q
    out = {}
    for k, q in length.items():
        part, place = k.split("/", 1)
        c = Counter(v for p, v in same[place].items() if p != part)
        usual, n = min(c.items(), key=lambda x: (-x[1], x[0])) if c else (None, 0)
        out[k] = homr_fill(q, usual if n >= least and 2 * n > sum(c.values()) else None)
    return out


TUPL_MIN = 3         # +tupl: at least this many other staffs with notes have one length in this bar of the system ...
TUPL_OWN = 4         # ... and this many times as many as have homr's length


def tuplet_values(notes):
    """per voice of a manifest bar what a triplet could stand in for: the length of every three equal values in a
    row (one of them may be a rest) and of every dotted note (a tremolo of three or six written as one note)."""
    voices = defaultdict(dict)
    for on, n in _timed(notes)[0]:
        v, has = voices[n.get("voice") or "1"], not n.get("rest")
        if on not in v or (has and not v[on][1]):
            v[on] = (Fraction(n["dur"]), has)
    out = {}
    for name, v in voices.items():
        ons, i, got = sorted(v), 0, []
        while i < len(ons):
            d, has = v[ons[i]]
            three = ons[i:i + 3]
            if len(three) == 3 and all(v[o][0] == d for o in three) and three[1] == three[0] + d \
                    and three[2] == three[1] + d and sum(v[o][1] for o in three) >= 2:
                got.append(3 * d)
                i += 3
                continue
            if has and d.numerator == 3:
                got.append(d)
            i += 1
        out[name] = got
    return out


def other_lengths(man):
    """{bar id: (homr's length of the bar, Counter of the lengths of the same bar in the system's other staffs)}, bars
    with notes only."""
    length, same = {}, defaultdict(Counter)
    for page in man["pages"]:
        for b in page["bars"]:
            key, q = homr_bar(b["notes"])
            if key != ("R",):
                length[b["id"]] = q
                same[b["id"].split("/", 1)[1]][q] += 1
    return {k: (q, same[k.split("/", 1)[1]] - Counter([q])) for k, q in length.items()}


def system_length(q, others):
    """the length of a bar in the system's other staffs where it is clear and not homr's q: at least TUPL_MIN staffs and
    more than half share it, few have homr's; None else."""
    if not others:
        return None
    usual, n = min(others.items(), key=lambda x: (-x[1], x[0]))
    ok = n >= TUPL_MIN and 2 * n > sum(others.values()) and (usual.denominator == 1 or usual == Fraction(3, 2))
    return usual if ok and (q == usual or TUPL_OWN * others[q] <= n) else None


def tuplet_over(man):
    """reader_vote +tupl: {bar id: [homr's length, the system's] / False / None}: homr's bar is longer than the
    same bar of the other staffs by exactly what triplets take away from its notes (a third of some groups of
    tuplet_values()), and its last note ends beyond that length.  None: no clear length of the system."""
    out = {b["id"]: None for page in man["pages"] for b in page["bars"]}
    bars = {b["id"]: b["notes"] for page in man["pages"] for b in page["bars"]}
    for k, (q, others) in other_lengths(man).items():
        usual = system_length(q, others)
        if usual is None:
            continue
        out[k] = False
        if q <= usual or max(on + d for on, _, d in homr_bar(bars[k])[0]) <= usual:
            continue
        for got in tuplet_values(bars[k]).values():
            sums = {Fraction(0)}
            for x in got:
                sums |= {x + y for y in sums}
            if 3 * (q - usual) in sums:
                out[k] = [str(q), str(usual)]
    return out


def dot_hole(notes):
    """[onset, value, the short note's value] where a double dot was read as one dot, None else: in one voice a dotted value (a rest
    too) is followed by a note of a sixth of it (dotted eighth and 32nd), and nothing starts or ends where the two would end with
    a second dot.  With two short notes, or one and two shorter ones, something does."""
    voices = defaultdict(set)
    for on, n in _timed(notes)[0]:
        voices[n.get("voice") or "1"].add((on, Fraction(n["dur"]), bool(n.get("rest"))))
    for name in sorted(voices):
        v = voices[name]
        short = {(on, d) for on, d, rest in v if not rest}
        edges = {x for on, d, _ in v for x in (on, on + d)}
        for on, d, _ in sorted(v):
            if d.numerator == 3 and (on + d, d / 6) in short and on + d * Fraction(4, 3) not in edges:
                return [str(on), str(d), str(d / 6)]
    return None


def dot_holes(man):
    """reader_vote +ddot: {bar id: dot_hole() / False}, None for a bar without notes."""
    return {b["id"]: None if homr_bar(b["notes"])[0] == ("R",) else dot_hole(b["notes"]) or False
            for page in man["pages"] for b in page["bars"]}


def half_bars(man):
    """reader_vote +halfb: {bar id: [homr's length, the system's] / False / None}: homr's bar has exactly half the
    length of the same bar of the other staffs.  None: no clear length of the system."""
    out = {b["id"]: None for page in man["pages"] for b in page["bars"]}
    for k, (q, others) in other_lengths(man).items():
        usual = system_length(q, others)
        if usual is not None:
            out[k] = [str(q), str(usual)] if 0 < 2 * q == usual else False
    return out


def reader_keys(mm, shift=0):
    k = tuple(sorted({(Fraction(e[0]), e[1] + shift, Fraction(e[2])) for e in mm
                      if e[1] is not None}))
    return k or ("R",)


def homr_bar_ties(notes):
    """--vote: homr_bar's key with the ties: sorted tuple of (onset, midi, dur, tied to the next
    note); a bar's last note tied into the next bar carries its tie ("tie" of a manifest note
    is the tie's start, as norm.py's and reader_tokens.to_voices's tie flag)."""
    out = []
    for on, n in _timed(notes)[0]:
        if not n.get("rest") and n.get("step"):
            midi = 12 * (n["octave"] + 1) + STEP[n["step"]] + (n.get("alter") or 0)
            out.append((on, midi, Fraction(n["dur"]), bool(n.get("tie"))))
    return tuple(sorted(set(out))) or ("R",)


def reader_keys_ties(mm, shift=0):
    """--vote: reader_keys with the tie flag of every note (to_voices: tied to the next note)."""
    k = tuple(sorted({(Fraction(e[0]), e[1] + shift, Fraction(e[2]), bool(e[3])) for e in mm
                      if e[1] is not None}))
    return k or ("R",)


def text_ties(key):
    """--vote: text() with "~" after a note tied to the next one."""
    if key == ("R",):
        return "R"
    return " ".join(f"{float(o):g}:{p}/{float(d):g}" + ("~" if t else "") for o, p, d, t in key)


def text(key):
    if key == ("R",):
        return "R"
    return " ".join(f"{float(o):g}:{p}/{float(d):g}" for o, p, d in key)


def align(reading, template, gap=0.7):
    """idx[j] = index in reading of template bar j, or None (as
    reader_eval.align_sets: a pair costs 1 - |common| / |all| notes)."""
    def dist(x, y):
        if x == y:
            return 0.0
        sx, sy = set(x), set(y)
        return 1.0 - len(sx & sy) / max(1, len(sx | sy))
    n, m = len(reading), len(template)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, arg = inf, None
            if i and j:
                c = cost[i - 1][j - 1] + dist(reading[i - 1], template[j - 1])
                if c < best:
                    best, arg = c, "M"
            if i and cost[i - 1][j] + gap < best:
                best, arg = cost[i - 1][j] + gap, "I"
            if j and cost[i][j - 1] + gap < best:
                best, arg = cost[i][j - 1] + gap, "D"
            cost[i][j], back[i][j] = best, arg
    idx = [None] * m
    i, j = n, m
    while i or j:
        if back[i][j] == "M":
            idx[j - 1] = i - 1
            i, j = i - 1, j - 1
        elif back[i][j] == "I":
            i -= 1
        else:
            j -= 1
    return idx


ALIGN_TOL = 0.5            # --align-check: the centre of the reading's bar may lie this many
#                            staff spaces outside the reader's bar and still be at its place
#                            ("place": recorded, and it keeps an ambw word; it is no veto)


def align_notes(reading, template, idx, gap=0.7):
    """--align-check: what the content alignment (align) leaves undecided.  Per template bar j
    a dict of flags:
    amb: another alignment of the same cost pairs bar j with another reader bar or with none
      (a row of equal bars where one side has a bar more: which one is extra is not known);
    ambw: such an alternative gives bar j another word (another reading, or none);
    slid: bar j is paired, and the alignment drops a reader bar before it and a template bar
      after it or the other way round: every pair in between lies one place off on one side
      (two differing bars cost more than two gaps, so a row of equal bars slides onto the
      neighbours' places: Ricordi m. 1 S 43, 24 Dec 2026);
    run: bar j is paired with a reader bar that stands in a row of two or more equal reader
      bars, and a dropped bar (of either side) lies inside the row or next to it, pairs that
      differ counted as no hold: the row may stand one place off and still agree (the reader
      reads X G G G, the reading G G G and misses the last bar: its wrong first G meets the
      reader's second bar); run_n: the same for a row of bars with notes (not of rests)."""
    def dist(x, y):
        if x == y:
            return 0.0
        sx, sy = set(x), set(y)
        return 1.0 - len(sx & sy) / max(1, len(sx | sy))
    n, m = len(reading), len(template)
    inf = float("inf")
    fw = [[inf] * (m + 1) for _ in range(n + 1)]
    bw = [[inf] * (m + 1) for _ in range(n + 1)]
    fw[0][0] = bw[n][m] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i and j:
                fw[i][j] = min(fw[i][j], fw[i - 1][j - 1] + dist(reading[i - 1], template[j - 1]))
            if i:
                fw[i][j] = min(fw[i][j], fw[i - 1][j] + gap)
            if j:
                fw[i][j] = min(fw[i][j], fw[i][j - 1] + gap)
    for i in range(n, -1, -1):
        for j in range(m, -1, -1):
            if i < n and j < m:
                bw[i][j] = min(bw[i][j], bw[i + 1][j + 1] + dist(reading[i], template[j]))
            if i < n:
                bw[i][j] = min(bw[i][j], bw[i + 1][j] + gap)
            if j < m:
                bw[i][j] = min(bw[i][j], bw[i][j + 1] + gap)
    total, eps = fw[n][m], 1e-9
    lone_r = sorted(set(range(n)) - {i for i in idx if i is not None})
    lone_t = [j for j in range(m) if idx[j] is None]
    # the alignment as a row of steps in order: a pair (hold: its bars are equal) or a dropped bar
    steps, at, i = [], {}, 0
    for j in range(m):
        if idx[j] is None:
            steps.append("gap")
            continue
        steps += ["gap"] * (idx[j] - i)
        at[j] = len(steps)
        steps.append("hold" if reading[idx[j]] == template[j] else "pair")
        i = idx[j] + 1
    steps += ["gap"] * (n - i)
    by_i = {i0: j for j, i0 in enumerate(idx) if i0 is not None}
    out = []
    for j in range(m):
        opts = {i for i in range(n)
                if fw[i][j] + dist(reading[i], template[j]) + bw[i + 1][j + 1] <= total + eps}
        if any(fw[i][j] + gap + bw[i][j + 1] <= total + eps for i in range(n + 1)):
            opts.add(None)
        i0 = idx[j]
        amb = opts != {i0}
        ambw = any(o is None or i0 is None or reading[o] != reading[i0] for o in opts - {i0})
        slid = i0 is not None and (
            (any(i < i0 for i in lone_r) and any(t > j for t in lone_t)) or
            (any(t < j for t in lone_t) and any(i > i0 for i in lone_r)))
        run = False
        if i0 is not None:
            r0 = r1 = i0
            while r0 > 0 and reading[r0 - 1] == reading[i0]:
                r0 -= 1
            while r1 + 1 < n and reading[r1 + 1] == reading[i0]:
                r1 += 1
            if r1 > r0:
                ps = [at[by_i[k]] for k in range(r0, r1 + 1) if k in by_i]
                p0, p1 = min(ps), max(ps)
                run = "gap" in steps[p0:p1 + 1] or any(k in lone_r for k in range(r0, r1 + 1))
                for q, step in ((p0 - 1, -1), (p1 + 1, 1)):
                    while 0 <= q < len(steps) and steps[q] == "pair":
                        q += step
                    run = run or (0 <= q < len(steps) and steps[q] == "gap")
        out.append({"amb": amb, "ambw": ambw, "slid": slid, "run": run,
                    "run_n": run and reading[i0] != ("R",)})
    return out


def unplaced_word(fl, place, mode):
    """--align-check: is a reader's word for a bar not known to come from the reader's bar at
    that place?  fl: the bar's flags of align_notes; place: "ok" / "off" / None.  narrow: a slid
    pair; else also a row of equal bars with notes next to a dropped bar, and a word that an
    equal-cost alternative changes unless its place is ok: there the place alone withdraws
    nothing.  place: also a word whose place is off, and without a place any undecided pair."""
    if mode == "narrow":
        return bool(fl["slid"])
    loose = bool(fl["slid"] or fl["run_n"] or (fl["ambw"] and place != "ok"))
    if mode == "place":     # the place as a veto too, and any undecided pairing without a place
        return loose or place == "off" or (place is None and bool(fl["amb"]))
    return loose


def bar_spans(maps, n_all, gbars=None):
    """--align-check: the place of every bar of a reading along its strip, [(x0, x1)] in strip
    pixels, or None.  The graph reader's bars are the detector's segments (gbars); a token
    reader's bars have a place where the detector shows as many barlines as the reading has
    bars (as ink_heads.head_counts: the final barline may be missing)."""
    if gbars is not None:
        return [tuple(b["x"]) for b in gbars] if len(gbars) == n_all else None
    from .reader_unexplained import bar_edges
    edges = list(bar_edges(maps.argmax(0), maps.shape[1] / 16))
    if len(edges) not in (n_all, n_all - 1):
        return None
    cuts = [0] + edges + [maps.shape[2]]
    return [(int(cuts[b]), int(cuts[b + 1])) for b in range(n_all)]


LEDGER_FIT = 0.75    # +lfit: staff spaces a head may stand off the height of its pitch


def ledger_mismatch(bar, cls, found, sp, dbg=None, fit=None, off=None):
    """--ledger-check: does a note of the reading's bar stand off the staff with
    another number of ledger lines than the detector shows?  Per note with a
    pitch off the staff (staff position p > 8 or < 0 in the bar's clef; 0 = bottom
    line): needed lines (p - 8) // 2 above, -p // 2 below; seen = runs of ledger
    pixels (class 17) in the rows between the staff edge and the head, beside the
    head (0.45-1 space left or right of its centre: a line through the head is
    head pixels).  Measured 16 Dec 2026 on agreed bars: BWV held-out 16 of 1,048
    flagged, 2 of the 3 wrong (a head just above the staff and one on a ledger
    line, both read one step high by homr and both readers); Ricordi m. 1/2/12
    2 of 547 (none wrong left there)."""
    clef = CLEF.get(bar.get("clef"))
    if clef is None or not found:
        return False
    led = cls == 17
    bad = False
    for n in bar["notes"]:
        if n.get("rest") or not n.get("step") or n.get("x") is None:
            continue
        p = n["octave"] * 7 + "CDEFGAB".index(n["step"]) - T.CLEF_BOTTOM[clef]
        if 0 <= p <= 8:
            continue
        need = (p - 8) // 2 if p >= 10 else ((-p) // 2 if p <= -2 else 0)
        x, y = n["x"], n["y"]
        k = int(np.argmin([abs(staff_y(st, x) - y) if st[0] - 2 * sp <= x <= st[1] + 2 * sp
                           else float("inf") for st in found]))
        c = staff_y(found[k], x)
        if fit is not None and abs(y - (c - (p - 4) * sp / 2)) > fit * sp:
            # +lfit: the head does not stand where its pitch is in the bar's clef on this staff
            # (a note nearer to a neighbour staff of a full score, a clef the manifest bar does
            # not name, an octave clef): the rows looked at are not its ledger lines.  No opinion.
            # off (a list): how far each such head stands off, in staff spaces (the bar's
            # "ledger_off": what the check did not look at, and why)
            if off is not None:
                off.append(round(abs(y - (c - (p - 4) * sp / 2)) / sp, 2))
            continue
        ya, yb = (int(y - 0.3 * sp), int(c - 2.5 * sp)) if p > 8 else \
            (int(c + 2.5 * sp), int(y + 0.3 * sp))
        rows = led[max(0, ya):min(cls.shape[0], yb + 1)]
        lft = rows[:, max(0, int(x - sp)):max(1, int(x - 0.45 * sp))]
        rgt = rows[:, int(x + 0.45 * sp):int(x + sp) + 1]
        seen, prev = 0, False
        if lft.size and rgt.size:
            for v in (lft.sum(1) >= 3) | (rgt.sum(1) >= 3):
                seen += bool(v) and not prev
                prev = bool(v)
        if dbg is not None:
            dbg.append({"p": int(p), "need": int(need), "seen": int(seen),
                        "l": [int(v) for v in lft.sum(1)] if lft.size else [],
                        "r": [int(v) for v in rgt.sum(1)] if rgt.size else [],
                        "x": round(float(x), 1), "y": round(float(y), 1), "c": round(float(c), 1),
                        "sp": round(float(sp), 2)})
        if seen != need:
            bad = True
            if dbg is None:
                return True
    return bad


def shift_rows(xin, dy):
    """the strip input moved dy rows down (up for dy < 0); the rows moved in are
    paper (map channel 0 = paper, every other channel 0)."""
    import torch
    out = torch.roll(xin, dy, 1)
    sl = slice(0, dy) if dy > 0 else slice(dy, None)
    out[:, sl] = 0
    out[0, sl] = 1.0
    return out


def fit_width(xin):
    """A strip wider than the readers were trained on (D.MAX_W), squeezed to that width: on a cut
    strip the end of the line gets no reading, and on the full width the readers stop early too."""
    if xin.shape[2] <= D.MAX_W:
        return xin
    import torch
    return torch.nn.functional.interpolate(xin[None].float(), size=(xin.shape[1], D.MAX_W),
                                           mode="bilinear", align_corners=False)[0].to(xin.dtype)


def size_groups(bars, found, sps, sp):
    """[(staff space, its bars, its staves)]: every bar with the staff size of the staff nearest to
    its notes.  One size on the page: one group of everything, as before there were two."""
    if len(set(sps)) < 2:
        return [(sp, bars, found)]
    out = {s: (s, [], [f for f, q in zip(found, sps) if q == s]) for s in dict.fromkeys([sp] + sps)}
    for b in bars:
        pts = [(n["x"], n["y"]) for n in b["notes"] if n.get("x") is not None]
        pts = [(n["x"], n["y"]) for n in b["notes"] if n.get("x") is not None and not n.get("rest")] or pts
        s = sp
        if pts:
            x, y = (float(np.median(v)) for v in zip(*pts))
            d = [abs(staff_y(st, x) - y) if st[0] - 2 * q <= x <= st[1] + 2 * q else float("inf")
                 for st, q in zip(found, sps)]
            if min(d) < float("inf"):
                s = sps[int(np.argmin(d))]
        out[s][1].append(b)
    return list(out.values())


def staff_y(st, x):
    return float(np.interp(x, st[2], st[3]))


def layout_staves(path):
    """homr's staffs of a page from its layout file: [(x0, x1, xs, ys)], the centre
    line (the third of five) as points; [] without the file."""
    try:
        with open(path, encoding="utf-8") as f:
            lay = json.load(f)
    except (OSError, ValueError):
        return None
    out = []
    for system in lay.get("systems", []):
        for st in system.get("staffs", []):
            lines = st.get("lines") or []
            for g in range(0, len(lines) - 4, 5):
                mid = sorted(lines[g + 2])
                if len(mid) < 2:
                    continue
                xs = [float(p[0]) for p in mid]
                ys = [float(p[1]) for p in mid]
                out.append((xs[0], xs[-1], xs, ys))
    return out


def match_staves(found, homr, sp, used=()):
    """(found staffs no homr staff matches and no bar of the reading was placed on
    (`used`: their indices), homr staffs no found one matches), each as a bbox
    [x0, y0, x1, y1] three staff spaces around the centre."""
    def centre(st, x):
        return float(np.interp(x, st[2], st[3]))

    def bbox(st):
        ys = [centre(st, st[0]), centre(st, st[1])]
        return [int(round(st[0])), int(round(min(ys) - 3 * sp)),
                int(round(st[1])), int(round(max(ys) + 3 * sp))]

    def near(a, b):
        lo, hi = max(a[0], b[0]), min(a[1], b[1])
        if hi <= lo:                       # no common columns
            return False
        x = (lo + hi) / 2
        return abs(centre(a, x) - centre(b, x)) <= MATCH * sp
    found_left = [bbox(f) for i, f in enumerate(found)
                  if i not in used and not any(near(f, h) for h in homr)]
    homr_left = [bbox(h) for h in homr if not any(near(h, f) for f in found)]
    return found_left, homr_left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--shift-check", type=int, default=0,
                    help="read every strip again moved N pixels up and down (a staff "
                         "space is 8); an agreed bar whose notes change is not agreed "
                         "(why shift; default 0: off)")
    ap.add_argument("--ink-report", choices=("on", "off"), default="off",
                    help="reader_unexplained per bar: 'ink' = reasons of detector ink the reading "
                    "does not account for (script_extra, dynamic_extra, breathe, ...), information "
                    "for a stronger reader; agreement unchanged.  Clone pages (M9): flags 41 of 131 "
                    "bars with signs outside the vocabulary, two voices or chords, and 18 %% of the "
                    "plain bars (lyrics, figures, hairpins), NBA strips 2.5 %%")
    ap.add_argument("--repair-bar-q", choices=("usual", "none"), default="usual",
                    help="the bar length --run-repair measures a bar by where the reading names "
                    "no metre (read gives the reader ctx:?, so every bar before a printed time "
                    "signature): usual = the part's usual bar length (homr's), when at least "
                    "%d %%%% of the part's bars have it; none = such bars are left alone (before "
                    "17 Dec 2026: the repairs acted only on staves with a printed time "
                    "signature, about 3 %%%% of them)" % round(100 * USUAL_SHARE))
    ap.add_argument("--run-repair", choices=("on", "off"), default="on",
                    help="ink_heads.repair_runs / repair_32nds: a repeated run one note short (one "
                    "more head in the detector, bar one run note short) gets the missing note; an "
                    "overfull bar that fills when exactly one choice of 16ths is halved gets them as "
                    "32nds (17 Dec 2026).  A bar is measured by the metre the reading names, else "
                    "by --repair-bar-q.  NBA heldout4 M9 read with ctx:? as here: 8 + 56 bars "
                    "repaired, 59 wrong -> right, none right -> wrong, all right 96.18 -> 97.37 %%")
    ap.add_argument("--head-check", choices=("on", "off"), default="on",
                    help="ink_heads: an agreed bar with a run of 3+ equal notes whose head count "
                    "the detector does not show (heads in the bar's strip columns) gets agrees "
                    "false, why 'heads' (17 Dec 2026; NBA held-out M9: 48 of 57 wrong-count bars "
                    "flagged at 0.6 %% of the right bars; default on)")
    ap.add_argument("--ledger-check", choices=("on", "off"), default="on",
                    help="an agreed bar with a note whose ledger lines the detector does "
                         "not see as its pitch needs is not agreed (why ledger; default on)")
    ap.add_argument("--confirm", default=CONFIRM_MODEL,
                    help="second reader: a bar agrees only when it agrees with homr too "
                         "(default reader v4; 'none': the first reader alone)")
    # detector v9gen2 (1 Dec 2026): one general detector (v5 + `--variants general` crops,
    # every crop its own style) instead of per-print ones; bench and BWV scans as v7old,
    # Ricordi reader right 591/676 (v7old 588/666), Requiem hollow heads 119/160 (v7old 33).
    ap.add_argument("--det", default=D.paths.model("synth", "model", "unet_det_N_v9gen2.pt"))
    ap.add_argument("--threads", type=int, default=4)
    # N3 (3 Dec 2026, re-baselined): the greedy decoder runs one token at a time on tiny
    # tensors; more threads only add synchronisation (1 thread 2.5x faster per staff than
    # 4) and change the probabilities in the 6th digit, so the reference outputs are now
    # those of 1 thread
    ap.add_argument("--decode-threads", type=int, default=1,
                    help="torch threads while the reader decodes (default 1; another "
                         "count changes conf in the 4th digit on a few bars)")
    # N3 (2 Dec 2026): the greedy decoder runs ~50 tiny OpenMP regions per token; with
    # libgomp's default spin-waiting a worker that is not on a CPU stalls every region
    # (farm jobs 30-120 min). Passive waiting gives the same bytes (same partitioning).
    ap.add_argument("--omp-wait", choices=("active", "passive"), default="passive",
                    help="OMP_WAIT_POLICY of torch's OpenMP pool (default passive)")
    ap.add_argument("--clef", choices=("own", "reading"), default="own",
                    help="clef and key for the reader's staff positions: its own reading "
                         "(default) or the reading's from the manifest")
    ap.add_argument("--checked-clef", choices=("off", "on", "confirmed"),
                    default=os.environ.get("INKMAP_CHECKED_CLEF", "off"),
                    help="with --clef own: a line that prints its clef and carries no mark in the "
                    "manifest is turned into pitches with homr's clef, checked by its clef model at "
                    "the line's start, instead of the reader's own (default: $INKMAP_CHECKED_CLEF, "
                    "else off).  Only for manifests made with the carry stage (homr --line-starts, "
                    "omrpipe carry): lines in doubt carry a mark there and keep the reader's own "
                    "clef, as do pages whose layout has no line starts and pages without a "
                    "readable layout (nothing was checked there).  Every bar then says its clef "
                    "source: 'ctx_src' (told / carried / homr / own / reading), 'ctx_own' (the "
                    "clef/key without the option), 'ctx_line' (the clef the reader read on this "
                    "line itself, null = none) and, where the line is not read with the checked "
                    "clef, why: 'ctx_unchecked' (mark:STATE / no_layout / no_line_starts / "
                    "no_homr_clef / unconfirmed / clefs_inside: the bars from the first clef change "
                    "inside the line on, by homr's reading; the checked clef is the one at the "
                    "line's start).  The key is the reading's already (--key).  "
                    "confirmed: homr's clef only where the job's independent readers (M9, v4, "
                    "graph) witness it on the line itself: at least one of them reads that clef at "
                    "this staff's start and none reads another one there (the graph reader's "
                    "'treble' without a clef found is no reading); else the reader's own as "
                    "without the option ('ctx_confirmed' per bar).  The clef model alone is no "
                    "witness (a bass clef of an old print read as alto with p 0.997, 26 Dec 2026), "
                    "nor is one reader against the others.  An unknown value is an error")
    ap.add_argument("--part-clefs", default=None,
                    help="the clef each part has by the work manifest, e.g. P1=G2,P5=C1: "
                         "used for that part instead of the reader's own clef or the "
                         "reading's (homr misreads old C clefs, the reader too)")
    ap.add_argument("--key", default="reading",
                    help="key signature (fifths): 'reading' (the reading's, default), 'own' "
                         "(the one the reader reads most often on the part's staves) or a "
                         "number, e.g. from the work manifest")
    # N3 (3 Dec 2026, re-baselined): the detector runs as its ONNX export (detector_onnx.py;
    # <det stem>.onnx next to the checkpoint, <det stem>.onnx.src = the sha256 of the
    # checkpoint it came from) in onnxruntime, a third less time than torch. Its class maps
    # differ from torch's in a few pixels (conf on 1-2 bars per job), so the runtime is in
    # the output and in the map cache's file names. Without a matching export the
    # checkpoint runs in torch (a note on stderr).
    ap.add_argument("--headread", default=None,
                    help="head reader model (headread_model.py, prototype of 20 Dec 2026): the bars "
                    "of every staff are the head reader's; clef, key and time come from the "
                    "--model reader's reading of the same strip.  A bar the head reader leaves "
                    "open has conf 0 and hr_open (the reason) in the output")
    ap.add_argument("--headread-rules", choices=("on", "off"), default="on",
                    help="the head reader's assembly rules (headread.assemble: tie rule and "
                    "full-bar rest rule); off = the model's own decisions")
    ap.add_argument("--headread-ties", choices=("auto", "pair", "flag", "flagpair"), default="auto",
                    help="the head reader's tie decision (headread.assemble ties): auto = the tie "
                    "partner head when the model has one (round 2), flagpair = whether a tie starts "
                    "from the tie flag, where it goes from the partner head")
    ap.add_argument("--headread-bars", choices=("auto", "all"), default="auto",
                    help="auto: the model's barline decision (round-2 models); all: every barline "
                    "candidate is a bar boundary (round 1)")
    ap.add_argument("--vote", default=None,
                    help="vote mode (reader_vote.py, round 2 of 20 Dec 2026): M9 (--model), v4 "
                    "(--confirm), the head reader (--vote-head) and the graph reader (--vote-graph) "
                    "each read every staff; per bar the rule decides accepted (agrees) or open "
                    "(why), with the agreeing readers, the reason and a confidence (vote).  RULE: "
                    "a preset (r0 = production, r1-r4, r0n) or 'ALL[;K:ANY]', e.g. "
                    "'homr,m9;1:v4,head@0.9,graph@0.9'; the readers' opinions are kept per bar, so "
                    "reader_vote rejudge applies another rule offline.  Head, ledger and fill "
                    "checks are the rule's vetoes (no separate pass)")
    ap.add_argument("--vote-head", default=None,
                    help="--vote: head reader model (headread_model; assembly by --headread-rules / "
                    "-ties / -bars)")
    ap.add_argument("--vote-graph", default=None, help="--vote: graph reader model (graph_read)")
    ap.add_argument("--align-check", choices=("off", "report", "on", "narrow", "place"),
                    default=os.environ.get("INKMAP_ALIGN_CHECK", "off"),
                    help="a reader's word for a bar must come from the reader's bar at that place "
                    "(default: $INKMAP_ALIGN_CHECK, else off = the content alignment alone).  Every "
                    "word gets an 'align' entry: what the alignment leaves undecided (align_notes: "
                    "amb, ambw, slid, run, run_n) and 'place' (ok / off: the centre of the reading's "
                    "bar lies in the reader's bar along the strip, by the detector's barlines or the "
                    "graph reader's segments; null: no place).  narrow: a word of a slid pair is "
                    "open with the reason 'unplaced'; on: also a word in a row of equal bars with "
                    "notes next to a dropped bar (run_n), and a word that an equal-cost alternative "
                    "changes (ambw) unless its place is ok; place: also a word whose place is off, "
                    "and without a place any undecided pair (amb); report: the entry only.  In "
                    "'on' the place is no veto: homr's note positions are too coarse for it (BWV "
                    "248 m. 1 BGA tenor: a bar's notes a bar's width off, the word right; "
                    "work/round4/align).  The check only withdraws words: in the vote a bar that "
                    "is open with the words as aligned stays open")
    ap.add_argument("--det-runtime", choices=("onnx", "torch"), default="onnx",
                    help="detector runtime: onnx (default; torch if there is no matching "
                         "export) or torch")
    ap.add_argument("--repair", choices=("off", "ddot"), default=os.environ.get("INKMAP_REPAIR", "off"),
                    help="ddot (needs a rule with +ddot): a bar left open for the hole of a double dot read as one gets "
                    "\"repair\", homr's bar with the hole filled, or why not (dot_repair.py); the bar stays open")
    ap.add_argument("--long-lines", choices=("cut", "squeeze"),
                    default=os.environ.get("INKMAP_LONG_LINES", "cut"),
                    help="lines wider than the readers' strip: cut at its end, or squeezed to its width")
    ap.add_argument("--staff-sizes", choices=("one", "two"),
                    default=os.environ.get("INKMAP_STAFF_SIZES", "one"),
                    help="two: also find the staves of a second size on the page")
    ap.add_argument("--cache", default=None,
                    help="directory for the detector's class maps (by image hash)")
    ap.add_argument("files", nargs="*",
                    help="page images and layout files, named only so that music-farm "
                         "uploads them")
    a = ap.parse_args()
    if a.vote:
        from .reader_vote import parse_rule
        vote_rule = parse_rule(a.vote)          # a bad rule fails before any reading
        lifts = {f for f in ("sysfill", "ctie", "clefw") if OPEN_RECORD or f in vote_rule.get("lifts", ())}
        key_record = KEY_RECORD or bool(vote_rule.get("keyw") or vote_rule.get("keyc")) or "sysfill" in lifts
        dots2 = DOTS2_RECORD or bool(vote_rule.get("dots2"))
        breve, fdot, vfill = (WRONGBARS_RECORD or bool(vote_rule.get(f)) for f in ("breve", "fdot", "vfill"))
        breve2 = bool(vote_rule.get("breve2"))
        hstem, tupl, halfb = (SHAREDERR_RECORD or bool(vote_rule.get(f)) for f in ("hstem", "tupl", "halfb"))
        ddot = bool(vote_rule.get("ddot"))
        mpick = MPICK_RECORD or bool(vote_rule.get("mpick"))
        clefin = bool(vote_rule.get("clefin"))
        keyin = bool(vote_rule.get("keyin"))
        if a.headread or a.model.startswith("graph:") or a.shift_check:
            ap.error("--vote reads M9 (--model), v4 (--confirm), --vote-head and --vote-graph; "
                     "not with --headread, --model graph: or --shift-check")
    elif a.vote_head or a.vote_graph:
        ap.error("--vote-head / --vote-graph need --vote")
    if a.repair == "ddot" and not (a.vote and vote_rule.get("ddot")):
        ap.error("--repair ddot needs a --vote rule with +ddot")
    if a.checked_clef not in ("off", "on", "confirmed"):
        # argparse does not check a default against the choices: an unknown $INKMAP_CHECKED_CLEF
        # ("", "0", "Confirmed") must not mean "on"
        ap.error(f"--checked-clef / $INKMAP_CHECKED_CLEF: {a.checked_clef!r} is not one of "
                 "off, on, confirmed")
    checked = a.checked_clef != "off" and a.clef == "own"
    confirm_clef = checked and a.checked_clef == "confirmed"
    told = {}
    for item in (a.part_clefs or "").split(","):
        if "=" in item:
            part, code = item.split("=", 1)
            if CLEF.get(code.strip()):
                told[part.strip()] = CLEF[code.strip()]
    # a model named relative to the work directory (INKMAP_WORK, or the shipped models/),
    # as a work manifest names them
    for name in ("model", "det") + (("confirm",) if a.confirm != "none" else ()) + \
            tuple(n for n in ("vote_head", "vote_graph") if getattr(a, n)):
        path = getattr(a, name)
        if path.startswith("graph:"):
            continue
        if not os.path.isabs(path) and not os.path.exists(path):
            setattr(a, name, D.paths.model(path))
    # the shipped models must be the files MODELS.json names (sha256)
    for name in ("model", "det", "confirm", "vote_head", "vote_graph", "headread"):
        path = getattr(a, name)
        if path and path != "none":
            D.paths.verify_model(path[6:] if path.startswith("graph:") else path)
    if a.vote and vote_rule.get("tie_over"):
        # +tieg / +tie2 take the M model as a witness of homr's ties: one trained with the ties
        # over barlines (reader_vote.TIE_TRAINED_M).  Said before any reading, not after it
        from .reader_vote import TIE_TRAINED_M
        if sha256(a.model) not in TIE_TRAINED_M:
            ap.error(f"--vote {a.vote}: +tieg / +tie2 need an M model trained with ties over "
                     f"barlines (reader_vote.TIE_TRAINED_M); {a.model} is not one of them.  "
                     "Take the rule without the flag for this model")
    # read when torch's libgomp loads (torch is imported below, not before)
    os.environ["OMP_WAIT_POLICY"] = a.omp_wait.upper()
    import time
    clock = defaultdict(lambda: [0.0, 0.0])      # phase -> [wall s, process cpu s]

    def tick(phase, t0):
        w, c = time.perf_counter(), time.process_time()
        clock[phase][0] += w - t0[0]
        clock[phase][1] += c - t0[1]
        return w, c
    t0 = time.perf_counter(), time.process_time()
    import cv2
    import torch
    from . import staffspace
    from .detector import load_model
    from .reader_model import load, strip_input
    from .reader_eval import read_strip, staff_bars, repair_fill
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(a.threads)
    torch.set_grad_enabled(False)
    n_dec = a.decode_threads
    with open(a.manifest, encoding="utf-8") as f:
        man = json.load(f)
    base = os.path.dirname(os.path.abspath(a.manifest))
    maps_memo = {}                      # image -> class maps, shared by both readers
    ledger_bad = {}                     # bar id -> a ledger-line mismatch (--ledger-check)
    ledger_fit = {}                     # +lfit: the same without the notes whose height does not fit
    veto_dbg = {"ledger": {}, "heads": {}}   # INKMAP_VETO_DEBUG=on: what the checks saw
    dots_ev = {}                        # +dots: bar id -> ink_dots.evidence of homr's bar
    dots2_ev = {}                       # +dots2 / INKMAP_DOTS2_RECORD: the same in the wider window, with "fh"
    fdot_ev = {}                        # +fdot: the same evidence (made once when +dots2 runs too)
    breve_ev = {}                       # +breve: bar id -> ink_breve.evidence
    breve2_ev = {}                      # +breve2: bar id -> ink_breve.evidence2
    hstem_ev = {}                       # +hstem: bar id -> ink_stem.evidence
    clefin_ev = {}                      # +clefin: bar id -> ink_clef.page_check
    keyin_ev = {}                       # +keyin: bar id -> ink_key.page_check
    key_dbt = {}                        # +keyd: bar id -> key_doubt()
    key_chk = {}                        # +keyd: bar id -> ok / doubt / not_checked:WHY
    clef_starts = {}                    # +clefw: bar id -> the layout start of its line (bar_start)
    key_wit = {}                        # INKMAP_KEY_RECORD / +keyw: bar id -> key_witness()
    key_steps_of = {}                   # ... -> the steps of homr's notes
    key_why = {}                        # ... -> why a bar has no key witness (layout_keys' reason)
    ledger_off = {}                     # +lfit: bar id -> misfits (staff spaces) of the notes left out
    info = {}
    bar_len = {}                        # +mpick: bar id -> metre_pick.bar_lengths
    if a.vote and mpick:
        from . import metre_pick
        bar_len = metre_pick.bar_lengths(man, homr_bar)

    def metre_picks(st, i, q, why):
        """+mpick: the pick for the staff's decoded bar i of length q (metre_pick), None where the bar fills
        it; {"state": why there is none}: no length ("no_length:WHY"), no full reading in the beam ("none")"""
        ev, _conf, span = st["rb"][i][:3]
        if span is None:
            return None
        if q is None:
            return {"state": f"no_length:{why}"} if why else None
        if metre_pick.fills(ev, q):
            return None
        if (i, q) not in st["picks"]:
            if n_dec != a.threads:
                torch.set_num_threads(n_dec)
            st["picks"][i, q] = metre_pick.choose(st["picker"].readings(span[0]), q)
            if n_dec != a.threads:
                torch.set_num_threads(a.threads)
        pk = st["picks"][i, q]
        return {"state": "none", "q": str(q), "by": why} if pk is None else \
            dict(pk, state="pick", q=str(q), by=why)

    hr_models = {}                      # head reader models by path
    strip_memo = {}                     # --vote: (model, image, staff) -> decoded strip

    def read_with(model_path, t0, hr_path=None, prod=True):
        """the reader_job output of one reader model (and the clock).  hr_path: the head
        reader's bars replace the model's (clef, key and time stay the model's); prod: the
        production reader (head check, ink report and shift check are its)."""
        g = read_steps(model_path, t0, hr_path, prod)
        own, t0 = next(g)
        return g.send(({"self": own} if confirm_clef else None, t0))

    def read_steps(model_path, t0, hr_path=None, prod=True):
        """read_with in two steps (a generator): it reads the staves and yields ({"part": {part:
        Counter of the clefs the reader read}, "line": {staff id: its clef on that staff}},
        clock); sent ({reader: such clefs} | None, clock) it
        turns the staves into pitches and yields (output, clock).  --checked-clef confirmed
        needs every reader's clefs before any staff becomes pitches."""
        hr_model = None
        if hr_path:
            if hr_path not in hr_models:
                from .headread_model import load as hr_load
                hr_models[hr_path] = hr_load(hr_path)[0]
            hr_model = hr_models[hr_path]
        graph = None
        if model_path.startswith("graph:"):
            # the learned notation graph (graph_read, 20 Dec 2026): one note per head node, no
            # decoder repairs; bars it leaves open carry "open" (the reason) in the output
            from .graph_read import GraphReader
            graph = GraphReader(model_path[6:])
            model, ck, mode_in, prefix = None, {}, "maps", None
        else:
            model, ck = load(model_path)
            mode_in = ck.get("input", "maps")
            prefix = [T.TOK["ctx:?"]] if model.cfg["n_vocab"] > T.N_VOCAB_V1 else None
        det = None
        det_sha = sha256(a.det)
        det_run, runtime = a.det, "onnx" if a.det.endswith(".onnx") else "torch"
        if a.det_runtime == "onnx" and runtime == "torch":
            onnx = os.path.splitext(a.det)[0] + ".onnx"
            try:
                with open(onnx + ".src", encoding="utf-8") as f:
                    src = f.read().split()[0]
            except (OSError, IndexError):
                src = None
            try:
                import onnxruntime  # noqa: F401
                have_ort = True
            except ImportError:
                have_ort = False
            if src == det_sha and os.path.exists(onnx) and have_ort:
                det_run, runtime = onnx, "onnx"
            else:
                print(f"reader_job: no ONNX export of {os.path.basename(a.det)} with a "
                      f"matching .onnx.src (or no onnxruntime); the detector runs in torch",
                      file=sys.stderr)
        # torch's maps keep the old cache names (shared with reader_adapt's label pass)
        det_key = det_sha[:12] + ("-onnx" if runtime == "onnx" and det_run != a.det else "")
        info["det_run"] = det_run
        # the usual bar length of every part (the reading's own): the valid fill
        lengths = part_lengths(man)
        usual = {p: c.most_common(1)[0][0] for p, c in lengths.items()}
        # the repairs' bar length: the usual one where it clearly is the part's metre
        usual_q = {p: c.most_common(1)[0][0] for p, c in lengths.items()
                   if a.repair_bar_q == "usual" and
                   c.most_common(1)[0][1] >= USUAL_SHARE * sum(c.values()) and
                   c.most_common(1)[0][0] > 0}
        info["repair_bar_q"] = {p: str(q) for p, q in usual_q.items()}
        result, pages, staves = {}, [], []
        # the bars of rests only, per page image (omrpipe assemble lists them apart, since
        # the checker has nothing to look at there); a page with nothing but those is read too
        empties = {pg["image"]: pg["bars"] for pg in man.get("empty", [])}
        order = [pg["image"] for pg in man["pages"]]
        order += sorted(set(empties) - set(order))
        by_image = {pg["image"]: pg for pg in man["pages"]}
        for image in order:
            page = by_image.get(image, {"image": image, "bars": []})
            img = os.path.normpath(os.path.join(base, page["image"]))
            page_starts = line_starts(os.path.splitext(img)[0] + ".layout.json") if checked else None
            t0 = tick("setup", t0)
            gray = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
            cls = maps_memo.get(img)
            if cls is None and a.cache:
                os.makedirs(a.cache, exist_ok=True)
                # the maps of this image by this detector
                cf = os.path.join(a.cache, sha256(img)[:24] + "-" + det_key + ".npz")
                if os.path.exists(cf):
                    cls = np.load(cf)["cls"]
            if cls is None:
                if det is None:
                    det = load_model(det_run, fine=True)
                cls = D.predict_dev(det, gray)
                if a.cache:
                    save_maps(cf, cls)
            maps_memo[img] = cls
            t0 = tick("detector", t0)
            K = 32
            staff = cls == 1
            sp = D.refine_sp(staff, staffspace.estimate(gray)[0] or 20.0)
            found = D.find_staves(staff, sp)
            sps = [sp] * len(found)
            if a.staff_sizes == "two":
                more, sp2 = D.second_size(staff, sp, found)
                found, sps = found + more, sps + [sp2] * len(more)
            sized = size_groups(page["bars"], found, sps, sp)
            for ssp, sbars, sfound in sized:
                if a.ledger_check == "on":
                    for b in sbars:
                        if VETO_DEBUG:
                            ld = []
                            ledger_bad[b["id"]] = ledger_mismatch(b, cls, found, ssp, dbg=ld)
                            if ld:
                                veto_dbg["ledger"][b["id"]] = ld
                        else:
                            ledger_bad[b["id"]] = ledger_mismatch(b, cls, found, ssp)
                        if a.vote and vote_rule.get("lfit"):
                            lo = []
                            ledger_fit[b["id"]] = ledger_mismatch(b, cls, found, ssp, fit=LEDGER_FIT, off=lo)
                            if lo:
                                ledger_off[b["id"]] = sorted(lo)
                if a.vote and breve:
                    hb = ink_breve.head_boxes(cls, ssp)
                    for b in sbars:
                        breve_ev[b["id"]] = ink_breve.evidence(b, gray, hb, ssp)
                if a.vote and breve2:
                    for b in sbars:
                        breve2_ev[b["id"]] = ink_breve.evidence2(b, gray, ssp)
                if a.vote and hstem:
                    for b in sbars:
                        hstem_ev[b["id"]] = ink_stem.evidence(b, gray, ssp)
                if a.vote and clefin:
                    clefin_ev.update(ink_clef.page_check(sbars, gray, cls, sfound, ssp))
                if a.vote and keyin:
                    keyin_ev.update(ink_key.page_check(sbars, cls, sfound, ssp))
                if a.vote and (vote_rule.get("dots") or dots2 or fdot):
                    blobs = ink_dots.dot_blobs(cls, ssp)
                    if vote_rule.get("dots"):
                        for b in sbars:
                            dots_ev[b["id"]] = ink_dots.evidence(b, blobs, ssp)
                    if dots2 or fdot:
                        fh = ink_dots.foreign_heads(ink_dots.head_blobs(cls, ssp), page["bars"], ssp)
                        bm = np.isin(cls, ink_dots.BARLINE)
                        for b in sbars:
                            ev2 = ink_dots.evidence(b, blobs, ssp, wide=ink_dots.WIDE2, foreign=fh, barmask=bm)
                            if dots2:
                                dots2_ev[b["id"]] = ev2
                            if fdot:
                                fdot_ev[b["id"]] = ev2
            if a.vote and "clefw" in lifts:
                lstaffs, _why = layout_keys(os.path.splitext(img)[0] + ".layout.json")
                for b in page["bars"]:
                    clef_starts[b["id"]] = bar_start(b, lstaffs)
            if a.vote and key_record:
                kstaffs, kwhy = layout_keys(os.path.splitext(img)[0] + ".layout.json")
                for b in page["bars"]:
                    kw = key_witness(b, kstaffs)
                    if kw is not None:
                        key_wit[b["id"]] = kw
                        key_steps_of[b["id"]] = sorted({n["step"] for n in b.get("notes", [])
                                                        if not n.get("rest") and n.get("step")})
                    else:
                        key_why[b["id"]] = kwhy or "no_staff"
            if a.vote and (vote_rule.get("keyd") or vote_rule.get("keyl")):
                lstarts, lwhy = layout_starts(os.path.splitext(img)[0] + ".layout.json")
                for b in page["bars"]:
                    kd, key_chk[b["id"]] = key_doubt(b, lstarts if lstarts else lwhy)
                    if kd:
                        key_dbt[b["id"]] = kd
                for b in empties.get(page["image"], []):
                    key_chk[b["id"]] = "not_checked:no_notes"      # a bar the reading has only rests in
            # every bar to the found staff nearest to its notes
            placed = defaultdict(list)            # staff index -> bars
            n_placed = 0
            empty = empties.get(page["image"], [])
            for b in page["bars"] + empty:
                pts = [(n["x"], n["y"]) for n in b["notes"]
                       if not n.get("rest") and n.get("x") is not None] or \
                      [(n["x"], n["y"]) for n in b["notes"] if n.get("x") is not None]
                if not pts or not found:
                    continue
                x = float(np.median([p[0] for p in pts]))
                y = float(np.median([p[1] for p in pts]))
                d = [abs(staff_y(st, x) - y) if st[0] - 2 * q <= x <= st[1] + 2 * q
                     else float("inf") for st, q in zip(found, sps)]
                k = int(np.argmin(d))
                if d[k] <= NEAR * sps[k]:
                    placed[k].append(b)
                    n_placed += 1
            placed_staves = 0
            for k in sorted(placed):
                bars = placed[k]
                # one staff of the reading per found staff: the most frequent among the
                # bars with notes (a bar of rests is placed by its rest, less surely)
                voters = [b for b in bars if any(not n.get("rest") for n in b["notes"])] or bars
                owner = Counter(b["id"].rsplit("/", 1)[0] for b in voters).most_common(1)[0][0]
                mine = {int(b["id"].rsplit("/b", 1)[1]): b for b in bars
                        if b["id"].rsplit("/", 1)[0] == owner}
                first = mine[min(mine)]
                clef = CLEF.get(first["clef"])
                part = owner.split("/")[0]
                if clef is None and a.clef == "reading" and part not in told:
                    continue
                lens = {usual[part]} if usual.get(part) else None
                maps, grey = D.strip(cls, gray, found[k], sps[k], K=K)
                xin = strip_input(maps, grey, mode_in)
                xin = fit_width(xin) if a.long_lines == "squeeze" else xin[:, :, :D.MAX_W]
                t0 = tick("staves", t0)
                gbars = None
                g_clef = True                 # the graph reader found a clef (else "treble" by default)
                if graph is not None:
                    res = graph.read(maps, grey, bar_q=usual_q.get(part))
                    r = {"ids": res["ids"], "p": res["p"]}
                    gbars = res["bars"]
                    g_clef = res.get("clef_found", True)
                    t0 = tick("read", t0)
                else:
                    # --vote: M9's decoded strip is read once and shared with the head reader
                    memo = (model_path, img, k)
                    r = copy.deepcopy(strip_memo[memo]) if memo in strip_memo else None
                    if r is None:
                        if n_dec != a.threads:
                            torch.set_num_threads(n_dec)
                        r = read_strip(model, xin, "cpu", prefix=prefix)
                        t0 = tick("read", t0)
                        if lens:
                            repair_fill(model, r, lens)
                        t0 = tick("repair", t0)
                        if n_dec != a.threads:
                            torch.set_num_threads(a.threads)
                        if a.run_repair == "on":
                            apply_run_repair(r, maps, bar_q=usual_q.get(part))
                        if a.vote:
                            strip_memo[memo] = copy.deepcopy(r)
                    if hr_model is not None:
                        from .headread_model import job_r
                        r = job_r(hr_model, r, maps, grey, bar_q=usual_q.get(part),
                                  rules=a.headread_rules == "on", ties=a.headread_ties,
                                  bars=a.headread_bars)
                        t0 = tick("headread", t0)
                own_clef, own_key, rb = staff_bars(r)
                # rb leaves out the bars without an event ("?mr |"); the detector's barlines
                # and the ink report count them
                place, n_all = bar_places([T.VOCAB[i] for i in r["ids"]])
                spans = sx = None
                if a.align_check != "off":
                    # the strip's columns on the page (reader_data.strip): x = xa + column / xk
                    spans = bar_spans(maps, n_all, gbars)
                    xa = max(0, int(found[k][0] - 1.5 * sps[k]))
                    xb = min(cls.shape[1], int(found[k][1] + 1.5 * sps[k]))
                    sx = (xa, maps.shape[2] / max(1, xb - xa))
                hc = head_counts(maps, n_all) if a.head_check == "on" and prod else None
                hrng = None
                if a.vote and vote_rule.get("hrange") and a.head_check == "on" and prod:
                    from .ink_heads import head_ranges
                    hrng = head_ranges(maps, n_all)
                hdbg = None
                if VETO_DEBUG and a.head_check == "on" and prod:
                    from .ink_heads import head_blobs
                    bl, _c, _s, ed, nbr = head_blobs(maps)
                    hdbg = {"blobs": [[round(x, 1), round(y, 1), k, y0, y1]
                                      for x, y, k, y0, y1 in bl],
                            "edges": [int(x) for x in ed], "w": int(maps.shape[2]),
                            "nb": [None if v is None else int(v) for v in nbr], "n_all": n_all}
                ink = None
                if a.ink_report == "on" and prod:
                    ink = ink_by_bar(r, maps, grey)
                rbs = []
                if a.shift_check and prod and graph is None:
                    # --shift-check: the same strip moved up and down; a bar whose
                    # notes change is near a decision edge (a head between a line
                    # and a space, a ledger line seen or not)
                    if n_dec != a.threads:
                        torch.set_num_threads(n_dec)
                    for dy in (a.shift_check, -a.shift_check):
                        r2 = read_strip(model, shift_rows(xin, dy), "cpu", prefix=prefix)
                        if lens:
                            repair_fill(model, r2, lens)
                        rbs.append(staff_bars(r2)[2])
                    if n_dec != a.threads:
                        torch.set_num_threads(a.threads)
                    t0 = tick("shift", t0)
                if hr_model is not None:
                    # the head reader's open reasons, parallel to rb (bars with an event)
                    hr_open = [b["open"] for b in r["hr"] if T.parse(["<bos>"] + b["toks"])[3][0]]
                else:
                    hr_open = None
                picker = None
                if a.vote and mpick and prod and graph is None and hr_model is None:
                    picker = metre_pick.BarBeam(model, r)      # +mpick: M's own reading only
                staves.append({"picker": picker, "picks": {}, "hr_open": hr_open, "start": staff_start(mine.values()),
                               "starts": page_starts,
                               "part": part, "clef": clef, "own_clef": own_clef if own_clef
                               in T.CLEF_BOTTOM else None, "own_key": own_key, "rb": rb,
                               # --checked-clef: the clef this reader read on this staff itself
                               "sid": (len(pages), k),
                               "own_line": own_clef if own_clef in T.CLEF_BOTTOM and g_clef else None,
                               "rbs": rbs, "mine": mine, "lens": lens, "page": len(pages),
                               "heads": hc, "hdbg": hdbg, "hrng": hrng, "hrng_h": maps.shape[1],
                               "ink": ink, "place": place, "gbars": gbars,
                               "spans": spans, "sx": sx})
                placed_staves += 1
            entry = {"image": page["image"], "staves_found": len(found),
                     "staves_used": placed_staves, "bars": len(page["bars"]) + len(empty),
                     "bars_placed": n_placed, "bars_aligned": 0}
            homr = layout_staves(os.path.splitext(img)[0] + ".layout.json")
            if homr is not None:
                missing, extra = match_staves(found, homr, sp, set(placed))
                entry.update({"staves_layout": len(homr), "missing": missing, "extra": extra})
            pages.append(entry)
            print(f"{page['image']}: {len(found)} staves found, {placed_staves} read",
                  flush=True)
        # the key: the one the reader reads most often on the part's staves (one misread
        # signature does not decide; homr misreads some), the reading's with --key reading
        # The clef likewise: the one the reader reads most often on the part's staves, so
        # that a clef the reading got wrong is not copied (homr reads C clefs badly) and one
        # the reader misread on one staff does not count
        keys_of, clefs_of = defaultdict(Counter), defaultdict(Counter)
        for st in staves:
            if st["own_key"] is not None:
                keys_of[st["part"]][st["own_key"]] += 1
            if st["own_clef"] is not None:
                clefs_of[st["part"]][st["own_clef"]] += 1
        seen, t0 = yield {"part": clefs_of,
                          "line": {st["sid"]: st["own_line"] for st in staves}}, t0
        work = [(st, 0) for st in staves]         # (staff, its pass: clef_passes; -1: +clefw)
        second = {}                               # +clefw: bar id -> the bar on homr's clef
        for st, k in work:
            mine, rb, lens = st["mine"], st["rb"], st["lens"]
            first = mine[min(mine)]
            if a.key.lstrip("-").isdigit():
                key = int(a.key)
            elif a.key == "own" and keys_of[st["part"]]:
                key = keys_of[st["part"]].most_common(1)[0][0]
            else:
                key = first["key"]
            start = st["start"]
            carried = start is not None and start.get("state") == "carried"
            if carried and not a.key.lstrip("-").isdigit():
                key = start["key"]                # the key of the system that prints it
            # told (the manifest's clef for the part), carried (the clef of the system that
            # prints it), else the reader's own / the reading's; --checked-clef: homr's checked
            own = clefs_of[st["part"]].most_common(1)[0][0] if clefs_of[st["part"]] else None
            passes = clef_passes(
                told.get(st["part"]), start, own, st["clef"], a.clef, checked, st["starts"],
                seen, st["sid"], mine)
            if k < 0:
                # +clefw: a line whose readers do not witness homr's clef (all or none of them) once
                # more, its positions turned into pitches with it; up to a clef change inside the line
                inside = clefs_inside(mine)
                head = None if inside is None else {
                    n for n in inside if all(plain_clef(inside[m]) == plain_clef(inside[min(inside)])
                                             for m in inside if m <= n)}
                passes = [(st["clef"], "homr", passes[0][2], False, "clefw", head)]
            elif a.vote and "clefw" in lifts and k == 0 and passes[0][4] == "unconfirmed":
                work.append((st, -1))
            result_ = second if k < 0 else result
            clef, src, clef0, confirmed, unchecked, only = passes[max(k, 0)]
            if 0 <= k and k + 1 < len(passes):
                work.append((st, k + 1))      # a clef change inside the line: its other bars
            if clef is None:
                continue                      # a clef the reader cannot write
            mm, _tied = T.to_voices([x[0] for x in rb], clef, key)
            numbers = list(range(min(mine), max(mine) + 1))
            template = [homr_bar(mine[n]["notes"])[0] if n in mine else ("R",)
                        for n in numbers]
            # an octave clef (tenor: treble or treble_8) is not a misreading worth a
            # mark on every bar: the whole staff is moved by the octave that makes
            # most bars agree
            best = None
            for shift in (0, -12, 12):
                keys = [reader_keys(m, shift) for m in mm]
                idx = align(keys, template)
                same = sum(1 for tk, i in zip(template, idx)
                           if i is not None and tk != ("R",) and keys[i] == tk)
                if best is None or same > best[0]:
                    best = (same, keys, idx, shift)
            _same, rkeys, idx, oct_shift = best
            notes_al = align_notes(rkeys, template, idx) if a.align_check != "off" else None
            if a.vote:
                # the tie-aware keys (reader_vote +tie): the reader's ties against homr's
                rkeys_t = [reader_keys_ties(m, oct_shift) for m in mm]
                template_t = [homr_bar_ties(mine[n]["notes"]) if n in mine else ("R",)
                              for n in numbers]
            moved = []                     # per shifted reading: its keys, or None
            for rb2 in st["rbs"]:
                if len(rb2) != len(rb):
                    moved.append(None)     # another bar count: every bar unstable
                else:
                    mm2, _t2 = T.to_voices([x[0] for x in rb2], clef, key)
                    moved.append([reader_keys(m, oct_shift) for m in mm2])
            for n, tk, i in zip(numbers, template, idx):
                if n not in mine or i is None or (only is not None and n not in only):
                    continue
                fill = T.bar_fill(rb[i][0])
                result_[mine[n]["id"]] = {
                    "agrees": rkeys[i] == tk, "reading": text(rkeys[i]),
                    "fill_ok": fill is None or not lens or fill in lens,
                    "conf": round(float(rb[i][1]), 4)}
                if start is not None:
                    result_[mine[n]["id"]]["start"] = start
                if checked:
                    result_[mine[n]["id"]]["ctx_src"] = src
                    result_[mine[n]["id"]]["ctx_own"] = f"{clef0}/{key}"
                    # the clef the reader read on this line itself (None: it read none)
                    result_[mine[n]["id"]]["ctx_line"] = \
                        f"{st['own_line']}/{key}" if st["own_line"] is not None else None
                    if confirmed is not None:
                        result_[mine[n]["id"]]["ctx_confirmed"] = confirmed
                    if unchecked is not None:
                        result_[mine[n]["id"]]["ctx_unchecked"] = unchecked
                if a.vote:
                    # the clef and key the staff's positions became pitches with (the head
                    # reader's are M9's): reader_vote's +ctx asks an independent reader for them
                    result_[mine[n]["id"]]["ctx"] = f"{clef}/{key}"
                    if key_record:
                        # the key signature this reader read on this line itself (None: none read)
                        result_[mine[n]["id"]]["key_line"] = st["own_key"]
                    j_ = numbers.index(n)
                    result_[mine[n]["id"]]["reading_t"] = text_ties(rkeys_t[i])
                    result_[mine[n]["id"]]["homr_t"] = rkeys_t[i] == template_t[j_]
                    pk = metre_picks(st, i, *bar_len.get(mine[n]["id"], (None, None))) if st["picker"] else None
                    if pk:
                        # the pick in this pass's clef and key, compared with homr as the word is
                        ev_ = pk.pop("events", None)
                        if ev_ is not None:
                            m_ = T.to_voices([x[0] for x in rb[:i]] + [ev_], clef, key)[0][i]
                            kt_ = reader_keys_ties(m_, oct_shift)
                            pk.update(reading=text(reader_keys(m_, oct_shift)), reading_t=text_ties(kt_),
                                      agrees=reader_keys(m_, oct_shift) == tk, homr_t=kt_ == template_t[j_],
                                      homr_len=tk == ("R",) or homr_bar(mine[n]["notes"])[1] == Fraction(pk["q"]),
                                      homr_full=tk == ("R",) or voices_end(mine[n]["notes"], Fraction(pk["q"])))
                            if st.get("heads") is not None and run_length(ev_) >= RUN_MIN:
                                pk["heads_ok"] = st["heads"][st["place"][i]] == reading_heads(ev_)
                            if st.get("hrng") is not None and run_length(ev_) >= RUN_MIN:
                                from .ink_heads import heads_in_range
                                pk["heads_rng_ok"] = heads_in_range(
                                    st["hrng"][st["place"][i]], ev_, st["hrng_h"]) == reading_heads(ev_)
                        result_[mine[n]["id"]]["mpick"] = pk
                if st.get("hr_open") is not None:
                    result_[mine[n]["id"]]["hr_open"] = st["hr_open"][i]
                if st.get("gbars") is not None:
                    gb = st["gbars"][st["place"][i]]
                    result_[mine[n]["id"]]["conf"] = gb["conf"]
                    if gb["open"]:
                        result_[mine[n]["id"]]["open"] = gb["open"]
                    if gb.get("two"):                 # round 5: the bar went through the two-voice rule
                        result_[mine[n]["id"]]["two"] = True
                    if gb.get("ev"):                  # INKMAP_GRAPH_DEBUG: the bar's events
                        result_[mine[n]["id"]]["gev"] = gb["ev"]
                if st.get("ink") is not None:
                    result_[mine[n]["id"]]["ink"] = st["ink"].get(st["place"][i], [])
                if st.get("heads") is not None and run_length(rb[i][0]) >= RUN_MIN:
                    result_[mine[n]["id"]]["heads_ok"] = \
                        st["heads"][st["place"][i]] == reading_heads(rb[i][0])
                if st.get("hrng") is not None and run_length(rb[i][0]) >= RUN_MIN:
                    from .ink_heads import heads_in_range
                    result_[mine[n]["id"]]["heads_rng_ok"] = heads_in_range(
                        st["hrng"][st["place"][i]], rb[i][0], st["hrng_h"]) \
                        == reading_heads(rb[i][0])
                if st.get("hdbg") is not None and k >= 0:
                    hd = st["hdbg"]
                    ps = [h_[0] for e in rb[i][0] if e.get("kind") == "note"
                          and not e.get("grace") for h_ in (e.get("heads") or [])]
                    cuts = [0] + hd["edges"] + [hd["w"]]
                    b_ = st["place"][i]
                    ok_n = len(hd["edges"]) in (hd["n_all"], hd["n_all"] - 1)
                    veto_dbg["heads"][mine[n]["id"]] = {
                        "n": reading_heads(rb[i][0]), "run": run_length(rb[i][0]),
                        "pos": [min(ps), max(ps)] if ps else None, "nb": hd["nb"],
                        "blobs": [bl_ for bl_ in hd["blobs"]
                                  if cuts[b_] <= bl_[0] < cuts[b_ + 1]] if ok_n else None}
                if st["rbs"]:
                    result_[mine[n]["id"]]["shift_ok"] = all(
                        mv is not None and mv[i] == rkeys[i] for mv in moved)
                if notes_al is not None:
                    fl = notes_al[numbers.index(n)]
                    xs_ = [nt["x"] for nt in mine[n]["notes"]
                           if not nt.get("rest") and nt.get("x") is not None] or \
                          [nt["x"] for nt in mine[n]["notes"] if nt.get("x") is not None]
                    pl = None
                    if st["spans"] is not None and xs_:
                        cx = (float(np.median(xs_)) - st["sx"][0]) * st["sx"][1]
                        lo, hi = st["spans"][st["place"][i]]
                        tol = ALIGN_TOL * D.PX_SP
                        pl = "ok" if lo - tol <= cx <= hi + tol else "off"
                    unplaced = unplaced_word(fl, pl, a.align_check)
                    e_ = result_[mine[n]["id"]]
                    e_["align"] = {"place": pl, **fl, "unplaced": unplaced}
                    if unplaced and a.align_check != "report":
                        # not the reader's bar at this place: no word (the vote: open).  "was":
                        # the word before, so that the vote only withdraws support (a bar that
                        # was open with this word stays open: reader_vote.vote_job)
                        e_["align"]["was"] = {"agrees": e_["agrees"], "open": e_.get("open")}
                        e_["open"] = e_.get("open") or "unplaced"
                        if e_["agrees"]:
                            e_["agrees"] = False
                            e_["why"] = "unplaced"
                pages[st["page"]]["bars_aligned"] += k >= 0
        for bid, e_ in second.items():
            if bid in result:
                result[bid]["clefw"] = e_
        out = {"version": 1, "model": ("graph:" if graph is not None else "")
               + os.path.basename(os.path.dirname(model_path)) + "/"
               + os.path.basename(model_path), "model_sha256": sha256(model_path),
               **({"headread": os.path.basename(hr_path), "headread_sha256": sha256(hr_path),
                   "headread_rules": a.headread_rules, "headread_ties": a.headread_ties,
                   "headread_bars": a.headread_bars}
                  if hr_path else {}),
               "detector": os.path.basename(a.det), "detector_sha256": sha256(a.det),
               "detector_runtime": runtime,
               "clef": a.clef, **({"part_clefs": dict(sorted(told.items()))} if told else {}),
               **({"checked_clef": a.checked_clef} if checked else {}),
               "key": a.key, "bars": dict(sorted(result.items())), "pages": pages}
        if a.align_check != "off":
            out["align_check"] = a.align_check
        if a.long_lines != "cut":
            out["long_lines"] = a.long_lines
        if a.staff_sizes != "one":
            out["staff_sizes"] = a.staff_sizes
        yield out, t0

    if a.vote:
        # every reader on the same maps; M9's decoded strips are shared with the head reader
        from .reader_vote import vote_job
        outs = {}
        calls = [("m9", (a.model,), {})]
        if a.confirm != "none":
            calls.append(("v4", (a.confirm,), {"prod": False}))
        if a.vote_head:
            calls.append(("head", (a.model,), {"hr_path": a.vote_head, "prod": False}))
        if a.vote_graph:
            calls.append(("graph", ("graph:" + a.vote_graph,), {"prod": False}))
        if confirm_clef:
            # every reader reads first; homr's clef holds for a part where one of them read it
            # (the head reader's clef is M9's: no witness of its own)
            steps, seen = {}, {}
            for name, args, kw in calls:
                steps[name] = read_steps(args[0], t0, **kw)
                seen[name], t0 = next(steps[name])
            seen = clef_witnesses(seen)
            for name, _args, _kw in calls:
                outs[name], t0 = steps[name].send((seen, t0))
        else:
            for name, args, kw in calls:
                outs[name], t0 = read_with(args[0], t0, **kw)
        if vote_rule["fill"]:
            # +fill: homr's own bar length against the part's usual one, a check of the bar
            for k, v in sorted(homr_fills(man).items()):
                if k in outs["m9"]["bars"]:
                    outs["m9"]["bars"][k]["homr_fill"] = v
        if lifts:
            lift_records(man, outs, lifts, clef_starts)
        # the checks of the rule's flags this read ran (reader_vote.check_data: a rule must not
        # be judged on readings that lack its check); without such a flag the key is absent
        run = sorted({"dots": "dots", "keyd": "keyd", "keyl": "keyd", "keyw": "keyw", "lfit": "lfit",
                      "hrange": "hrange"}[f]
                     for f in ("dots", "keyd", "keyl", "keyw", "lfit", "hrange") if vote_rule.get(f))
        if key_record and "keyw" not in run:
            run = sorted(run + ["keyw"])        # INKMAP_KEY_RECORD: the check ran, a later +keyw vote may use it
        if dots2:
            run = sorted(run + ["dots2"])       # +dots2 / INKMAP_DOTS2_RECORD
        run = sorted(run + [f for f, on in (("breve", breve), ("fdot", fdot), ("vfill", vfill), ("breve2", breve2),
                                 ("clefin", clefin), ("keyin", keyin), ("hstem", hstem), ("tupl", tupl),
                                 ("halfb", halfb), ("ddot", ddot)) if on])
        run = sorted(set(run) | lifts | ({"mpick"} if mpick else set()))      # vote_lifts / INKMAP_OPEN_RECORD, +mpick
        if run:
            outs["m9"]["checks_run"] = sorted(set(run))
        if vote_rule.get("dots"):
            # +dots: the detector's augmentation dots against homr's durations, a check of the bar
            # (None: no note of homr's bar has a place and a duration: not checked)
            for b in outs["m9"]["bars"].values():
                b["dots_ok"] = None
            for k, ev in sorted(dots_ev.items()):
                if k in outs["m9"]["bars"]:
                    ok, kinds = ink_dots.verdict(ev)
                    outs["m9"]["bars"][k]["dots_ok"] = ok
                    if kinds:
                        outs["m9"]["bars"][k]["dots_why"] = kinds
                    if ev and (kinds or DOTS_EV):
                        outs["m9"]["bars"][k]["dots_ev"] = ev
        if dots2:
            # +dots2: +dots with the wider second-dot window, the foreign-head guard and the balance
            # (ink_dots.VERDICT2)
            for b in outs["m9"]["bars"].values():
                b["dots2_ok"] = None
            for k, ev in sorted(dots2_ev.items()):
                if k in outs["m9"]["bars"]:
                    ok, kinds = ink_dots.verdict(ev, **ink_dots.VERDICT2)
                    outs["m9"]["bars"][k]["dots2_ok"] = ok
                    if kinds:
                        outs["m9"]["bars"][k]["dots2_why"] = kinds
                    if ev and (kinds or DOTS_EV):
                        outs["m9"]["bars"][k]["dots2_ev"] = ev
        if breve:
            # +breve: the strokes of a breve beside homr's whole notes (None: no whole note to look at)
            for k, b in outs["m9"]["bars"].items():
                ev = breve_ev.get(k)
                b["breve_ok"] = ink_breve.verdict(ev) if ev else None
                if b["breve_ok"] is False:
                    b["breve_ev"] = ev
        if breve2:
            # +breve2: a square body, or a round one, between a breve's strokes at homr's whole notes
            for k, b in outs["m9"]["bars"].items():
                ev = breve2_ev.get(k)
                b["breve2_ok"] = ink_breve.verdict2(ev)
                if b["breve2_ok"] is False:
                    b["breve2_ev"] = ev
        if hstem:
            # +hstem: a head without a stem where homr reads a half note, and the length of another staff if it is a
            # whole one (None: nothing to look at or to compare with)
            lengths = other_lengths(man)
            for k, b in outs["m9"]["bars"].items():
                b["hstem_ok"] = ink_stem.verdict(hstem_ev.get(k), *lengths.get(k, (None, {})))
                if b["hstem_ok"] is False:
                    b["hstem_ev"] = hstem_ev[k]
        for on, name, find in ((tupl, "tupl", tuplet_over), (halfb, "halfb", half_bars), (ddot, "ddot", dot_holes)):
            # +tupl, +halfb: homr's bar too long by what triplets take away, or half as long as the other staffs'
            # (None: no other staffs to compare with); +ddot: a hole behind a dotted value and its short note
            if on:
                off = find(man)
                for k, b in outs["m9"]["bars"].items():
                    b[name + "_ok"] = None if off.get(k) is None else not off[k]
                    if b[name + "_ok"] is False:
                        b[name + "_ev"] = off[k]
        if clefin:
            # +clefin: a clef printed inside the line that homr's bars from there on do not stand in
            # (None: the bar stands on no found staff, not looked at)
            for k, b in outs["m9"]["bars"].items():
                b["clefin_ok"] = clefin_ev[k] is None if k in clefin_ev else None
                if b["clefin_ok"] is False:
                    b["clefin_ev"] = clefin_ev[k]
        if keyin:
            # +keyin: a signature printed inside the line that homr does not take over (None: not looked at)
            for k, b in outs["m9"]["bars"].items():
                b["keyin_ok"] = keyin_ev[k] is None if k in keyin_ev else None
                if b["keyin_ok"] is False:
                    b["keyin_ev"] = keyin_ev[k]
        if fdot:
            # +fdot: a far dot at a note homr reads without one, in a bar homr reads too short
            # (None: no placed note, or no usual length to compare with)
            fills = homr_fills(man)
            for k, b in outs["m9"]["bars"].items():
                ev, fl = fdot_ev.get(k), fills.get(k)
                far = ink_dots.far_dots(ev) if ev else []
                b["fdot_ok"] = None if not ev or fl is None else not (far and fl == "under")
                if b["fdot_ok"] is False:
                    b["fdot_ev"] = far
        if vfill:
            fills = system_fills(man)
            for k, b in outs["m9"]["bars"].items():
                b["vfill"] = fills.get(k)
        if vote_rule.get("keyd") or vote_rule.get("keyl"):
            # every bar says whether its key was checked (a bar of no page that was read: no_page)
            for k, b in sorted(outs["m9"]["bars"].items()):
                b["key_check"] = key_chk.get(k, "not_checked:no_page")
                if k in key_dbt:
                    b["key_doubt"] = key_dbt[k]
        if key_record:
            # +keyw: every bar says whether its key was checked (not_checked:WHY: no layout, no line
            # starts, a bar without a placed note, a bar of no page that was read)
            for k, b in sorted(outs["m9"]["bars"].items()):
                kw = key_wit.get(k)
                if kw is None:
                    b["keyw"] = "not_checked:" + key_why.get(k, "no_page")
                    continue
                lines = {n: outs[n]["bars"][k]["key_line"] for n in ("m9", "v4")
                         if n in outs and "key_line" in outs[n]["bars"].get(k, {})}
                b["key_wit"] = key_verdict(kw, lines, key_steps_of.get(k, []))
                b["keyw"] = b["key_wit"]["state"]
        if vote_rule.get("lfit"):
            for k, lo in sorted(ledger_off.items()):
                if k in outs["m9"]["bars"]:
                    outs["m9"]["bars"][k]["ledger_off"] = lo
        # the checks are the rule's vetoes: ledger (homr's notes), heads and fill (M9's bar)
        out = vote_job(outs, vote_rule, ledger=ledger_bad if a.ledger_check == "on" else {},
                       ledger_fit=ledger_fit if a.ledger_check == "on" else {})
        if a.ledger_check == "on":
            out["ledger_check"] = True
        if a.head_check == "on":
            out["head_check"] = True
        if a.repair == "ddot":
            for k, rep in dot_repair.repairs(man, out["bars"], vote_rule).items():
                out["bars"][k]["repair"] = dot_repair.record(rep)
            out["repair"] = "ddot"
        if VETO_DEBUG:
            out["veto_debug"] = {k: dict(sorted(v.items())) for k, v in veto_dbg.items()}
    else:
        out, t0 = read_with(a.model, t0, hr_path=a.headread)
        if a.confirm != "none":
            # the second reader confirms the agreement (reader_confirm.py)
            second, t0 = read_with(a.confirm, t0, hr_path=a.headread, prod=False)
            out = confirm(out, second)
        if a.ledger_check == "on":
            for k, b in out["bars"].items():
                if b["agrees"] and ledger_bad.get(k):
                    out["bars"][k] = dict(b, agrees=False, why="ledger")
            out["ledger_check"] = True
        if a.head_check == "on":
            for k, b in out["bars"].items():
                if b["agrees"] and b.get("heads_ok") is False:
                    out["bars"][k] = dict(b, agrees=False, why="heads")
            out["head_check"] = True
        no_start(out)
    if has_onsets(man):
        # the reading's bars were rebuilt with the manifest's onsets (homr_bar)
        out["onsets"] = "manifest"
    if a.run_repair == "on":
        # the bar length each part's repairs used where the reading names no metre
        out["run_repair"] = {"bar_q": dict(sorted(info["repair_bar_q"].items()))}
    if a.shift_check:
        for k, b in out["bars"].items():
            if b["agrees"] and b.get("shift_ok") is False:
                out["bars"][k] = dict(b, agrees=False, why="shift")
        out["shift_check"] = a.shift_check
    tick("staves", t0)
    # the time per phase, on stderr only (the output stays byte-identical)
    print("reader_job time: " + ", ".join(
        f"{k} {w:.1f} s wall / {c:.1f} s cpu" for k, (w, c) in clock.items())
        + f"; detector {os.path.basename(info['det_run'])}; threads {a.threads}, decode {n_dec}, OMP_WAIT_POLICY "
        f"{os.environ.get('OMP_WAIT_POLICY', '-')}", file=sys.stderr, flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
