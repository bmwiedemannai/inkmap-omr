#!/usr/bin/env python3
"""Vote of several readers per bar (round 2 of the reader experiment, 20 Dec 2026).

Readers: homr (the reading itself, where there is one), M9 (the production reader), v4 (its
production confirmer), the head reader (headread_model) and the notation-graph reader
(graph_read).  Per bar every reader gives an opinion: its reading (a comparable key: reader_job's
pitch-level text, or marks-agnostic bar tokens on labelled staves), its confidence, an open reason
when it declines to answer, and (reader_job) whether its reading equals homr's.  A rule decides
per bar: accepted or open, with the readers that agree, a reason and a confidence.

Rule (a parameter; a preset name or the spec itself):
    RULE := ALL [ ";" K ":" ANY ] [ "+ctx" ] [ "+tie" | "+tie1" | "+tiem" | "+tieall" ]
    ALL, ANY := reader["@"min_conf] ("," ...)*
The first reader of ALL is the anchor: its reading is the one accepted (homr: homr's bar is
confirmed; m9: M9's reading).  Every other reader of ALL must agree with the anchor, and at least
K readers of ANY must agree too.  A reader "agrees" when it has a reading, is not open, its
confidence is at least min_conf (a reader without a confidence, e.g. reader_markeval staves of
M9 / v4, passes) and its reading equals the anchor's.  Equality with homr is the reader's own
reader_job "agrees"; between two readers it is equality of their readings.  Readers named in a
rule but absent from a bar (no staff found, a homr-less set) do not agree ("missing").

"+fill" (round 5, 26 Dec 2026): a homr bar shorter than the part's usual bar is open when M9 or v4
reads the bar differently and its own bar has the usual length (reason homr_fill:READERS).  The
fill veto below looks at M9's bar only where M9 agrees; a better M reader that disagrees with a
homr bar that lost an augmentation dot took the veto away while two other readers shared homr's
error (Elijah, Novello: five accepted wrong bars).  "+fillc": the fill veto for v4 as for M9
(reason fill_bad:v4).  Both need reader_job's "fill_ok" per reader and "homr_fill" per bar; a
vote output made without them has no opinion there (no veto).
"+ctx": the head reader takes M9's clef and key (reader_job --headread), so it shares M9's clef and
key errors (BWV 248 m. 5 bga alto: homr, M9 and the head reader a seventh low, the graph reader
right); with +ctx its agreement counts only where v4 or the graph reader turned the staff into
pitches with the same clef and key as M9 ("ctx" per bar in reader_job --vote; labelled staves
compare staff positions and carry none).
"+tie" (round 2b): reader_job's agreement with homr compares notes without ties, so homr's tie
errors pass every rule.  With +tie a homr bar is open when the head or graph reader has homr's
notes but other ties (per note, the tie into the next bar included; reader_job --vote gives every
reader "homr_t", labelled staves the same from the label rows); +tie1 also needs one of them to
agree on the ties; +tiem (round 3) compares the M reader's ties too (M13 was trained on the -r5
labels, whose ties over a barline are the print's); +tieall compares M9's and v4's ties too.  Readers with no tie opinion: none
read (missing, open), no tie-aware comparison (homr_t None), and M9 / v4 under +tie / +tie1.

Checks (vetoes, as the production path): an accepted bar is open again when M9's reading does not
fill the metre (fill_bad), when homr's notes need ledger lines the detector does not see (ledger;
rules that name homr) or when a run's head count is off in M9's bar (heads); fill and heads apply
where M9's reading is the accepted one.  Order of the reasons as production: rule, fill_bad, ledger,
heads.  r0 reproduces the production path's agreed bars exactly (tests/test_vote.py; BWV 248
held-out: the same 1,022 bars as reader_job --confirm v4 with head and ledger checks).

Confidence of a decision: the weakest link, the smallest confidence among the agreeing readers
the rule counted (homr 1.0; for K of ANY the K most confident agreeing ones); readers without a
confidence are left out (None when none has one).  An open bar carries the same number for the
support it has, and its reason says what is missing.

Deterministic: pure functions, sorted keys, no clock.

Usage (offline, from separate reader_job outputs of one manifest, each with --confirm none):
  reader_vote.py combine --m9 M9.json [--v4 V4.json] [--head HEAD.json] [--graph G.json]
                         --rule r0 --out OUT.json
  reader_vote.py rejudge VOTE.json --rule r1 --out OUT.json     (another rule on stored opinions)
reader_job --vote RULE [--vote-head PATH] [--vote-graph PATH] does the same in one process.
"""
import argparse
import json
import os
import sys

from . import vote_lifts as L

READERS = ("homr", "m9", "v4", "head", "graph")
# presets (thresholds of r3 and the r5 candidates: chosen on NBA heldout4 + Haydn parts old test
# split only, work/readerx/vote.md)
# Thresholds are picked per model pair on the tuning sets only (NBA heldout4 + Haydn parts test
# split; work/readerx/vote.md).  Round 2 (head t2f0s0, graph r3c0): the confirmer "head or graph"
# is at least as precise as v4 at every threshold on agent A's tie-blind labels, so r3 has none;
# r3o keeps the pick on the round-1 labels.  Round 1 (head g1, graph g3): head 0.999, graph 0.99.
PRESETS = {
    "r0": "homr,m9;1:v4",                       # production: M9 = homr, v4 confirms
    "r1": "homr,m9;1:v4,head,graph",            # M9 = homr and (v4 or head or graph)
    "r2": "homr,m9,head@0.8",                   # M9 = homr and head >= 0.8
    "r3": "homr,m9;1:head,graph",               # M9 = homr and (head or graph) at thresholds
    "r3o": "homr,m9;1:head@0.98,graph",         # r3 with the threshold picked on the old labels
    "r6": "homr;2:m9,v4,head,graph",            # homr confirmed by any two readers (M9 or not)
    # +ctx: the head reader counts only where M9's clef / key is an independent reader's too
    "r1c": "homr,m9;1:v4,head,graph+ctx",
    "r2c": "homr,m9,head@0.8+ctx",
    "r3c": "homr,m9;1:head,graph+ctx",
    "r6c": "homr;2:m9,v4,head,graph+ctx",
    # no homr
    "r0n": "m9,v4",                             # production's confirmer alone
    "r4": "m9;2:v4,head,graph",                 # M9 + two of {v4, head, graph}
    "r7n": "m9,graph",                          # the graph reader confirms (reads barline ties)
    "r8n": "m9,head",                           # the head reader confirms
    "r9n": "m9,head,graph",                     # both
    # round 1 (g1 / g3) thresholds, kept for the record
    "r5c": "homr,m9;1:v4,head@0.999,graph@0.99+ctx",
    "r4t": "m9;2:v4,head@0.98,graph",
}
STATUS = ("agrees", "differs", "open", "low_conf", "missing", "ctx_unconfirmed")
FLAGS = ("ctx", "tie", "tie1", "tiem", "tieall", "fill", "fillc", "tieg", "tie2", "hrange", "lfit",
         "dots", "dots2", "keyd", "keyl", "keyw", "ufill", "cmin", "mv", "breve", "fdot", "vfill", "breve2",
         "mpick", "clefin", "hstem", "tupl", "halfb", "ddot", "keyc", "keyin") + L.LIFTS
# +sysfill, +ctie, +gconf, +clefw: narrow lifts of the checks for chord bars (vote_lifts).  They only add
# accepted bars; such a bar says so ("vote": "lifted").
# Strand wrongbars (26 Dec 2026; work/wrongbars/REPORT.md): four refusals for the classes of wrong
# bars the vote accepted on the gate sets, the held-out Schöpfung numbers and eleven other prints.
# Each stands on something the print or homr's own models show, not on the readers' agreement:
# +dots: homr's bar is open when the detector shows another number of augmentation dots beside a
#   note than homr's duration has (reader_job "dots_ok" False, ink_dots; reason dots:missed /
#   dots:extra).  DOTS_KINDS: the kinds that open a bar.
# +dots2 (round 6, work/round6/REPORT.md): +dots with a wider second-dot window (up to 2.0 staff
#   spaces behind the first dot, +dots: 1.0) and a guard: a dot behind
#   head-class ink at which no note of homr's stands (an old-style quarter rest, marked by the
#   detector as hollow head + stem + dot) is not the note's, and a dot too many at one chord that
#   a dot too few at another chord of the bar balances is homr's own dot at a misplaced note
#   (ink_dots; reader_job "dots2_ok" False; reason dots2:missed).
# +keyd: open when the key signature of the bar's line is in doubt (homr's clef/key model reads
#   another key at the line start than the reading stands on, and the system's other staffs did
#   not settle it) and a note of the bar stands on a step the two keys alter differently (reason
#   key_doubt).  The readers take the key from homr: their agreement says nothing about it.
#   +keyl: the same for every bar of such a line with notes, whatever their steps.
# +keyw (round 6, work/round6/REPORT.md): the key witness.  The readers' pitches stand on homr's key,
#   so their agreement says nothing about it.  A bar is open (reason key_unconfirmed) when no witness
#   of its own confirms the key of its line (reader_job.key_verdict: homr's clef/key model at
#   p >= 0.9, the key M9 and v4 read on the line themselves) and a note of the bar stands on a step
#   the key and another key read there (model, brace partner, readers) alter differently.  Other
#   than +keyd it also covers a key homr's key guard set against the model by the system's other
#   staffs, and it lets a reader confirm what the model is unsure of.
# +ufill: +fill without the condition that the differing reader's own bar has the usual length:
#   a homr bar shorter than the part's usual bar is open when M9 or v4 reads another bar (reason
#   homr_short:READERS).  A short bar both sequence readers read as homr does (a pickup, a bar
#   split at the line end) stays.
# +mv: open when M9 and v4 both answer and read the same bar, which is not homr's (m9_v4_agree).
# +cmin: a reader whose confidence in its own reading is below CONF_MIN does not count as agreeing:
#   every reader the rule names (the ALL list and the K of ANY; not homr, which has no
#   confidence) without a threshold of its own gets CONF_MIN (status low_conf), and so do the
#   witnesses of +tieg / +tie2.
# +lfit leaves out a note whose head stands off the height of its pitch; the bar says how far
#   (checks "ledger_off", staff spaces).  A refusal for such a note was measured and not made
#   (review of 26 Dec 2026, work/wrongbars/REPORT.md): of the bars accepted on the seven sets 94
#   have one, all right; the 35 wrong bars with one are open by other checks.
# Strand wrongbars2 (28 Dec 2026; work/wrongbars2/REPORT.md), three more refusals, off by default:
# +breve: homr writes a whole note where the print has a breve (homr has no breve, and the readers
#   confirm the whole note).  A bar is open (reason breve:strokes) when a note homr reads as a whole
#   note or longer, but shorter than a breve, stands between the two short upright strokes of a
#   breve (ink_breve; reader_job "breve_ok" False, the place in "breve_ev").
# +fdot: +dots2 looks for a note's first dot up to 4 staff spaces behind the head; Novello sets some
#   further off.  Beyond that a dot component is as often a staccato dot, a repeat sign or a rest's part,
#   so it counts only where homr's bar is also shorter than the part's usual bar: reason fdot:missed
#   (ink_dots.far_dots; reader_job "fdot_ok").
# +vfill: homr's bar has another length than the same bar of the system's other staffs: at least
#   reader_job.VFILL_MIN other staffs with notes have one common length, more than half of those with
#   notes.  +fill compares with the part's own usual bar, which says nothing where homr misreads
#   the part's values all along the page.  Reason vfill:over / vfill:under (reader_job "vfill").
# +breve2 (strand squarebreve; work/squarebreve/REPORT.md), off by default: +breve looks only where the detector shows
#   a head.  The square breve of the 19th-century prints has none, and a round breve's strokes may be part of it.
#   A bar is open (reason breve2:body) when at a note homr reads as a whole note the ink shows a body between two
#   upright strokes that touch it and stand out over it (ink_breve.body; reader_job "breve2_ok" False, "breve2_ev").
# +mpick (strand metrepick, 28 Dec 2026; work/metrepick/REPORT.md), off by default: where M9's bar does not fill
#   the bar in every voice, its most probable reading that does (metre_pick; reader_job "mpick") takes the place
#   of its word, with that reading's confidence and its own fill and head checks.  Only a sure pick
#   (MPICK_MARGIN); a word that agrees with homr is replaced only by a pick that agrees too
#   (else M9's fill veto of homr's bar would be lost with the word).  The decision says so ("mpick").
# +clefin (strand clefline; work/clefline/REPORT.md), off by default: a clef printed inside the line.  All readers take
#   homr's clef; where homr misses the change they agree on wrong pitches.  A bar is open (reason clefin:missed or
#   clefin:last) from the place where the ink's clef and the clef homr's notes stand in part, to
#   where a later clef brings them together again (ink_clef.page_check; reader_job "clefin_ok" False, "clefin_ev").
# +hstem (strand sharederr, 29 Dec 2026; work/sharederr/REPORT.md), off by default: homr writes a half note where the print has a
#   whole one (the two heads of old engravings look alike).  A bar is open (reason hstem:none) when at a note homr reads as a
#   half note, dotted or not, the ink shows a head and no stem, and with that note as a whole one the bar has the length of
#   another staff of the system (ink_stem; reader_job "hstem_ok" False, "hstem_ev").
# +tupl (the same strand), off by default: homr's bar is longer than the same bar of the system's other staffs by exactly
#   what triplets take away from its notes: a triplet read at full value (often printed without a figure), or a tremolo of three or
#   six written as one dotted note.  Reason tupl:over (reader_job.tuplet_over; "tupl_ok" False, "tupl_ev": both lengths).
# +halfb (the same strand), off by default: homr's bar is exactly half as long as the same bar of the other staffs: whole notes read
#   as halves, eighths with a tremolo stroke read as 16ths.  Reason halfb:half (reader_job.half_bars; "halfb_ok" False, "halfb_ev").
# +ddot (31 Dec 2026; work/ddot/REPORT.md), off by default: homr reads a double dot as one dot, the readers confirm it, and +fill is
#   blind where the whole part does so.  A bar is open (reason ddot:hole) when a dotted value, a rest too, and the short note after it
#   leave a hole of that short note (dotted eighth, 32nd, hole of a 32nd).  reader_job.dot_hole; "ddot_ok" False, "ddot_ev".
# +keyc (strand b9wrong, 1 Jan 2027; work/b9wrong/REPORT.md), off by default: the strict form of +keyw.  homr gives a staff the key of
#   the others of its system where its own signature differs (transposing parts), the readers take it over and agree on wrong signs.
#   A bar is open (reason key_against) when the clef/key model (p >= 0.9) and both sequence readers read the same other key on the
#   line, and a note of the bar stands on a step the two keys alter differently.  The data of +keyw (key_against()).
# +keyin (the same strand), off by default: a signature printed inside the line that homr does not take over: every bar after it is read
#   in the old key by all.  A bar is open (reason keyin:missed) from there to the next signature or the line's end when a note of it
#   takes its sign from the old key (ink_key.page_check; reader_job "keyin_ok" False, "keyin_ev").
# +dots, +keyd, +keyl, +keyw, +ufill, +mv, +breve, +fdot, +vfill, +breve2, +mpick, +clefin, +hstem, +tupl, +halfb, +ddot, +keyc, +keyin are checks of homr's bar: only for
# rules anchored on homr.
# The data of a check comes from reader_job; a vote asked for a check its input does not carry
# is an error (vote_job), and a bar the check could not look at says so ("key_check":
# "not_checked:WHY") and is not refused.
CONF_MIN = 0.1
DOTS_KINDS = ("missed",)
HOMR_FLAGS = ("dots", "dots2", "keyd", "keyl", "keyw", "ufill", "mv", "breve", "fdot", "vfill", "breve2", "mpick", "clefin",
              "hstem", "tupl", "halfb", "ddot", "keyc", "keyin") + L.LIFTS
# +mpick: the least margin (log probability) over the next reading that fills the bar with other notes.  Gate pages,
# three M models together, half A / half B, how often a pick is right: margin below 1 25 of 89 / 31 of 110, 1 to 3
# 38 of 80 / 42 of 78, above 3 31 of 36 / 29 of 35, no other full reading 155 of 238 / 137 of 221.  "cost" and
# "conf" say less.
MPICK_MARGIN = 1.0
# +tieg / +tie2 take M9 as a witness of homr's ties: only an M model whose labels carry the ties
# over barlines may be one (M9's labels leave them out: it would "confirm" every bar homr gives
# no tie).  sha256 of the M models trained with them: M13 (round 3), M15 (m15bs0, round 5),
# M16 seed 0 (round 6: M15's label sets and the verified words of 14 other prints, ties as printed).
TIE_TRAINED_M = ("b993ec42ba028c6e60e34d057b7fac71fa7a95bc20a0142e15ed1c7a01f9d82f",
                 "c817244f0753c9687c7d7ca6bc6fdf544ceb4f43d00a3aa94c33d14f21f9403f",
                 "c0d96d1f786c834366d7b12798aa17f01df44ba40c34a0a5829b7e44d85650de",
                 # M19W seed 0, M20 seeds 0 and 1 (round 10)
                 "5dbd294e667c1d05481ce8ba3d4a3927ac41fc07aed9328ee95a7d508ddb1793",
                 "7f3c0b9c52e5bceba5d39fe9ea9454bff463c713ae1e0b79f9f623e96b406d9b",
                 "bc00354404c8c454eda137f6392d660eed5a5b4a7a5e238759ea9bf9fb1aef17")
# +hrange (strand vetoes, 26 Dec 2026): the head count veto counts only the detector's heads within
# ink_heads.RANGE staff spaces of the reading's lowest and highest head (reader_job "heads_rng_ok"),
# not every head of the strip: a reader strip is 16 staff spaces high and shows the heads of the
# neighbour staves of a full score, and text.  checks: "heads" = the production count's verdict
# always, "heads_rng" = the range count's; a rule with +hrange takes heads_rng and, where that
# is None (not counted), heads.
# +lfit: the ledger veto leaves out a note whose printed height does not fit its pitch in the bar's
# clef on the staff the check took (reader_job.LEDGER_FIT staff spaces): there the check compares
# the ledger lines of another place (the height of another head of a chord, a neighbour staff).
# checks: "ledger" = the production verdict always, "ledger_fit" = that of +lfit; a rule with
# +lfit takes ledger_fit and, where that is None, ledger.  (Outputs made before the review of 26 Dec 2026 hold
# the narrow verdicts as "heads" / "ledger" and the production ones as "heads_all" /
# "ledger_all": norm_checks reads both.)
# +tieg / +tie2 (strand vetoes, 26 Dec 2026; with +tie): a tie objection of one tie reader alone is
# overruled when the other tie reader and M9 both have homr's notes and homr's ties (three
# readings of the ties against one).  +tieg: only the graph reader's objection can be overruled;
# +tie2: the head reader's too.  The decision then says "overruled": "tie:READER".
# Measured (work/vetoes/REPORT.md; gate sets, the verified pages ho and np, 14,866 bars): accepted
# right bars +52 (+hrange), +33 (+lfit) on ho and np and +15 / +22 on the gate sets, +30 (+tieg) or
# +50 (+tie2) and +12 / +21, no accepted wrong bar more on any set; the four wrong gate bars the
# ledger veto catches stay open.  All off by default.
TIE_OVER = {"tieg": ("graph",), "tie2": ("graph", "head")}
# +fill / +fillc (round 5, 26 Dec 2026): the readers whose own fill check (reader_job "fill_ok": the
# reader's bar has the part's usual length) is an opinion on homr's bar: the two sequence readers,
# whose fill checks are the production ones (M9's fill_bad, v4's confirm_fill_ok).
FILL_READERS = ("m9", "v4")
# +tie / +tie1: the readers whose ties are compared with homr's: the head and graph readers,
# trained with the BWV 248 text's ties (round 2).  M9 and v4 were trained on labels that leave out
# most ties over a barline (graph-r2.md 1.4): their ties are no opinion there.  +tieall: all four.
TIE_READERS = {"tie": ("head", "graph"), "tie1": ("head", "graph"),
               "tiem": ("m9", "head", "graph"), "tieall": ("m9", "v4", "head", "graph")}


def parse_rule(spec):
    """preset name or spec -> {"name", "spec", "all": [(reader, thr)], "k", "any": [...]}."""
    name = spec
    flags = set()

    def strip(x):
        body, *fl = x.split("+")
        for f in fl:
            if f not in FLAGS:
                raise ValueError(f"vote rule {x!r}: unknown flag +{f} (one of {FLAGS})")
            flags.add(f)
        return body
    body = strip(spec)
    body = strip(PRESETS.get(body, body))      # a preset name may carry flags too ("r1c+tie")
    if len({"tie", "tie1", "tiem", "tieall"} & flags) > 1:
        raise ValueError(f"vote rule {spec!r}: one tie flag at most")
    if {"tieg", "tie2"} & flags and "tie" not in flags:
        raise ValueError(f"vote rule {spec!r}: +tieg / +tie2 need +tie")
    if {"tieg", "tie2"} <= flags:
        raise ValueError(f"vote rule {spec!r}: +tieg or +tie2, not both")
    if "mpick" in flags and {"mv", "ufill"} & set(flags):
        raise ValueError(f"vote rule {spec!r}: +mpick with +mv or +ufill is not supported (they object with M9's "
                         "own word, which the pick replaces)")
    spec = body + "".join(f"+{f}" for f in sorted(flags))
    ctx = "ctx" in flags

    def items(s):
        out = []
        for it in s.split(","):
            it = it.strip()
            if not it:
                continue
            r, _, t = it.partition("@")
            if r not in READERS:
                raise ValueError(f"vote rule {spec!r}: unknown reader {r!r} (one of {READERS})")
            out.append((r, float(t) if t else None))
        return out
    head, _, tail = body.partition(";")
    al = items(head)
    if not al:
        raise ValueError(f"vote rule {spec!r}: no reader before ';'")
    k, an = 0, []
    if tail:
        ks, _, rest = tail.partition(":")
        k, an = int(ks), items(rest)
        if not 0 <= k <= len(an):
            raise ValueError(f"vote rule {spec!r}: K={k} of {len(an)} readers")
    names = [r for r, _ in al + an]
    if len(set(names)) != len(names):
        raise ValueError(f"vote rule {spec!r}: a reader named twice")
    tie = next((f for f in ("tie", "tie1", "tiem", "tieall") if f in flags), None)
    over = next((TIE_OVER[f] for f in ("tieg", "tie2") if f in flags), None)
    if "cmin" in flags:
        al = [(r, CONF_MIN if t is None and r != "homr" else t) for r, t in al]
        an = [(r, CONF_MIN if t is None and r != "homr" else t) for r, t in an]
    homr_only = sorted(f for f in HOMR_FLAGS if f in flags)
    if homr_only and al[0][0] != "homr":
        raise ValueError(f"vote rule {spec!r}: +{' +'.join(homr_only)} check homr's bar: "
                         "only for a rule anchored on homr")
    return {"name": name, "spec": spec, "all": al, "k": k, "any": an, "ctx": ctx, "tie": tie,
            "fill": "fill" in flags or "ufill" in flags, "fillc": "fillc" in flags,
            "fill_veto": "fill" in flags,
            **({f: True for f in ("dots", "dots2", "keyd", "keyl", "keyw", "ufill", "cmin", "mv",
                                 "breve", "fdot", "vfill", "breve2", "mpick", "clefin", "hstem",
                                 "tupl", "halfb", "ddot", "keyc", "keyin") if f in flags}),
            **({"lifts": [f for f in L.LIFTS if f in flags]} if set(L.LIFTS) & flags else {}),
            **({"tie_over": over} if over else {}),
            **({"hrange": True} if "hrange" in flags else {}),
            **({"lfit": True} if "lfit" in flags else {})}


def own_status(op, thr):
    """a reader's own answer: missing / open / low_conf / answers."""
    if op is None or op.get("reading") is None:
        return "missing"
    if op.get("open"):
        return "open"
    if thr is not None and op.get("conf") is not None and op["conf"] < thr:
        return "low_conf"
    return "answers"


# readers that take another reader's clef and key (reader_job --headread: M9's); +ctx: their
# agreement counts only where an independent reader read the staff with the same clef and key
DEPENDS = {"head": ("m9", ("v4", "graph"))}


def own_ctx(op):
    """the clef/key a reader vouches for itself.  A bar read on homr's checked clef (reader_job
    --checked-clef, "ctx_src" homr): the clef the reader read on the bar's line itself
    ("ctx_line"; None = it read none there) or, in outputs without that key, on the part
    ("ctx_own").  Else the ctx it used (its own, as without the option)."""
    if op.get("ctx_src") == "homr":
        return op["ctx_line"] if "ctx_line" in op else op.get("ctx_own")
    return op.get("ctx")


def ctx_confirmed(ops, reader):
    """+ctx: the clef/key of the reader the dependent one takes them from, read the same by an
    independent reader of the bar ITSELF (own_ctx: with --checked-clef every reader stands on
    homr's clef, so the ctx used says nothing).  True where no reader carries a ctx (labelled
    staves compare staff positions, no clef involved)."""
    parent, indep = DEPENDS[reader]
    pc = (ops.get(parent) or {}).get("ctx")
    if pc is None:
        return True
    return any(own_ctx(ops.get(r) or {}) == pc for r in indep)


def norm_checks(ch):
    """checks of a bar with the production verdicts as "heads" / "ledger" and the narrow ones as
    "heads_rng" / "ledger_fit", whatever the age of the output (see +hrange / +lfit above)."""
    if not ch or ("heads_all" not in ch and "ledger_all" not in ch):
        return ch
    ch = dict(ch)
    if "heads_all" in ch:
        ch["heads_rng"], ch["heads"] = ch.get("heads"), ch.pop("heads_all")
    if "ledger_all" in ch:
        ch["ledger_fit"], ch["ledger"] = ch.get("ledger"), ch.pop("ledger_all")
    return ch


def status(anchor, ops, reader, thr, ctx=False):
    """one reader's status against the anchor's reading: agrees / differs / open / low_conf /
    missing / ctx_unconfirmed (the anchor answers)."""
    s = _status(anchor, ops, reader, thr)
    if ctx and s == "agrees" and reader in DEPENDS and not ctx_confirmed(ops, reader):
        return "ctx_unconfirmed"
    return s


def _status(anchor, ops, reader, thr):
    if reader == "homr":
        # homr agrees with an anchor reader whose reading equals homr's
        h = (ops.get(anchor) or {}).get("homr") if "homr" in ops else None
        return "missing" if h is None else ("agrees" if h else "differs")
    op = ops.get(reader)
    s = own_status(op, thr)
    if s != "answers":
        return s
    if anchor == "homr":
        h = op.get("homr")
        return "missing" if h is None else ("agrees" if h else "differs")
    return "agrees" if op["reading"] == ops[anchor]["reading"] else "differs"


def key_against(kw):
    """+keyc: the key that the clef/key model (p >= 0.9) and both sequence readers read on the bar's line, where it is not the key the
    bar stands on and a note of the bar stands on a step the two alter differently; else None.  kw: reader_job.key_verdict"""
    kw = kw or {}
    k, ln = kw.get("read"), kw.get("lines") or {}
    if kw.get("state") != "doubt" or not kw.get("hit") or k is None or k == kw.get("key") or (kw.get("p") or 0) < 0.9:
        return None
    return k if ln.get("m9") == k and ln.get("v4") == k else None


def decide(rule, ops, checks=None):
    """rule: parse_rule(); ops: {reader: {"reading", "conf", "open", "homr"}} ("homr" of a
    reader: True / False = its reading equals homr's, None / absent = no homr there; the entry
    "homr": {} marks a bar that has a homr reading); checks: {"fill": bool, "heads": bool|None,
    "ledger": bool|None} of the bar (True / None = passes; ledger True = mismatch).
    -> {"accepted", "agree": readers whose reading is the anchor's (thresholds aside, every
    reader of the bar), "reason", "conf", "status": {reader: status}}."""
    anchor, a_thr = rule["all"][0]
    if anchor == "homr":
        a_st = "agrees" if "homr" in ops else "missing"
    else:
        a_st = own_status(ops.get(anchor), a_thr)
        a_st = "agrees" if a_st == "answers" else a_st
    st, reasons = {anchor: a_st}, []

    def conf_of(r):
        return 1.0 if r == "homr" else (ops.get(r) or {}).get("conf")
    if a_st != "agrees":
        reasons.append(f"{anchor}_{a_st}")
        used = []
    else:
        used = [anchor]
        for r, thr in rule["all"][1:]:
            st[r] = status(anchor, ops, r, thr, rule["ctx"])
            if st[r] == "agrees":
                used.append(r)
            else:
                reasons.append(f"{r}_{st[r]}")
        ag = []
        for r, thr in rule["any"]:
            st[r] = status(anchor, ops, r, thr, rule["ctx"])
            if st[r] == "agrees":
                ag.append(r)
        if len(ag) < rule["k"]:
            reasons.append(f"need_{rule['k']}_of:" + ",".join(f"{r}_{st[r]}" for r, _ in rule["any"]))
        # the K most confident agreeing ones count (ties: reader order)
        ag.sort(key=lambda r: (-(conf_of(r) if conf_of(r) is not None else 2.0), READERS.index(r)))
        used += ag[:rule["k"]]
    agree = []
    for r in READERS:
        if r != anchor and r not in ops:
            continue
        if r == anchor:
            ok = a_st == "agrees"
        else:
            ok = a_st == "agrees" and status(anchor, ops, r, None) == "agrees"
            st.setdefault(r, status(anchor, ops, r, None) if a_st == "agrees" else "missing")
        if ok:
            agree.append(r)
    accepted = not reasons
    overruled = None
    names = {r for r, _ in rule["all"] + rule["any"]}
    checks = norm_checks(checks)
    if accepted and checks:
        # M9's checks where M9's reading is the accepted one; ledger (homr's notes) for rules
        # that name homr.  +hrange / +lfit: the narrow verdict, the production one where the
        # narrow check has none
        heads, ledger = checks.get("heads"), checks.get("ledger")
        if rule.get("hrange") and checks.get("heads_rng") is not None:
            heads = checks["heads_rng"]
        if rule.get("lfit") and checks.get("ledger_fit") is not None:
            ledger = checks["ledger_fit"]
        if "m9" in agree and checks.get("fill") is False:
            accepted, reasons = False, ["fill_bad"]
        elif "homr" in names and ledger is True:
            accepted, reasons = False, ["ledger"]
        elif "m9" in agree and heads is False:
            accepted, reasons = False, ["heads"]
    if accepted and rule.get("tie") and "homr" in names:
        # +tie: a tie reader that has homr's notes (pitch level) but other ties (per note, the
        # tie into the next bar included) opens the bar; a reader without a reading, open, or
        # without a tie-aware comparison (homr_t None) has no tie opinion.  +tie1: and at least
        # one tie reader has homr's notes and ties.
        tr = [r for r in TIE_READERS[rule["tie"]] if r in ops and not ops[r].get("open")
              and ops[r].get("homr") and ops[r].get("homr_t") is not None]
        bad = [r for r in tr if ops[r]["homr_t"] is False]
        if len(bad) == 1 and bad[0] in (rule.get("tie_over") or ()):
            # +tieg / +tie2: one tie reader alone against homr's ties, the other tie reader and
            # M9 with homr's notes and ties: the objection is overruled
            # A witness counts as the rule counts a reader: its threshold (+cmin), +ctx
            thr = dict(rule["all"] + rule["any"])

            def with_homr(r):
                t = thr.get(r, CONF_MIN if rule.get("cmin") else None)
                return r in ops and ops[r].get("homr_t") is True \
                    and status("homr", ops, r, t, rule["ctx"]) == "agrees"
            other = [r for r in TIE_READERS["tie"] if r != bad[0]]
            if all(with_homr(r) for r in other + ["m9"]):
                overruled, bad = "tie:" + bad[0], []
        if bad:
            accepted, reasons = False, ["tie:" + ",".join(bad)]
        elif rule["tie"] == "tie1" and not tr:
            accepted, reasons = False, ["tie_unconfirmed"]
    if accepted and rule.get("fillc") and "homr" in names:
        # +fillc: M9's fill veto for v4 too: an agreeing fill reader whose own bar does not fill the
        # metre (M9 is covered by fill_bad above)
        bad = [r for r in FILL_READERS if r != "m9" and r in agree
               and (ops.get(r) or {}).get("fill_ok") is False]
        if bad:
            accepted, reasons = False, ["fill_bad:" + ",".join(bad)]
    if accepted and rule.get("fill_veto", rule.get("fill")) and anchor == "homr" and checks \
            and checks.get("homr_fill") == "under":
        # +fill: homr's bar is shorter than the part's usual bar and a fill reader that reads
        # the bar differently has a bar of the usual length: homr most likely lost length (a
        # missed augmentation dot), whatever the other readers share with it.  A short bar that
        # the differing reader reads short too (a pickup, a bar split at the line end) stays.
        diff = [r for r in FILL_READERS if own_status(ops.get(r), None) == "answers"
                and ops[r].get("homr") is False and ops[r].get("fill_ok") is True]
        if diff:
            accepted, reasons = False, ["homr_fill:" + ",".join(diff)]
    if accepted and rule.get("ufill") and anchor == "homr" and checks \
            and checks.get("homr_fill") == "under":
        # +ufill: homr's bar is short and a sequence reader reads another bar, of whatever length
        diff = [r for r in FILL_READERS if own_status(ops.get(r), None) == "answers"
                and ops[r].get("homr") is False]
        if diff:
            accepted, reasons = False, ["homr_short:" + ",".join(diff)]
    if accepted and rule.get("mv") and anchor == "homr":
        # +mv: the two sequence readers (M9 / M13 and v4, trained apart) both answer and read the
        # same bar, which is not homr's: two against the head and graph readers that share homr's
        # heads and durations (a dot homr lost and made up for with a rest)
        m, v = ops.get("m9"), ops.get("v4")
        if own_status(m, None) == "answers" and own_status(v, None) == "answers" \
                and m.get("homr") is False and v.get("homr") is False \
                and m.get("reading") and m.get("reading") == v.get("reading") \
                and all(m["reading"] != (ops.get(r) or {}).get("reading") for r in agree):
            accepted, reasons = False, ["m9_v4_agree"]
    if accepted and rule.get("dots") and anchor == "homr" and checks \
            and checks.get("dots") is False:
        kinds = [k for k in (checks.get("dots_why") or []) if k in DOTS_KINDS]
        if kinds:
            accepted, reasons = False, ["dots:" + ",".join(kinds)]
    if accepted and rule.get("dots2") and anchor == "homr" and checks \
            and checks.get("dots2") is False:
        kinds = [k for k in (checks.get("dots2_why") or []) if k in DOTS_KINDS]
        if kinds:
            accepted, reasons = False, ["dots2:" + ",".join(kinds)]
    if accepted and (rule.get("keyd") or rule.get("keyl")) and anchor == "homr" and checks:
        kd = checks.get("key_doubt")
        if kd and not kd.get("system") and (kd.get("hit") or rule.get("keyl")):
            accepted, reasons = False, ["key_doubt"]
    if accepted and rule.get("keyw") and anchor == "homr" and checks:
        kw = checks.get("key_wit")
        if kw and kw.get("state") == "doubt" and kw.get("hit"):
            accepted, reasons = False, ["key_unconfirmed"]
    if accepted and rule.get("keyc") and anchor == "homr" and checks and key_against(checks.get("key_wit")) is not None:
        accepted, reasons = False, ["key_against"]
    if accepted and anchor == "homr" and checks:
        if rule.get("breve") and checks.get("breve") is False:
            accepted, reasons = False, ["breve:strokes"]
        elif rule.get("breve2") and checks.get("breve2") is False:
            accepted, reasons = False, ["breve2:body"]
        elif rule.get("hstem") and checks.get("hstem") is False:
            accepted, reasons = False, ["hstem:none"]
        elif rule.get("tupl") and checks.get("tupl") is False:
            accepted, reasons = False, ["tupl:over"]
        elif rule.get("halfb") and checks.get("halfb") is False:
            accepted, reasons = False, ["halfb:half"]
        elif rule.get("ddot") and checks.get("ddot") is False:
            accepted, reasons = False, ["ddot:hole"]
        elif rule.get("clefin") and checks.get("clefin") is False:
            accepted, reasons = False, ["clefin:" + (checks.get("clefin_ev") or {}).get("why", "clef")]
        elif rule.get("keyin") and checks.get("keyin") is False:
            accepted, reasons = False, ["keyin:missed"]
        elif rule.get("fdot") and checks.get("fdot") is False:
            accepted, reasons = False, ["fdot:missed"]
        elif rule.get("vfill") and checks.get("vfill") in ("over", "under"):
            accepted, reasons = False, ["vfill:" + checks["vfill"]]
    if not accepted:
        overruled = None
    cs = [conf_of(r) for r in used if conf_of(r) is not None]
    return {"accepted": accepted, "agree": agree,
            "reason": "accepted" if accepted else ";".join(reasons),
            "conf": round(min(cs), 4) if cs else None, "status": dict(sorted(st.items())),
            **({"overruled": overruled} if overruled and accepted else {})}


# ---------------------------------------------------------------------------------------------
# reader_job outputs

VETO_WHY = ("heads", "ledger", "shift")


def homr_fill(length, usual):
    """homr's bar against the part's usual bar length (both in quarters): "ok" / "under" / "over";
    None without a usual length or for a bar without length (no opinion)."""
    if usual is None or length is None or not length:
        return None
    return "ok" if length == usual else ("under" if length < usual else "over")


def job_opinions(out, homr=True, fill=False):
    """a reader_job output (--confirm none; checks may have been applied) -> {bar id: opinion}.
    The raw agreement with homr: agrees, or vetoed by a check (why heads / ledger / shift).
    fill (+fill / +fillc rules): the opinion keeps the reader's own fill check."""
    ops = {}
    for k, b in out["bars"].items():
        raw = bool(b["agrees"]) or b.get("why") in VETO_WHY
        op = {"reading": b.get("reading"), "conf": b.get("conf"),
              "open": b.get("open") or b.get("hr_open") or None}
        # ctx_src / ctx_own: reader_job --checked-clef (the clef source of the bar)
        for key in ("ctx", "ctx_src", "ctx_own", "ctx_line", "ctx_confirmed", "ctx_unchecked",
                    "reading_t", "homr_t", "align", "key_line") \
                + (("fill_ok",) if fill else ()):
            if key in b:
                op[key] = b[key]
        if "homr_tc" in b:                    # +ctie
            op["homr_tc"] = b["homr_tc"]
        if homr:
            op["homr"] = raw
        if "mpick" in b:                      # +mpick / INKMAP_MPICK_RECORD
            op["mpick"] = b["mpick"]
        if b.get("clefw"):                    # +clefw: the reader's bar on homr's clef
            op["clefw"] = dict(job_opinions({"bars": {k: b["clefw"]}}, homr, True)[k],
                               **{c: b["clefw"][c] for c in ("heads_ok", "heads_rng_ok") if c in b["clefw"]})
        ops[k] = op
    return ops


def job_checks(m9out, ledger=None, fill=False, hrange=False, ledger_fit=None):
    """per bar of M9's reader_job output: {"fill", "heads", "ledger"}; ledger: {bar id: bool}
    (reader_job's ledger_bad), else recovered from M9's why "ledger".  fill (+fill rules): also
    "homr_fill", reader_job's verdict on homr's own bar length (homr_fill()).  "heads" and
    "ledger" are the production verdicts always.  hrange (+hrange): also "heads_rng", the range
    count's verdict (M9's "heads_rng_ok").  ledger_fit (+lfit; {bar id: bool}, the check without
    the notes whose height does not fit): also "ledger_fit", and "ledger_off" (M9's bar: how far
    the notes left out stand off, staff spaces).  decide() chooses by the rule's flags."""
    ch = {}
    for k, b in m9out["bars"].items():
        lb = ledger.get(k) if ledger is not None else (b.get("why") == "ledger" or None)
        ch[k] = {"fill": b.get("fill_ok"), "heads": b.get("heads_ok"),
                 "ledger": bool(lb) if lb is not None else None}
        if fill:
            ch[k]["homr_fill"] = b.get("homr_fill")
        if hrange:
            ch[k]["heads_rng"] = b.get("heads_rng_ok")
        if ledger_fit is not None:
            lf = ledger_fit.get(k)
            ch[k]["ledger_fit"] = bool(lf) if lf is not None else None
            if b.get("ledger_off"):
                ch[k]["ledger_off"] = b["ledger_off"]
        if "dots_ok" in b:                    # +dots (reader_job)
            ch[k]["dots"] = b["dots_ok"]
            if b.get("dots_why"):
                ch[k]["dots_why"] = b["dots_why"]
        if "dots2_ok" in b:                   # +dots2 / INKMAP_DOTS2_RECORD (reader_job)
            ch[k]["dots2"] = b["dots2_ok"]
            if b.get("dots2_why"):
                ch[k]["dots2_why"] = b["dots2_why"]
        if "key_check" in b:                  # +keyd / +keyl (reader_job): ok / doubt / not_checked:WHY
            ch[k]["key_check"] = b["key_check"]
        if b.get("key_doubt"):
            ch[k]["key_doubt"] = b["key_doubt"]
        if "keyw" in b:                       # +keyw / INKMAP_KEY_RECORD (reader_job.key_verdict)
            ch[k]["keyw"] = b["keyw"]
        if b.get("key_wit"):
            ch[k]["key_wit"] = b["key_wit"]
        for key, name in (("breve_ok", "breve"), ("fdot_ok", "fdot"), ("vfill", "vfill"), ("breve2_ok", "breve2"),
                          ("clefin_ok", "clefin"), ("hstem_ok", "hstem"), ("tupl_ok", "tupl"),
                          ("halfb_ok", "halfb"), ("ddot_ok", "ddot"), ("keyin_ok", "keyin")):
            if key in b:                      # +breve / +fdot / +vfill / +breve2, INKMAP_WRONGBARS_RECORD (reader_job)
                ch[k][name] = b[key]
        if b.get("clefin_ev"):                # +clefin: why, the ink's clef and homr's, the sign's place and score
            ch[k]["clefin_ev"] = b["clefin_ev"]
        if b.get("keyin_ev"):                 # +keyin: the signature's place, its key and homr's
            ch[k]["keyin_ev"] = b["keyin_ev"]
        for key in ("sys_fill", "clef_wit"):  # +sysfill, +clefw (reader_job)
            if key in b:
                ch[k][key] = b[key]
    return ch


def checks_run(top, ledger_fit=None, stored=False):
    """the checks of the rule flags that a reading was made with: reader_job's "checks_run" of
    the M9 output (kept in the vote output); for outputs without it what the bars show (stored:
    the bars of a vote output, else of an M9 output; ledger_fit: vote_job's argument)."""
    if "checks_run" in top:
        return set(top["checks_run"])
    bars = list(top["bars"].values())
    if stored:
        chs = [norm_checks(b.get("checks")) or {} for b in bars]
        keys = {"dots": "dots", "dots2": "dots2", "keyd": "key_check", "keyw": "keyw", "hrange": "heads_rng",
                "lfit": "ledger_fit", "breve": "breve", "fdot": "fdot", "vfill": "vfill", "breve2": "breve2",
                "clefin": "clefin", "hstem": "hstem", "tupl": "tupl", "halfb": "halfb", "ddot": "ddot",
                "keyin": "keyin"}
        return {name for name, key in keys.items() if any(key in ch for ch in chs)}
    run = {name for name, key in (("dots", "dots_ok"), ("dots2", "dots2_ok"), ("keyd", "key_check"), ("keyw", "keyw"),
                                  ("hrange", "heads_rng_ok"), ("breve", "breve_ok"), ("fdot", "fdot_ok"),
                                  ("vfill", "vfill"), ("breve2", "breve2_ok"), ("clefin", "clefin_ok"),
                                  ("hstem", "hstem_ok"), ("tupl", "tupl_ok"), ("halfb", "halfb_ok"), ("ddot", "ddot_ok"),
                                  ("keyin", "keyin_ok"))
           if any(key in b for b in bars)}
    if not any("heads_ok" in b for b in bars):
        run.add("hrange")                     # no bar has a head count at all: nothing is missing
    return run | ({"lfit"} if ledger_fit is not None else set())


def check_data(rule, top, ledger_fit=None, stored=False):
    """A vote must not take a missing check for "no objection": ValueError when the rule asks for
    a check the readings were not made with (checks_run), or for +tieg / +tie2 with an M model
    that is no witness of ties.  top: the M9 output (vote_job) or a vote output (rejudge)."""
    if not top["bars"]:
        return
    run = checks_run(top, ledger_fit, stored)
    need = {"dots": "dots", "dots2": "dots2", "keyd": "keyd", "keyl": "keyd", "keyw": "keyw", "lfit": "lfit",
            "hrange": "hrange", "breve": "breve", "fdot": "fdot", "vfill": "vfill", "breve2": "breve2",
            "mpick": "mpick", "clefin": "clefin", "hstem": "hstem", "tupl": "tupl", "halfb": "halfb", "ddot": "ddot",
            "keyc": "keyw", "keyin": "keyin", **{f: f for f in L.LIFTS if f != "gconf"}}
    miss = sorted({"+" + f for f, c in need.items() if (rule.get(f) or f in rule.get("lifts", ())) and c not in run})
    msg = []
    if miss:
        msg.append("the readings were not made with " + " ".join(miss)
                   + " (reader_job --vote with these flags writes the checks)")
    if rule.get("tie_over"):
        m = (top.get("vote", {}).get("readers", {}).get("m9") or {}) if stored else top
        if m.get("model_sha256") not in TIE_TRAINED_M:
            msg.append(f"+tieg / +tie2: the M model {m.get('model')} is not one of TIE_TRAINED_M "
                       "(its ties are no witness of homr's)")
    if msg:
        raise ValueError(f"vote rule {rule['name']!r}: " + "; ".join(msg))


def decide_bar(rule, bops, checks, bar):
    """the decision for a bar of a job (_decide_bar), and where that leaves the bar open the rule's lifts
    (vote_lifts): the bar is accepted if it passes with them; "lifted" then says why it was open and which
    lifts it needed (each one without which it stays open).  A bar that stays open keeps its reason."""
    if rule.get("mpick"):
        bops, checks, how = with_pick(bops, checks)
        d = decide_bar(dict(rule, mpick=False), bops, checks, bar)
        return dict(d, mpick=how) if how else d
    d = _decide_bar(rule, bops, checks, bar)
    lifts = rule.get("lifts")
    if d["accepted"] or not lifts:
        return d

    def attempt(use):
        o, ch = lift(use, bops, checks)
        return _decide_bar(rule, o, ch, bar)
    # homr's clef for the readers last: the other lifts alone, if they do
    for use in ([f for f in lifts if f != "clefw"], lifts):
        if not use:
            continue
        d1 = attempt(use)
        if d1["accepted"]:
            need = [f for f in use if not attempt([g for g in use if g != f])["accepted"]]
            return dict(d1, lifted={"was": d["reason"], "by": need or list(use)})
    return d


def pick_sure(pk, word=None):
    """is M9's metre pick (metre_pick) sure enough to be its word?  A bar of rest in the place of a word with
    notes needs another full reading to be compared with (margin None is not enough)."""
    if pk.get("state") != "pick":
        return False
    if not {"homr_len", "homr_full", "tie_margin"} <= set(pk):
        raise ValueError("+mpick: these picks were recorded by an older version; read the job again")
    if pk["margin"] is None:
        return pk["reading"] != "R" or word in (None, "R")
    return pk["margin"] >= MPICK_MARGIN


def picked(op):
    """+mpick: M9's opinion with the pick as its word -> (opinion, "used" / None = as it was).  A pick with homr's
    notes counts only where homr's own bar has the length too: words are compared by their notes, and the same
    short bar with a rest added is no witness for it (a dot all readers lost)."""
    pk = op.get("mpick")
    if not pk or op.get("open") or op.get("reading") is None or not pick_sure(pk, op["reading"]):
        return op, None
    if pk["agrees"]:
        if not (pk["homr_len"] and pk["homr_full"]):
            return op, None                   # homr's bar, or one of its two voices, is short: no witness for it
    elif op.get("homr"):
        return op, None                       # M9's own word was homr's bar and did not fill it: that veto stays
    new = {k: v for k, v in op.items() if k not in ("homr_tc", "heads_ok", "heads_rng_ok")}
    new.update(reading=pk["reading"], reading_t=pk["reading_t"], homr_t=pk["homr_t"], conf=pk["conf"],
               **({"homr": pk["agrees"]} if "homr" in op else {}),
               **({"fill_ok": True} if "fill_ok" in op else {}),
               **{k: pk[k] for k in ("homr_tc", "heads_ok", "heads_rng_ok") if k in pk})
    if pk["tie_margin"] is not None and pk["tie_margin"] < MPICK_MARGIN:
        new.pop("homr_tc", None)              # the ties of the pick are a guess: no witness for homr's ties
        if new["homr_t"]:
            new["homr_t"] = False if op.get("homr") and op.get("homr_t") is False else None
    return new, "used"


def with_pick(bops, checks):
    """+mpick: (opinions, checks, "used" / "used_clefw" / None) of a bar; the opinion on homr's clef (+clefw)
    has its own pick ("used_clefw": only that one was replaced)."""
    m9 = bops.get("m9")
    if not m9:
        return bops, checks, None
    new, how = picked(m9)
    if how == "used":                         # M9's checks of the reading that counts
        pk = m9["mpick"]
        checks = dict(norm_checks(checks) or {}, fill=True, heads=pk.get("heads_ok"),
                      heads_rng=pk.get("heads_rng_ok"))
    if m9.get("clefw"):
        alt, how2 = picked(m9["clefw"])
        new, how = dict(new, clefw=alt), how or how2 and "used_clefw"
    return (dict(bops, m9=new), checks, how) if how else (bops, checks, None)


def lift(use, bops, checks):
    """the opinions and checks of a bar as the lifts named in `use` see them (copies)."""
    ops, ch = dict(bops), dict(norm_checks(checks) or {})
    if "clefw" in use and (ch.get("clef_wit") or {}).get("state") == "ok":
        ops = L.on_homr_clef(ops, CONF_MIN)
        m9 = (bops.get("m9") or {}).get("clefw")
        if m9:                               # M9's checks of the reading that counts
            ch.update(fill=m9.get("fill_ok"), heads=m9.get("heads_ok"), heads_rng=m9.get("heads_rng_ok"))
    if "gconf" in use and L.graph_conf_ok(ops.get("graph") or {}):
        ops["graph"] = dict(ops["graph"], open=None)
    if "ctie" in use:
        ops = {r: dict(op, homr_t=True) if op.get("homr_tc") else op for r, op in ops.items()}
    if "sysfill" in use and ch.get("fill") is False and ch.get("sys_fill") == "ok" \
            and (ch.get("key_wit") or {}).get("state") == "ok":
        ch["fill"] = None
    return ops, ch


def _decide_bar(rule, bops, checks, bar):
    """decide() for a bar of a job, with the two job-level rules: a word reader_job --align-check
    withdrew must not open the way for a bar the words as aligned left open, and a line without
    a trusted clef at its start stays open (no_start)."""
    d = decide(rule, bops, checks)
    if d["accepted"] and any((op.get("align") or {}).get("was") for op in bops.values()):
        # reader_job --align-check withdrew a word (open "unplaced"): that must not open the
        # way for a bar the words as aligned left open (an unplaced M9 bar takes its fill and
        # head vetoes with it, an unplaced reader its tie veto): both decisions must accept
        was = {name: (dict(op, open=op["align"]["was"]["open"], homr=op["align"]["was"]["agrees"])
                      if (op.get("align") or {}).get("was") else op)
               for name, op in bops.items()}
        d0 = decide(rule, was, checks)
        if not d0["accepted"]:
            d = dict(d, accepted=False, reason=d0["reason"])
            d.pop("overruled", None)
        elif d0.get("overruled") and not d.get("overruled"):
            d = dict(d, overruled=d0["overruled"])    # the objection overruled was the withdrawn word's
    return no_start(d, bar)


NO_START = "no clef/key at system start"
DOUBT_START = "clef at system start in doubt"
OPEN_START = {"none": NO_START, "doubt": DOUBT_START}


def no_start(d, bar):
    """A bar on a line that prints no clef and got none carried (reader_job: "start" with state
    "none") is not accepted, whatever the readers agree on: they all stand on a guessed clef and
    key there.  The same for a line whose reading does not stand on the clef it prints (state
    "doubt").  The decision keeps its opinions; "reason" says why the bar is open."""
    why = OPEN_START.get((bar.get("start") or {}).get("state"))
    if why:
        d = dict(d, accepted=False, reason=why)
        d.pop("overruled", None)
    return d


def vote_job(outs, rule, ledger=None, homr=True, ledger_fit=None):
    """outs: {reader: reader_job output} with "m9" (the bars are M9's); -> the vote output: M9's
    output with "agrees" = accepted, "why" = the reason of an open bar, per bar "vote" (agree,
    reason, conf, status) and "readers" (each reader's opinion), "confirm" = v4's agreement with
    homr (the production key) and the readers' models."""
    if isinstance(rule, str):
        rule = parse_rule(rule)
    m9 = outs["m9"]
    fill = rule["fill"] or rule["fillc"]
    ops = {name: job_opinions(o, homr=homr, fill=fill) for name, o in outs.items()}
    check_data(rule, m9, ledger_fit)
    checks = job_checks(m9, ledger, fill=rule["fill"], hrange=rule.get("hrange", False),
                        ledger_fit=ledger_fit if rule.get("lfit") else None)
    bars = {}
    for k, b in m9["bars"].items():
        bops = {name: ops[name][k] for name in sorted(ops) if k in ops[name]}
        if homr:
            bops["homr"] = {}
        d = decide_bar(rule, bops, checks.get(k), b)
        nb = {key: v for key, v in b.items() if key not in ("why", "agrees")}
        nb["agrees"] = d["accepted"]
        if not d["accepted"]:
            nb["why"] = d["reason"]
        nb["vote"] = {"agree": d["agree"], "conf": d["conf"], "reason": d["reason"],
                      "status": d["status"]}
        if d["accepted"] and d.get("overruled"):
            nb["vote"]["overruled"] = d["overruled"]
        if d.get("lifted"):
            nb["vote"]["lifted"] = d["lifted"]
        if d.get("mpick"):
            nb["vote"]["mpick"] = d["mpick"]
        nb["checks"] = checks.get(k)
        nb["readers"] = {name: dict(sorted(op.items())) for name, op in sorted(bops.items())
                         if name != "homr"}
        if "v4" in outs:
            # the production key: v4's agreement with homr, None without a v4 bar
            nb["confirm"] = bops["v4"].get("homr") if "v4" in bops else None
            if k in outs["v4"]["bars"]:
                # the production key next to confirm (omr-service risk.load_reader)
                nb["confirm_fill_ok"] = outs["v4"]["bars"][k].get("fill_ok")
        bars[k] = nb
    res = {key: v for key, v in m9.items() if key != "bars"}
    res["bars"] = dict(sorted(bars.items()))
    if "v4" in outs:
        # as reader_confirm: the second reader's model (production keys)
        res["confirm_model"] = outs["v4"].get("model")
        res["confirm_model_sha256"] = outs["v4"].get("model_sha256")
    res["vote"] = {"rule": rule["name"], "spec": rule["spec"],
                   "readers": {name: {"model": o.get("model"), "model_sha256": o.get("model_sha256"),
                                      **{k: o[k] for k in ("headread", "headread_sha256",
                                                           "headread_rules", "headread_ties",
                                                           "headread_bars") if k in o}}
                               for name, o in sorted(outs.items())}}
    for key in ("ledger_check", "head_check"):
        res.pop(key, None)
    return res


def rejudge(vote_out, rule):
    """another rule on a vote output's stored opinions (pure)."""
    if isinstance(rule, str):
        rule = parse_rule(rule)
    check_data(rule, vote_out, stored=True)
    bars = {}
    for k, b in vote_out["bars"].items():
        bops = {name: op for name, op in b["readers"].items()}
        if any(op.get("homr") is not None for op in bops.values()):
            bops["homr"] = {}
        d = decide_bar(rule, bops, b.get("checks"), b)
        nb = {key: v for key, v in b.items() if key not in ("why", "agrees", "vote")}
        nb["agrees"] = d["accepted"]
        if not d["accepted"]:
            nb["why"] = d["reason"]
        nb["vote"] = {"agree": d["agree"], "conf": d["conf"], "reason": d["reason"],
                      "status": d["status"]}
        if d["accepted"] and d.get("overruled"):
            nb["vote"]["overruled"] = d["overruled"]
        if d.get("lifted"):
            nb["vote"]["lifted"] = d["lifted"]
        if d.get("mpick"):
            nb["vote"]["mpick"] = d["mpick"]
        bars[k] = nb
    res = dict(vote_out, bars=dict(sorted(bars.items())))
    res["vote"] = dict(vote_out["vote"], rule=rule["name"], spec=rule["spec"])
    return res


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("combine")
    for r in READERS[1:]:
        c.add_argument(f"--{r}", default=None, required=(r == "m9"))
    c.add_argument("--rule", required=True)
    c.add_argument("--out", required=True)
    j = sub.add_parser("rejudge")
    j.add_argument("vote")
    j.add_argument("--rule", required=True)
    j.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "combine":
        outs = {r: _load(getattr(a, r)) for r in READERS[1:] if getattr(a, r)}
        try:
            res = vote_job(outs, a.rule)
        except ValueError as e:
            ap.error(str(e))
        _dump(res, a.out)
    else:
        try:
            res = rejudge(_load(a.vote), a.rule)
        except ValueError as e:
            ap.error(str(e))
        _dump(res, a.out)


if __name__ == "__main__":
    sys.exit(main())
