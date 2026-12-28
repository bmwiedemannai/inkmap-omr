"""Narrow lifts of the vote (strand openchords, 28 Dec 2026; work/openchords/REPORT.md): four checks of
reader_vote were written for one voice, for bars of the usual length or for readers that see their clef,
and keep rightly read chord bars open.  Each lift is a flag of the vote rule, off by default, and can only
accept a bar the rule without it leaves open (reader_vote.decide_bar); the bar then says which lift let it
pass ("vote": "lifted").

+sysfill  fill_bad (M9's bar has not the part's usual length) is no objection when the print itself has a
    bar of another length there: every other staff of the system with notes in this bar has, in homr's
    reading, exactly this bar's length (a pickup, the bar before a repeat, a change of metre).  Not lifted:
    a staff alone (nothing to compare), staves that differ ("mixed": a lost dot), a short bar with a whole
    note ("whole": a breve read as a whole note is read so in every staff: Ricordi's last chords), and a
    bar whose key no witness confirms (reader_job.key_verdict; the fill veto was what kept two bars under
    a wrong key open) or whose key was not checked.
+ctie  homr's ties against the head and graph readers' by note, not by chord: a chord token has one tie,
    so a reader ties every note of a chord or none, and homr names the notes.  The tie of a chord note is
    left out of the comparison, on both sides, when another tied note of the chord goes on and this one
    does not: the place the tie leads to (in the bar, or the first onset of homr's next bar) has not its
    pitch.  Two voices in unison count as one note.  Single notes are compared as before.
+gconf  the graph reader's "low_conf" of a chord bar: its bar confidence is the product over all heads,
    so a bar of two-note chords is held to the square of what one voice is held to.  With the flag the
    threshold holds per onset: conf ** (onsets / heads) >= OPEN_CONF.
+clefw  readers that misread or miss the clef on a line (photos: the upper staff of a chord system read
    in the bass clef) read the same staff positions as homr and still "differ" in every bar.  Where homr's
    clef has two witnesses of its own, homr's clef/key model on the line's start (p >= CLEF_P) and at
    least one independent reader (M9, v4, graph) that reads that clef on the line itself, the readers'
    positions are turned into pitches with it ("clefw": a second opinion of every reader).  A reader whose
    own clef was another one counts only with a confidence of CONF_MIN.  --checked-clef confirmed asks
    for no dissenting reader instead and leaves these lines in the readers' own clefs.
Pure functions, no clock, no model."""
from fractions import Fraction

LIFTS = ("sysfill", "ctie", "gconf", "clefw")
OPEN_CONF = 0.5            # graph_read.OPEN_CONF (a test compares them)
CLEF_P = 0.9               # as reader_job.KEYW_P, the same model


def parse_word(word):
    """a "reading" / "reading_t" text -> [(onset, midi, dur, tied)] (a bar of rest: [])."""
    out = []
    for t in (word or "").split():
        if t == "R":
            continue
        on, rest = t.rstrip("~").split(":")
        p, d = rest.split("/")
        out.append((Fraction(on).limit_denominator(960), int(p), Fraction(d).limit_denominator(960), t.endswith("~")))
    return out


# --- +gconf

def heads_onsets(word):
    ns = {(o, p, d) for o, p, d, _t in parse_word(word)}
    return len(ns), len({o for o, _p, _d in ns})


def graph_conf_ok(op):
    """does the graph reader's bar, open for low_conf only, pass per onset?  Only a bar with chords."""
    if op.get("open") != "low_conf" or op.get("conf") is None or (op.get("align") or {}).get("unplaced"):
        return False
    heads, onsets = heads_onsets(op.get("reading"))
    return heads > onsets > 0 and op["conf"] ** (onsets / heads) >= OPEN_CONF


# --- +ctie

def chord_ties(notes, first, length):
    """notes [(onset, midi, dur, tied)] with the ties of chord notes that lead nowhere left out (see
    +ctie).  first: the pitches at the first onset of homr's next bar, None = unknown; length: the bar's."""
    by, tied = {}, {}
    for o, p, d, t in notes:
        by.setdefault(o, set()).add(p)
        tied[o, p, d] = tied.get((o, p, d), False) or t
    out = {}
    for (o, p, d), t in tied.items():
        out[o, p, d] = t
        if not t or len(by[o]) < 2:
            continue

        def goes_on(q, e):
            """True / False: the pitch stands where the tie ends; None: not known"""
            if o + e < length:
                return q in by.get(o + e, ())
            return None if first is None or o + e > length else q in first
        if goes_on(p, d) is False and any(goes_on(q, e) for (o2, q, e), t2 in tied.items()
                                          if o2 == o and q != p and t2):
            out[o, p, d] = False
    return tuple(sorted(k + (t,) for k, t in out.items()))


def ties_equal(homr, word_t, first, length):
    """homr's notes with ties [(onset, midi, dur, tied)] against a reader's "reading_t" by +ctie."""
    a, b = chord_ties(homr, first, length), chord_ties(parse_word(word_t), first, length)
    a = tuple((Fraction(o).limit_denominator(960), p, Fraction(d).limit_denominator(960), t) for o, p, d, t in a)
    return a == b


# --- manifest facts: bar lengths of the system, homr's next bar

def bars_of(man):
    """{bar id: (bar, page image)} of a manifest, in order"""
    return {b["id"]: (b, pg.get("image")) for key in ("pages", "empty") for pg in man.get(key) or [] for b in pg["bars"]}


def split_id(bid):
    part, _, bar = bid.rpartition("/")
    return part, int(bar.lstrip("b"))


def system_fills(man, homr_bar):
    """+sysfill: {bar id: "ok" / "alone" / "mixed" / "whole"} for bars with notes.  homr_bar:
    reader_job's (notes -> key, length).  The staves of the system: the bars of the same number on the
    same page (the manifest numbers the bars of all parts alike)."""
    rows, groups = {}, {}
    for bid, (b, image) in bars_of(man).items():
        key, length = homr_bar(b["notes"])
        if key == ("R",):
            continue                    # a bar of rest: its length is a convention
        rows[bid] = (key, length, (image, split_id(bid)[1]))
        groups.setdefault(rows[bid][2], []).append(bid)
    lens = {}
    for bid, (_k, length, _g) in rows.items():
        c = lens.setdefault(bid.split("/")[0], {})
        c[length] = c.get(length, 0) + 1
    out = {}
    for bid, (key, length, g) in rows.items():
        others = [rows[o][1] for o in groups[g] if o != bid]
        usual = max(sorted(lens[bid.split("/")[0]].items()), key=lambda kv: kv[1])[0]
        if not others:
            out[bid] = "alone"
        elif any(n != length for n in others):
            out[bid] = "mixed"
        elif length < usual and any(d >= 4 for _o, _p, d in key):
            out[bid] = "whole"
        else:
            out[bid] = "ok"
    return out


def next_first(man, homr_bar):
    """+ctie: {bar id: the pitches at the first beat of homr's next bar of the staff} (a bar of rest or
    one that starts with a rest: none; no next bar in the manifest: no entry)."""
    bars, out = bars_of(man), {}
    for bid in bars:
        part, n = split_id(bid)
        nxt = bars.get(f"{part}/b{n + 1}")
        if nxt is not None:
            key = homr_bar(nxt[0]["notes"])[0]
            out[bid] = frozenset() if key == ("R",) else frozenset(p for o, p, _d in key if o == 0)
    return out


def tie_verdicts(ops, homr_t, length, first):
    """+ctie: the reader entries of one bar ({reader: entry with "homr_t", "reading_t"}) get "homr_tc":
    the tie comparison by note; only where the plain one says False."""
    for op in ops:
        if op.get("homr_t") is False:
            op["homr_tc"] = ties_equal(homr_t, op.get("reading_t"), first, length)


# --- +clefw

def clef_verdict(homr, start, lines):
    """homr: the reader's name of homr's clef in the bar; start: the layout start of the bar's line
    ("state", "read": {"clef", "clef_p"}, the clef as a reader's name) or None; lines: {reader: the clef
    it read on the line itself, None = none}, the independent readers.  -> {"homr", "read", "p",
    "lines", "state": "ok" / "no_model" / "no_reader" / "not_checked"}."""
    def plain(c):
        return "treble" if c == "treble_8" else c
    out = {"homr": homr, "lines": dict(sorted(lines.items()))}
    if homr is None or not start or start.get("state") != "printed":
        return dict(out, state="not_checked")
    read, p = start.get("read"), start.get("p") or 0.0
    out.update(read=read, p=round(float(p), 4))
    if read is None or plain(read) != plain(homr) or p < CLEF_P or start.get("against_second"):
        return dict(out, state="no_model")
    if not any(c is not None and plain(c) == plain(homr) for c in lines.values()):
        return dict(out, state="no_reader")
    return dict(out, state="ok")


def on_homr_clef(ops, conf_min):
    """+clefw: the readers' opinions of a bar with their second reading, on homr's clef."""
    out = {}
    for r, op in ops.items():
        alt = op.get("clefw")
        if not alt:
            out[r] = op
            continue
        alt = dict(alt)
        own, new = op.get("ctx"), alt.get("ctx")
        if own != new and not alt.get("open") and (alt.get("conf") or 0.0) < conf_min:
            alt["open"] = "low_conf_clef"
        out[r] = alt
    return out
