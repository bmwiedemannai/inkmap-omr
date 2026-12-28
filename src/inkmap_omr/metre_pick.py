"""The metre pick of reader M (strand metrepick, 28 Dec 2026; work/metrepick/REPORT.md): where M's reading of a
bar does not fill the bar in every voice, its most probable reading of THIS bar that does.

reader_eval.repair_fill already tries the runner-up token at the four least certain steps and decodes on from
there; the two voices of a bar need more than one token changed.  Here a beam (BEAM) runs over one bar only, after
the tokens M read before it, up to the barline; of the finished readings the most probable one whose voices all
fill the bar without a gap (voices_full) is the pick.

The bar's length is what a job knows without any label (bar_lengths): homr's usual length of the part, confirmed
for this bar by the other staves of the system or, where none of them has notes, by the bars on both sides.
No length, no pick: a pickup, a bar split at the line's end, the first or last bar of a part without other
staves, a change of metre.

A pick says how sure it is:
    margin  log probability of the pick minus that of the best other reading that fills the bar and has other
            notes (None: there is none in the beam)
    cost    log probability of the best reading of all minus the pick's: what the metre had to overrule
    conf    the least token probability of the pick, as "conf" of M's own bars
Pure functions besides the model; no clock, no random numbers."""
import math
from collections import Counter, defaultdict
from fractions import Fraction

import torch

from . import reader_tokens as T

BEAM = 16
MAX_BAR = 96               # tokens of one bar at most
PART_SHARE = 0.5           # the part's usual length: at least this share of homr's bars of the part
ALONE_SHARE = 0.9          # ... where no other staff confirms the bar (reader_job.USUAL_SHARE)


def voices_full(bar, bar_q):
    """Does every voice of a parsed bar fill it without a gap (an event of both voices starts where
    both stand)?  (the same function is in reader_verified of the training branches)"""
    on = {1: Fraction(0), 2: Fraction(0)}
    for e in bar:
        vs = (e["voice"],) if e.get("voice") else (1, 2)
        if len({on[x] for x in vs}) > 1:
            return False
        for x in vs:
            on[x] += T.quarters(e["value"], e["dots"], e["tup"])
    return on[1] == on[2] == bar_q


# --- the length of a bar, from homr's reading of the job

def bar_lengths(man, homr_bar):
    """{bar id: (length in quarters or None, why)} of a manifest; homr_bar: reader_job's (notes -> key, length).
    why: "system" (more than half of the other staves with notes in this bar have the part's usual length),
    "neighbours" (no other staff has notes there; homr's bars before and after have notes and that length), else
    why not.  "usual_differs": with its bars of rest the part has another usual length (the one the vote's fill
    checks use, reader_job.part_lengths): two answers, no pick."""
    rows, rest, by, groups = {}, set(), defaultdict(dict), defaultdict(list)
    every = defaultdict(Counter)
    for part in ("pages", "empty"):
        for pg in man.get(part) or []:
            for b in pg["bars"]:
                key, length = homr_bar(b["notes"])
                bid = b["id"]
                pid, _, n = bid.rpartition("/")
                n = int(n.lstrip("b"))
                rows[bid] = (pid, n, length, pg.get("image"))
                by[pid][n] = None if key == ("R",) else length
                if part == "pages":
                    every[pid.split("/")[0]][length] += 1
                if key == ("R",):
                    rest.add(bid)            # a bar of rest: its length is a convention
                else:
                    groups[pg.get("image"), n].append(bid)
    count = defaultdict(Counter)
    for bid, (pid, _n, length, _im) in rows.items():
        if bid not in rest:
            count[pid.split("/")[0]][length] += 1
    out = {}
    for bid, (pid, n, length, image) in rows.items():
        c = count[pid.split("/")[0]]
        if not c:
            out[bid] = (None, "no_notes")
            continue
        q, k = min(c.items(), key=lambda x: (-x[1], x[0]))
        share = Fraction(k, sum(c.values()))
        others = [rows[o][2] for o in groups[image, n] if o != bid]
        if not q or share < PART_SHARE:
            out[bid] = (None, "no_usual_length")
        elif [x for x, _k in every[pid.split("/")[0]].most_common(1)] != [q]:
            out[bid] = (None, "usual_differs")
        elif others:
            ok = 2 * sum(x == q for x in others) > len(others)
            out[bid] = (q, "system") if ok else (None, "system_differs")
        elif share < ALONE_SHARE:
            out[bid] = (None, "no_usual_length")
        elif n - 1 not in by[pid] or n + 1 not in by[pid]:
            out[bid] = (None, "end_bar")
        elif by[pid][n - 1] == q == by[pid][n + 1]:
            out[bid] = (q, "neighbours")
        else:
            out[bid] = (None, "neighbours_differ")
    return out


# --- the beam over one bar

class BarBeam:
    """The readings of single bars of one decoded staff (r: reader_eval.read_strip's dict after the repairs)."""

    def __init__(self, model, r):
        self.model, self.mm = model, r["mmask"]
        self.ids = [i for i in r["ids"]]
        self.cross = [layer.cross.kv(r["mem"]) for layer in model.dec]
        self.caches, self.lps = [None] * len(model.dec), []    # after <bos> and ids[:t]

    def _step(self, toks, t, caches):
        m, n, new = self.model, len(toks), []
        y = m.emb(torch.tensor(toks)[:, None]) * math.sqrt(m.d) + m.pos.weight[t][None, None]
        for i, layer in enumerate(m.dec):
            k, v = self.cross[i]
            y, c = layer.step(y, caches[i], k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1), self.mm)
            new.append(c)
        return torch.log_softmax(m.out(m.dec_norm(y))[:, 0].float(), -1), new

    def _at(self, a):
        """log probabilities and caches after <bos> and the first a tokens"""
        while len(self.lps) <= a:
            t = len(self.lps)
            lp, self.caches = self._step([T.BOS if t == 0 else self.ids[t - 1]], t, self.caches)
            self.lps.append(lp)
        return self.lps[a], [(k[:, :, :a + 1], v[:, :, :a + 1]) for k, v in self.caches]

    def readings(self, a, beam=BEAM):
        """[(token strings of the bar, log probability, least token probability)], best first, for the bar
        that starts at token a"""
        bar = (T.TOK["|"], T.EOS)
        lp, caches = self._at(a)
        hyps, score, low, done, t = [[]], torch.zeros(1), [0.0], [], a + 1
        while hyps and t < self.model.cfg["max_len"] - 1 and len(hyps[0]) < MAX_BAR:
            tot = (score[:, None] + lp).reshape(-1)
            top = torch.topk(tot, min(beam, tot.numel()))
            width = lp.shape[1]
            nh, par, ns, nl = [], [], [], []
            for ix, s in zip(top.indices.tolist(), top.values.tolist()):
                p, k = divmod(ix, width)
                m = min(low[p], float(lp[p, k]))
                if k in bar:
                    done.append((hyps[p], s, m))
                else:
                    nh.append(hyps[p] + [k])
                    par.append(p)
                    ns.append(s)
                    nl.append(m)
            done.sort(key=lambda h: -h[1])
            del done[beam:]
            if not nh or (len(done) >= beam and max(ns) < done[-1][1]):
                break
            ix = torch.tensor(par)
            caches = [(k.index_select(0, ix), v.index_select(0, ix)) for k, v in caches]
            hyps, score, low = nh, torch.tensor(ns), nl
            lp, caches = self._step([h[-1] for h in hyps], t, caches)
            t += 1
        return [([T.VOCAB[i] for i in h], s, math.exp(m)) for h, s, m in done]


def events(toks):
    """the events of one bar's token strings, None without any"""
    bars = T.parse(["<bos>"] + list(toks) + ["|"])[3]
    return bars[0] if bars and bars[0] else None


def fills(bar, q):
    """every voice of the parsed bar fills it (a full-bar rest does)"""
    return T.is_full_rest(bar) or voices_full(bar, q)


def notes_of(bar, q):
    """what the notes are, whatever the clef: {(onset, midi in a fixed clef, length)}"""
    return frozenset((e[0], e[1], e[2]) for e in T.to_voices([bar], "treble", 0, q)[0][0] if e[1] is not None)


def ties_of(bar, q):
    """notes_of with the tie of every note"""
    return frozenset((e[0], e[1], e[2], bool(e[3])) for e in T.to_voices([bar], "treble", 0, q)[0][0]
                     if e[1] is not None)


def choose(readings, q):
    """the pick among readings (BarBeam.readings) for a bar of length q: {"events", "toks", "margin", "cost",
    "conf", "full": how many of the readings fill the bar}, or None.  "margin": to the next one with other notes;
    "tie_margin": to the next one with the same notes and other ties (None: there is none in the beam)"""
    full = []
    for toks, lp, low in readings:
        ev = events(toks)
        if ev is not None and fills(ev, q):
            full.append((ev, toks, lp, low))
    if not full:
        return None
    ev, toks, lp, low = full[0]
    own = notes_of(ev, q)
    other = next((x[2] for x in full[1:] if notes_of(x[0], q) != own), None)
    ties = ties_of(ev, q)
    tie = next((x[2] for x in full[1:] if notes_of(x[0], q) == own and ties_of(x[0], q) != ties), None)
    return {"events": ev, "toks": " ".join(toks), "margin": None if other is None else round(lp - other, 3),
            "tie_margin": None if tie is None else round(lp - tie, 3),
            "cost": round(readings[0][1] - lp, 3), "conf": round(low, 4), "full": len(full)}
