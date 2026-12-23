#!/usr/bin/env python3
"""Tests of label_rules (relabel round r5, 20 Dec 2026): every rule on a hand-made label row with
hand-made detector maps (reader strip geometry: 128 px high, 8 px per staff space).

Usage: python -I test_label_rules.py      (plain asserts, prints "ok"; or pytest)
"""
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import label_rules as L  # noqa: E402
from inkmap_omr import reader_tokens as T  # noqa: E402

SP, C = 8, 64


def y_of(pos):
    return int(C - (pos - 4) * SP / 2)


class Maps:
    """detector maps of a strip: zeros (paper, not sure) with class pixels set to 255."""

    def __init__(self, w=400, barlines=(130, 260, 390)):
        self.m = np.zeros((32, 128, w), np.uint8)
        for k in range(-2, 3):
            self.m[1, C + k * SP, :] = 255
        for x in barlines:
            self.put(26, x - 1, C - 2 * SP, x + 2, C + 2 * SP + 1)

    def put(self, cls, x0, y0, x1, y1):
        self.m[:, y0:y1, x0:x1] = 0
        self.m[cls, y0:y1, x0:x1] = 255

    def head(self, x, pos):
        y = y_of(pos)
        self.put(2, x - 5, y - 4, x + 5, y + 4)

    def rest(self, x, kind, dot=False):
        h = {"block": 5, "e": 16, "q": 24}[kind]
        self.put(5, x - 4, C - h // 2, x + 4, C + h - h // 2)
        if dot:
            self.put(6, x + 6, C - 2, x + 9, C + 1)

    def arc(self, x0, x1, y, cls=15):
        self.put(cls, x0, y, x1, y + 2)

    def fermata(self, x):
        self.put(7, x - 7, C - 31, x + 7, C - 25)

    def sharp(self, x, pos):
        y = y_of(pos)
        self.put(29, x - 13, y - 10, x - 7, y + 10)


def make_row(bars, truths, bar_nos=None, src="nba", mvt=5, voice="S", ctx="4/4", clef="treble",
             key=0, free=None):
    toks = [f"ctx:{ctx}", f"clef:{clef}", f"key:{key}"]
    spans = []
    for b in bars:
        spans.append([len(toks), len(toks) + len(b) - 1])
        toks += b
    toks.append("<eos>")
    n = len(bars)
    return {"id": "p-1", "j": 0, "mvt": mvt, "voice": voice, "src": src, "clef": clef, "key": key,
            "bars": [{"bar": (bar_nos or list(range(1, n + 1)))[i], "truth": truths[i], "recur": False}
                     for i in range(n)],
            "sets": {"truth": {"ids": [T.TOK[t] for t in toks], "spans": spans, "forced": [True] * n,
                               "free": free or [True] * n, "minp": [1.0] * n}}}


def bars_of(row):
    s = row["sets"]["truth"]
    lt = [T.VOCAB[t] for t in s["ids"]]
    return [lt[lo:hi + 1] for lo, hi in s["spans"]]


def text_dir(measures, mvt=5, part="S"):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, f"{mvt:02d}", "voices"))
    json.dump({"measures": measures}, open(os.path.join(d, f"{mvt:02d}", "voices", f"{part}.json"), "w"))
    return L.BwvText(d)


# F#4 = 66, G4 = 67; in treble p1 = F4, p2 = G4
TIED_TEXT = [[["0", 67, "2", False], ["2", 66, "2", True]], [["0", 66, "2", False], ["2", 67, "2", False]]]
TIED_ROW = ([["p2", "d2", "acc:#", "p1", "d2", "|"], ["acc:#", "p1", "d2", "p2", "d2", "|"]],
            ["G4/2 F#4/2", "F#4/2 G4/2"])


def test_truth_key_formats():
    assert L.truth_key("r/1 G4/1/2 F#4/3/2") == ((1, 67, 0.5), (1.5, 66, 1.5))
    assert L.truth_key("0.5:54/0.25 1:59/0.5") == ((0.5, 54, 0.25), (1, 59, 0.5))
    assert L.truth_key("R") is None


def test_text_bar_merged_and_plain():
    t = text_dir([[["0", 67, "1", True], ["1", 67, "1", False], ["2", 66, "2", False]]])
    assert t.bar(5, "S", 1, "G4/2 F#4/2") is not None          # tied notes joined
    assert t.bar(5, "S", 1, "G4/1 G4/1 F#4/2") is not None     # kept apart (orchestra truth)
    assert t.bar(5, "S", 1, "G4/2 G4/2") is None


def test_no_rules_returns_row_unchanged():
    r = make_row(*TIED_ROW)
    assert L.relabel_row(r, None, None, True, ()) is r


def test_tie_text_direct_and_tie_acc():
    r = make_row(*TIED_ROW)
    st = Counter()
    out = L.relabel_row(r, None, text_dir(TIED_TEXT), True, ("tie_text", "tie_acc"), st)
    b = bars_of(out)
    assert b[0] == ["p2", "d2", "acc:#", "p1", "d2", "~", "|"]
    assert b[1] == ["p1", "d2", "p2", "d2", "|"]
    assert [x["rule"] for x in out["bars"][0]["r5"]] == ["tie_text"]
    assert out["bars"][1]["r5"][0]["rule"] == "tie_acc" and out["bars"][1]["r5"][0]["conf"] > 0
    assert out["sets"]["truth"]["forced"] == [True, True]
    assert r["sets"]["truth"]["ids"] != out["sets"]["truth"]["ids"]       # input row untouched
    assert bars_of(r)[0] == TIED_ROW[0][0]


def test_tie_acc_moves_sign_to_a_later_note():
    r = make_row([["p2", "d2", "acc:#", "p1", "d2", "~", "|"],
                  ["acc:#", "p1", "d4", "p2", "d4", "p1", "d2", "|"]],
                 ["G4/2 F#4/2", "F#4/1 G4/1 F#4/2"])
    out = L.relabel_row(r, None, None, True, ("tie_acc",))
    assert bars_of(out)[1] == ["p1", "d4", "p2", "d4", "acc:#", "p1", "d2", "|"]


def test_tie_text_other_print_needs_the_arc():
    tx = text_dir(TIED_TEXT)
    m = Maps(barlines=(200, 390))
    for x, p in ((60, 2), (150, 1), (240, 1), (320, 2)):
        m.head(x, p)
    m.sharp(150, 1)
    m.sharp(240, 1)
    r = make_row(*TIED_ROW, src="bhvs")
    out = L.relabel_row(r, m.m, tx, False, ("tie_text",))
    assert out["sets"]["truth"]["forced"][0] is False                     # no arc: unknown
    assert out["bars"][0]["r5"][0]["unknown"] and bars_of(out)[0] == TIED_ROW[0][0]
    m.arc(156, 236, y_of(1) + 6)
    out = L.relabel_row(r, m.m, tx, False, ("tie_text",))
    assert bars_of(out)[0][-2:] == ["~", "|"] and out["sets"]["truth"]["forced"] == [True, True]


def test_tie_text_drops_a_label_tie_the_direct_text_lacks():
    tx = text_dir([[["0", 67, "2", False], ["2", 66, "2", False]], [["0", 66, "2", False], ["2", 67, "2", False]]])
    m = Maps(barlines=(200, 390))
    for x, p in ((60, 2), (150, 1), (240, 1), (320, 2)):
        m.head(x, p)
    r = make_row([["p2", "d2", "acc:#", "p1", "d2", "~", "|"], ["p1", "d2", "p2", "d2", "|"]],
                 ["G4/2 F#4/2", "F#4/2 G4/2"])
    out = L.relabel_row(r, m.m, tx, True, ("tie_text",))
    assert bars_of(out)[0] == ["p2", "d2", "acc:#", "p1", "d2", "|"]


def test_pickup_rest():
    tx = text_dir([[["0", 67, "1", False]], [["0", 67, "4", False]]])
    r = make_row([["r", "d1", "|"], ["p2", "d1", "|"]], ["R", "G4/4"])
    out = L.relabel_row(r, None, tx, True, ("pickup_rest",))
    assert bars_of(out)[0] == ["r", "d4", "|"] and out["bars"][0]["r5"][0]["rule"] == "pickup_rest"


def test_rest_tokens():
    assert L.rest_tokens(3)[0] == ["r", "d2", "."]
    assert L.rest_tokens(1.5)[0] == ["r", "d4", "."]
    assert L.rest_tokens(1.25) == (["r", "d4", "r", "d16"], 2)


def test_rest_form_order_and_split():
    m = Maps(barlines=(300, 390))
    m.head(40, 2)
    m.rest(120, "q")
    m.rest(200, "block")
    r = make_row([["p2", "d4", "r", "d2", "r", "d4", "|"], ["p2", "d1", "|"]], ["G4/1 r/3", "G4/4"])
    m.head(340, 2)
    out = L.relabel_row(r, m.m, None, True, ("rest_form",))
    assert bars_of(out)[0] == ["p2", "d4", "r", "d4", "r", "d2", "|"]
    r = make_row([["p2", "d4", "r", "d4", "r", "d4", "r", "d4", "|"], ["p2", "d1", "|"]], ["G4/1 r/3", "G4/4"])
    out = L.relabel_row(r, m.m, None, True, ("rest_form",))
    assert bars_of(out)[0] == ["p2", "d4", "r", "d4", "r", "d2", "|"]
    assert out["bars"][0]["r5"][0]["rule"] == "rest_form"


def test_rest_form_garbled_without_evidence_is_unknown():
    r = make_row([["p2", "d4", "r", "d8", ".", "r", "d8", ".", "r", "d8", ".", "r", "d8", ".", "|"]],
                 ["G4/1 r/3"])
    out = L.relabel_row(r, None, None, True, ("rest_form",))
    assert out["sets"]["truth"]["forced"] == [False] and out["bars"][0]["r5"][0]["unknown"]


def test_rest_form_confirmed_and_print_kinds():
    m = Maps(barlines=(300, 390))
    m.head(40, 2)
    m.head(340, 2)
    m.rest(150, "e")                            # the Sibley quarter rest: short
    r = make_row([["p2", "d2", ".", "r", "d4", "|"], ["p2", "d1", "|"]], ["G4/3 r/1", "G4/4"], src="sibley")
    st = Counter()
    out = L.relabel_row(r, m.m, None, False, ("rest_form",), st)
    assert out["sets"]["truth"]["forced"] == [True, True] and st["rest_form:confirmed"] == 1


def test_rest_ferm_and_ferm_print():
    m = Maps(barlines=(200, 390))
    m.rest(100, "block")
    m.fermata(100)
    m.head(300, 2)
    r = make_row([["r", "d1", "|"], ["p2", "d1", "^", "|"]], ["R", "G4/4"], src="bhp-cello")
    out = L.relabel_row(r, m.m, None, False, ("rest_ferm", "ferm_print"))
    b = bars_of(out)
    assert b[0] == ["r", "d1", "^", "|"]                     # fermata arc over the rest
    assert b[1] == ["p2", "d1", "|"]                         # no arc: the label's fermata dropped
    m.fermata(300)
    out = L.relabel_row(r, m.m, None, False, ("ferm_print",))
    assert bars_of(out)[1] == ["p2", "d1", "^", "|"]
    out = L.relabel_row(r, Maps().m, None, True, ("ferm_print",))   # direct print: text marks kept
    assert bars_of(out)[1] == ["p2", "d1", "^", "|"]


def four_bar_maps():
    """a staff of four bars; bars 3 and 4 hold one whole note G4 each (the cut check needs most
    bars to agree with the detector)."""
    m = Maps(w=800, barlines=(200, 390, 590, 790))
    m.head(450, 2)
    m.head(650, 2)
    return m


def test_heads_print_fewer_heads_unknown_and_split():
    m = four_bar_maps()
    m.head(60, 2)
    m.head(300, 2)
    r = make_row([["p2", "d4", "p3", "d4", "p2", "d2", "|"], ["p2", "d1", "|"], ["p2", "d1", "|"],
                  ["p2", "d1", "|"]], ["G4/1 A4/1 G4/2", "G4/4", "G4/4", "G4/4"], src="bhvs")
    out = L.relabel_row(r, m.m, None, False, ("heads_print",))
    assert out["sets"]["truth"]["forced"] == [False, True, True, True]
    # a dotted quarter printed as quarter tied to an 8th: one head more, a tie arc between them
    m = four_bar_maps()
    for x in (40, 90, 150):
        m.head(x, 2)
    m.arc(45, 85, y_of(2) + 6)
    m.head(300, 2)
    r = make_row([["p2", "d4", ".", "p2", "d4", ".", "|"], ["p2", "d2", ".", "|"], ["p2", "d2", ".", "|"],
                  ["p2", "d2", ".", "|"]], ["G4/3/2 G4/3/2", "G4/3", "G4/3", "G4/3"], src="bhvs", ctx="3/4")
    out = L.relabel_row(r, m.m, None, False, ("heads_print",))
    assert bars_of(out)[0] == ["p2", "d4", "~", "p2", "d8", "p2", "d4", ".", "|"]


def test_tie_acc_print_aware():
    """another print: the sign on the tied-over note stays where the detector shows it printed,
    and goes where it shows none."""
    bars = [["p2", "d2", "acc:#", "p1", "d2", "~", "|"], ["acc:#", "p1", "d2", "p2", "d2", "|"],
            ["p2", "d1", "|"], ["p2", "d1", "|"]]
    truths = ["G4/2 F#4/2", "F#4/2 G4/2", "G4/4", "G4/4"]
    for printed in (True, False):
        m = four_bar_maps()
        for x, p in ((60, 2), (150, 1), (240, 1), (320, 2)):
            m.head(x, p)
        m.sharp(150, 1)
        if printed:
            m.sharp(240, 1)
        out = L.relabel_row(make_row(bars, truths, src="sibley"), m.m, None, False, ("tie_acc",))
        assert bars_of(out)[1] == (bars[1] if printed else ["p1", "d2", "p2", "d2", "|"])
    # no bar evidence: another print keeps the label's sign
    out = L.relabel_row(make_row(bars, truths, src="sibley"), None, None, False, ("tie_acc",))
    assert bars_of(out)[1] == bars[1]


def test_rest_glyph_off_the_staff_is_ignored():
    st = Counter()
    r = make_row([["p2", "d4", "r", "d2", ".", "|"], ["p2", "d1", "|"]], ["G4/1 r/3", "G4/4"])
    m = Maps(barlines=(300, 390))
    m.head(40, 2)
    m.head(340, 2)
    m.rest(150, "block", dot=True)
    m.put(5, 100, C - 34, 108, C - 20)          # a figure above the staff, classed as a rest
    out = L.relabel_row(r, m.m, None, True, ("rest_form",), st)
    assert bars_of(out)[0] == bars_of(r)[0] and st["rest_form:confirmed"] == 1


def test_reg_rest():
    m = four_bar_maps()
    m.head(60, 2)
    m.head(120, 3)
    m.head(300, 2)
    r = make_row([["r", "d1", "|"], ["p2", "d1", "|"], ["p2", "d1", "|"], ["p2", "d1", "|"]],
                 ["R", "G4/4", "G4/4", "G4/4"], src="bga")
    out = L.relabel_row(r, m.m, None, False, ("reg_rest",))
    assert out["sets"]["truth"]["forced"] == [False, True, True, True]
    assert out["bars"][0]["r5"][0]["rule"] == "reg_rest"


def test_acc_print():
    m = Maps(barlines=(200, 390))
    for x in (40, 90, 140):
        m.head(x, 1)
    m.sharp(40, 1)
    m.head(300, 2)
    toks = ["acc:#", "p1", "d4", "acc:#", "p1", "d4", "p1", "d2", "|"]
    r = make_row([toks, ["p2", "d1", "|"]], ["F#4/1 F#4/1 F#4/2", "G4/4"], src="nba")
    out = L.relabel_row(r, m.m, None, True, ("acc_print",))
    assert bars_of(out)[0] == ["acc:#", "p1", "d4", "p1", "d4", "p1", "d2", "|"]
    m.sharp(90, 1)                                           # a printed courtesy sign stays
    out = L.relabel_row(r, m.m, None, True, ("acc_print",))
    assert bars_of(out)[0] == toks


def test_overrides_stale_keep_replace_marks():
    r = make_row([["p2", "d4", "a:st", "p3", "d4", "a:st", "p2", "d2", "|"], ["p2", "d1", "|"]],
                 ["G4/1 A4/1 G4/2", "G4/4"])
    r["marks"] = "ly"
    lines = [{"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 0, "kind": "cand", "verdict": "label_wrong",
              "action": "replace", "label": bars_of(r)[0], "fixed": ["p2", "d4", "p4", "d4", "p2", "d2", "|"],
              "decided": "2of3", "confidence": None},
             {"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 1, "kind": "text_tie", "verdict": "text_tie",
              "action": "replace", "label": ["p2", "d2", "|"], "fixed": ["p2", "d2", "~", "|"],
              "confidence": 0.8}]
    st = Counter()
    out = L.apply_overrides(r, lines, st)
    assert bars_of(out)[0] == ["p2", "d4", "a:st", "p4", "d4", "a:st", "p2", "d2", "|"]
    assert bars_of(out)[1] == ["p2", "d1", "|"] and st["override:stale"] == 1
    assert out["bars"][0]["r5"][0]["rule"] == "override" and out["bars"][0]["r5"][0]["conf"] == 0.8


def test_cli_without_rules_copies_bytes():
    d = tempfile.mkdtemp()
    src, out = os.path.join(d, "a"), os.path.join(d, "b")
    os.makedirs(src)
    line = json.dumps(make_row(*TIED_ROW)) + "\n"
    open(os.path.join(src, "labels-0of1.jsonl"), "w").write(line + line)
    subprocess.check_call([sys.executable, "-m", "inkmap_omr.label_rules", "--labels", src, "--out", out],
                          env=dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src")),
                          stdout=subprocess.DEVNULL)
    assert open(os.path.join(out, "labels-0of1.jsonl"), "rb").read() == (line + line).encode()


def test_checked_override_wins_over_a_rule():
    """r6: the rules added the text's tie, so the checked line (sign the print lacks + the tie) no longer
    equals the label; with checked_wins it decides the bar, without it the line is stale as in r5."""
    orig = [["p2", "d2", "acc:n", "p3", "d2", "|"], ["p3", "d1", "|"]]
    ruled = [["p2", "d2", "acc:n", "p3", "d2", "~", "|"], ["p3", "d1", "|"]]
    line = {"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 0, "kind": "cand", "verdict": "label_wrong",
            "action": "replace", "label": orig[0], "fixed": ["p2", "d2", "p3", "d2", "~", "|"], "decided": "3of3"}
    st = Counter()
    out = L.apply_overrides(make_row(ruled, ["G4/2 A4/2", "A4/4"]), [line], st)
    assert bars_of(out)[0] == ruled[0] and st["override:stale"] == 1
    st = Counter()
    out = L.apply_overrides(make_row(ruled, ["G4/2 A4/2", "A4/4"]), [line], st, orig=orig, checked_wins=True)
    assert bars_of(out)[0] == ["p2", "d2", "p3", "d2", "~", "|"] and st["override:checked_wins"] == 1
    assert out["sets"]["truth"]["forced"][0]
    # the rules' result already equals the checked reading (marks apart): nothing to do
    st = Counter()
    same = [["p2", "d2", "a:st", "p3", "d2", "~", "|"], ["p3", "d1", "|"]]
    out = L.apply_overrides(make_row(same, ["G4/2 A4/2", "A4/4"]), [line], st, orig=orig, checked_wins=True)
    assert bars_of(out)[0] == same[0] and st["override:checked_wins"] == 0
    # a checked "label right" brings the label before the rules back
    keep = dict(line, verdict="label_right", action="keep", fixed=None)
    st = Counter()
    out = L.apply_overrides(make_row(ruled, ["G4/2 A4/2", "A4/4"]), [keep], st, orig=orig, checked_wins=True)
    assert bars_of(out)[0] == orig[0] and st["override:keep"] == 1
    # a line that does not fit the label before the rules stays stale
    st = Counter()
    out = L.apply_overrides(make_row(ruled, ["G4/2 A4/2", "A4/4"]), [line], st,
                            orig=[["p2", "d1", "|"], orig[1]], checked_wins=True)
    assert bars_of(out)[0] == ruled[0] and st["override:stale"] == 1


def test_screen_leaves_the_bar_unknown():
    bars = [["p2", "d2", "p3", "d2", "|"], ["p3", "d1", "|"], ["p4", "d1", "|"]]
    r = make_row(bars, ["G4/2 A4/2", "A4/4", "B4/4"])
    lines = [{"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 0, "label": bars[0], "readers": ["head", "graph"]},
             {"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 1, "label": ["p3", "d2", "|"]},     # stale
             {"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 2, "label": bars[2]}]             # checked bar
    st = Counter()
    out = L.apply_screen(r, lines, st, checked={2})
    assert out["sets"]["truth"]["forced"] == [False, True, True]
    assert bars_of(out) == bars                                   # tokens stay
    assert out["bars"][0]["r5"][0]["rule"] == "screen" and out["bars"][0]["r5"][0]["unknown"]
    assert st["screen:unknown"] == 1 and st["screen:stale"] == 1 and st["screen:checked_bar"] == 1


def test_cli_screen_and_checked_wins():
    d = tempfile.mkdtemp()
    src, out = os.path.join(d, "a"), os.path.join(d, "b")
    os.makedirs(src)
    row = make_row(*TIED_ROW)
    open(os.path.join(src, "labels-0of1.jsonl"), "w").write(json.dumps(row) + "\n")
    scr = os.path.join(d, "screen.jsonl")
    open(scr, "w").write(json.dumps({"set": "x", "src": "nba", "id": "p-1", "j": 0, "bar": 1,
                                     "label": bars_of(row)[1]}) + "\n")
    subprocess.check_call([sys.executable, "-m", "inkmap_omr.label_rules", "--labels", src, "--out", out,
                           "--screen", scr, "--set", "x", "--checked-wins"],
                          env=dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "src")),
                          stdout=subprocess.DEVNULL)
    got = json.loads(open(os.path.join(out, "labels-0of1.jsonl")).read())
    assert got["sets"]["truth"]["forced"] == [True, False] and bars_of(got) == bars_of(row)
    info = json.load(open(os.path.join(out, "relabel-stat.json")))
    assert info["screen"] == "screen.jsonl" and info["checked_wins"] and info["stat"]["screen:unknown"] == 1


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
    print("ok")
