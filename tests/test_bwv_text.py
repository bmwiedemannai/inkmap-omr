"""bwv_text: the BWV 248 text's ties as the printed score shows them (orch.json, the marks layer's "tie" /
"tie>", ties.txt), and the BwvText copies that read through it (21 Dec 2026).

Synthetic data dirs for the rules; the real text (partitur data/ or a copy: $BWV248_TEXT, else the usual places)
for the bars of the NBA tie check (work/readerx/relabel/text-tie-check.md): 17 instrument ties from the marks layer,
29 S 76 and 45 S 17 from ties.txt, 49 Bc 8 -> Nr. 50 ("tie>")."""
import importlib
import json
import os
from fractions import Fraction

import pytest

from inkmap_omr import bwv_text


def write(d, rel, obj):
    p = os.path.join(d, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f)


@pytest.fixture
def text(tmp_path):
    d = str(tmp_path)
    # Nr. 10: Fl1 bar 1 F#5 dotted half, tied by a mark; bar 2 a chord tied by a mark with the chord's pitches;
    # Ob bar 1 tied by orch.json; Va bar 1 a mark with other pitches (no tie); Vl1 bar 1 two rows at one onset
    write(d, "10/orch/orch.json", {"measures": [
        {"Fl1": [[["0", ["F#5"], "3", False]]], "Ob": [[["0", ["A4"], "3", True]]],
         "Va": [[["0", ["D4"], "3", False]]], "Vl1": [[["0", ["B4"], "3", False]]]},
        {"Fl1": [[["0", ["D5", "F#5"], "3", False]]], "Ob": [[["0", ["A4"], "3", False]]],
         "Va": [[["0", ["D4"], "3", False]]], "Vl1": [[["0", ["B4"], "3", False]]]},
        {"Fl1": [[["0", ["D5", "F#5"], "3", False]]], "Ob": [[["0", None, "3", False]]],
         "Va": [[["0", ["D4"], "3", False]]], "Vl1": [[["0", ["B4"], "3", False]]]}]})
    write(d, "10/orch/marks.json", {"marks": {
        "Fl1": [[1, 0, "0", ["F#5"], ["tie"]], [2, 0, "0", ["F#5", "D5"], ["(", "tie"]]],
        "Va": [[1, 0, "0", ["E4"], ["tie"]]],
        "Vl1": [[1, 0, "0", ["B4"], ["("]], [1, 0, "0", ["B4"], ["tie"]], [3, 0, "0", ["B4"], ["tie>"]]]}})
    # Nr. 29: S bar 2's last note tied by ties.txt (bar 1's is not)
    write(d, "29/voices/S.json", {"measures": [
        [[0, 64, 2, False], [2, 66, 1, False], [3, None, 1, False]],
        [[0, 64, 2, False], [2, 66, 1, False], [3, None, 1, False]],
        [[0, 66, 1, False]]]})
    write(d, "29/ties.txt", "# STIMME TAKT\nS 2   # inv 0.91\nT 9 # another voice\n")
    return d


def ties(bars):
    return [[t for _o, _m, _d, t in b] for b in bars]


def test_marks_tie(text):
    b = bwv_text.text_bars(text, 10, "Fl1")
    assert ties(b) == [[True], [True, True], [False, False]]
    assert b[0][0] == (Fraction(0), 78, Fraction(3), True)


def test_orch_tie_and_pitch_mismatch(text):
    assert ties(bwv_text.text_bars(text, 10, "Ob")) == [[True], [False], [False]]
    assert ties(bwv_text.text_bars(text, 10, "Va")) == [[False], [False], [False]]


def test_merged_rows_and_attacca(text):
    # two rows at one onset: the first keeps its pitches and takes the second's "tie"; "tie>" counts as tied
    assert ties(bwv_text.text_bars(text, 10, "Vl1")) == [[True], [False], [True]]


def test_shared_staff_reads_first_instrument(text):
    assert ties(bwv_text.text_bars(text, 10, "Fl1/Vl1")) == ties(bwv_text.text_bars(text, 10, "Fl1"))


def test_ties_txt(text):
    b = bwv_text.text_bars(text, 29, "S")
    assert ties(b) == [[False, False, False], [False, True, False], [False]]
    assert bwv_text.tie_bars(text, 29) == {("S", 2), ("T", 9)}


def test_missing(text):
    assert bwv_text.text_bars(text, 10, "Tr1") is None
    assert bwv_text.text_bars(text, 11, "Fl1") is None


# the BwvText copies of this branch read through text_bars (whichever modules the branch has)
@pytest.mark.parametrize("mod", ["label_rules", "graph_labels", "headread_text"])
def test_bwvtext_copies(text, mod):
    try:
        m = importlib.import_module(f"inkmap_omr.{mod}")
    except ImportError:
        pytest.skip(f"{mod} not on this branch")
    if not hasattr(m, "BwvText"):
        pytest.skip(f"{mod} has no BwvText")
    t = m.BwvText(text)
    assert ties(t.bars(10, "Fl1")) == [[True], [True, True], [False, False]]
    assert ties(t.bars(29, "S"))[1] == [False, True, False]


def test_vote_tie_truth(text):
    try:
        ve = importlib.import_module("inkmap_omr.reader_vote_eval")
        gl = importlib.import_module("inkmap_omr.graph_labels")
    except ImportError:
        pytest.skip("reader_vote_eval not on this branch")
    tb = gl.BwvText(text).bars(29, "S")[1]
    tt = ve.fmt_ties("E4/2 F#4/1 r/1", tb)
    assert tt is not None and tt.split()[1].endswith("~") and not tt.split()[0].endswith("~")


# ---------------------------------------------------------------- the real text
def real_dir():
    for d in (os.environ.get("BWV248_TEXT"), os.path.expanduser("~/git/music/partitur/BWV248/gemeinfrei/data"),
              os.path.expanduser("~/pr/graph/bwvtext"), os.path.expanduser("~/pr/hr/bwvtext")):
        if d and os.path.exists(os.path.join(d, "10", "orch", "marks.json")):
            return d
    return None


# (mvt, part, bar, midi) of the NBA tie check: the bar's last note is tied over the barline in the printed score
CHECKED = [(10, "Fl1", 21, 78), (10, "Fl2", 3, 71), (10, "Oba2", 21, 78), (10, "Obc2", 52, 60), (10, "Vl1", 6, 83),
           (10, "Vl1", 21, 78), (15, "Fl1", 109, 71), (19, "Bc", 42, 43), (29, "S", 76, 64), (41, "Vl2", 38, 69),
           (43, "Oba1", 121, 71), (43, "Oba2", 8, 68), (43, "Oba2", 72, 71), (43, "Oba2", 96, 64), (45, "S", 17, 78),
           (45, "Va", 17, 62), (49, "Bc", 8, 40), (57, "Vl2", 43, 71), (61, "Bc", 16, 40), (62, "Oba2", 42, 71)]


@pytest.mark.parametrize("mvt,part,bar,midi", CHECKED)
def test_checked_ties(mvt, part, bar, midi):
    d = real_dir()
    if d is None:
        pytest.skip("BWV 248 text not found")
    b = bwv_text.text_bars(d, mvt, part)
    notes = [n for n in b[bar - 1] if n[1] is not None]
    assert notes[-1][1] == midi and notes[-1][3], (mvt, part, bar, notes[-1])
