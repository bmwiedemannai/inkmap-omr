from fractions import Fraction as F

from inkmap_omr import reader_real as R
from inkmap_omr import reader_tokens as T


def run(seq, bars, bar_q=F(1), **kw):
    a = R.Auto("treble", 0, 0, bar_q, bars, **kw)
    for t in ["clef:treble", "key:0"] + seq + ["<eos>"]:
        if T.TOK[t] not in a.allowed():
            return False
        a.push(T.TOK[t])
    return True


DOT8 = [((F(0), 62, F(3, 4)), (F(3, 4), 64, F(1, 4)))]


def test_tie_split_off_keeps_old_behaviour():
    assert run(["p-1", "d8", ".", "p0", "d16", "|"], DOT8)
    assert not run(["p-1", "d8", "~", "p-1", "d16", "p0", "d16", "|"], DOT8)


def test_tie_split_dotted_note():
    assert run(["p-1", "d8", ".", "p0", "d16", "|"], DOT8, tie_split=True)
    assert run(["p-1", "d8", "~", "p-1", "d16", "p0", "d16", "|"], DOT8, tie_split=True)


def test_tie_split_needs_the_tie():
    q = [((F(0), 62, F(1)),)]
    assert run(["p-1", "d8", "~", "p-1", "d8", "|"], q, tie_split=True)
    assert not run(["p-1", "d8", "p-1", "d8", "|"], q, tie_split=True)


def test_tie_split_carries_accidental():
    b = [((F(0), 61, F(3, 4)), (F(3, 4), 64, F(1, 4)))]
    assert run(["acc:#", "p-2", "d8", "~", "p-2", "d16", "p0", "d16", "|"], b, tie_split=True)


REST = [((F(0), 60, F(1, 2)), (F(1, 2), None, F(3, 2)))]


def test_rest_canon():
    assert run(["p-2", "d8", "r", "d4", ".", "|"], REST, bar_q=F(2))
    assert run(["p-2", "d8", "r", "d8", "r", "d8", "r", "d8", "|"], REST, bar_q=F(2))
    # the print's split stays allowed: three 8th rests, or 8th + quarter, or a dotted quarter
    assert run(["p-2", "d8", "r", "d4", ".", "|"], REST, bar_q=F(2), rest_canon=True)
    assert run(["p-2", "d8", "r", "d8", "r", "d8", "r", "d8", "|"], REST, bar_q=F(2), rest_canon=True)
    assert run(["p-2", "d8", "r", "d8", "r", "d4", "|"], REST, bar_q=F(2), rest_canon=True)
    # garbage pieces are not: a dotted 16th rest, 32nd rests
    assert not run(["p-2", "d8", "r", "d16", ".", "r", "d4", "r", "d32", "|"], REST, bar_q=F(2), rest_canon=True)
    assert not run(["p-2", "d8", "r", "d4", "r", "d32", "r", "d32", "r", "d16", "|"], REST, bar_q=F(2), rest_canon=True)


def test_rest_grain():
    assert R.rest_grain(F(1)) == F(1, 2)
    assert R.rest_grain(F(3, 4)) == F(1, 4)
    assert R.rest_grain(F(3, 8)) == F(1, 8)
    assert R.rest_grain(F(4)) == F(1, 2)
