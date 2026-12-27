"""Round 6: the triple-dotted value ("...") in the reader's tokens, and the generator's --dots / --breve-alt
options (off: no random number drawn, so pages and labels stay as they were)."""
import os
import random
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import reader_tokens as T  # noqa: E402


def test_tokens():
    assert T.VOCAB[-1] == "..." and T.TOK["..."] == T.N_VOCAB_V6 == 121
    assert T.quarters(4, 3) == Fraction(15, 8) and T.quarters(2, 3) == Fraction(15, 4)
    toks = ["<bos>", "clef:treble", "key:0", "p4", "d4", "...", "p5", "d32", "p4", "d2", "|", "<eos>"]
    clef, key, _time, bars = T.parse(toks)
    ev = [e for e in bars[0] if e.get("kind") == "note"]
    assert [e["dots"] for e in ev] == [3, 0, 0]
    assert T.event_tokens(ev[0])[-1] == "..." or "..." in T.event_tokens(ev[0])
    meas, _ = T.to_measures(bars, clef, key, Fraction(4), None)
    assert [Fraction(m[2]) for m in meas[0] if m[1] is not None] == [Fraction(15, 8), Fraction(1, 8), Fraction(2)]


def test_generator_options():
    from inkmap_omr import reader_data as D
    def bars(share, seed=5, n=400):
        rng = random.Random(seed)
        D.DOTS_SHARE = share
        out = []
        for _ in range(n):
            D.random_staff(rng)
            out.append((D.DOTTY, rng.random()))
        D.DOTS_SHARE, D.DOTTY = 0.0, False
        return out
    off = bars(0.0)
    assert not any(d for d, _r in off)
    rng = random.Random(5)                       # off: the stream of random numbers is the old one
    ref = []
    for _ in range(400):
        D.random_staff(rng); ref.append(rng.random())
    assert [r for _d, r in off] == ref
    D.DOTTY = True
    rng = random.Random(1)
    seen = set()
    for _ in range(3000):
        for v, dots, tup in D.rhythm_bar(rng, "4/4", 4, 1, False):
            seen.add(dots)
    D.DOTTY = False
    assert {2, 3} <= seen
    rng = random.Random(1)
    for _ in range(300):
        b = D.rhythm_bar(rng, "4/4", 4, 1, False)
        assert sum(T.quarters(v, d, t) for v, d, t in b) == 4, b


def test_breve_shapes():
    from inkmap_omr import reader_data as D
    def styles(alt, square, n=200):
        D.BREVE_ALT, D.BREVE_SQUARE = alt, square
        rng = random.Random(3)
        out = [D.breve_style(rng, "4/2") for _ in range(n)] + [D.breve_style(rng, "4/4")]
        D.BREVE_ALT, D.BREVE_SQUARE = 0.0, 0.0
        return out, rng.random()
    off, r = styles(0.0, 0.0)
    assert set(off) == {None} and r == random.Random(3).random()     # off: no random number drawn
    assert set(styles(1.0, 1.0)[0][:-1]) == {"altdefault"}
    sq = styles(0.0, 1.0)[0]
    assert set(sq[:-1]) == {"baroque"} and sq[-1] is None            # other metres keep the default heads
    mix = styles(0.4, 0.5)[0][:-1]
    assert {None, "altdefault", "baroque"} == set(mix)


if __name__ == "__main__":
    test_tokens()
    test_generator_options()
    test_breve_shapes()
    print("ok")
