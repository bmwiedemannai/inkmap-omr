"""Round 4 additions to the readers' page generator (reader_data): closed-score systems, corpus
music, unisons, the reader-neutral truth.  No LilyPond is run: the tests look at the LilyPond text
and the labels."""
import hashlib
import json
import random

import pytest

from inkmap_omr import reader_data as D
from inkmap_omr import reader_tokens as T


@pytest.fixture
def flags():
    keep = (D.SYSTEM_SHARE, D.CORPUS, D.CORPUS_SHARE, D.UNISON, D.TWO_VOICE_SHARE, D._CORPUS)
    yield
    D.SYSTEM_SHARE, D.CORPUS, D.CORPUS_SHARE, D.UNISON, D.TWO_VOICE_SHARE, D._CORPUS = keep


def test_default_pages_unchanged():
    """With the new options off the pages and labels are those of inkmap-omr c795804."""
    if D.bwv_index():
        pytest.skip("a score project is configured: the pages draw from its text")
    h = hashlib.sha256()
    for idx in range(40):
        ly, lab = D.build_page(0, idx)
        h.update(ly.encode())
        h.update(json.dumps(lab, sort_keys=True).encode())
    assert h.hexdigest()[:16] == "b2e3490986fcbab1"


def test_system_page(flags):
    D.SYSTEM_SHARE, D.UNISON = 1.0, 0.2
    for idx in range(6):
        ly, page = D.build_page(7, idx)
        st = page["staves"]
        assert page["systems"] and len(st) % 2 == 0 and len(st) >= 4
        assert ly.count("\\new Staff <<") == len(st)
        for a, b in zip(st[::2], st[1::2]):
            assert (a["clef"], b["clef"]) == ("treble", "bass")
            assert (a["key"], a["time"], a["bars"], a["width_sp"]) == (b["key"], b["time"], b["bars"], b["width_sp"])
            assert (a["sys"]["staff"], b["sys"]["staff"]) == (0, 1) and a["sys"]["group"] == b["sys"]["group"]
            for s in (a, b):
                assert s["tokens"].count("|") == s["bars"] == len(s["truth2"])
                ev = [e for bar in T.parse(s["tokens"])[3] for e in bar if e["kind"] in ("note", "rest")]
                n = sum(len(x["notes"]) + len(x["rests"]) for x in s["truth2"])
                assert len(ev) == n


def test_unisons_and_second_heads(flags):
    D.UNISON = 1.0
    uni = two = 0
    for seed in range(30):
        rng = random.Random(seed)
        _text, lab = D.build_staff2(rng, 0, 28)
        for bar in lab["truth2"]:
            v1 = {(n["on"], h["pos"]) for n in bar["notes"] if n["v"] == 1 for h in n["heads"]}
            v2 = {(n["on"], h["pos"]) for n in bar["notes"] if n["v"] == 2 for h in n["heads"]}
            uni += len(v1 & v2)
            two += sum(len(n["heads"]) > 1 for n in bar["notes"] if n["v"])
    assert uni > 20 and two > 20


def test_corpus_system(flags, tmp_path):
    def m(*notes):                      # one 4/4 measure of quarters / halves
        out, on = [], 0
        for midi, q in notes:
            out.append([str(on), midi, str(q), False, "", False])
            on += q
        return out
    parts = [[m((72, 1), (74, 1), (76, 2)), m((77, 2), (76, 2)), None],
             [m((67, 2), (67, 2)), m((69, 2), (67, 2)), None],
             [m((60, 1), (59, 1), (60, 2)), m((60, 2), (60, 2)), None],
             [m((48, 4)), m((41, 2), (48, 2)), None]]
    f = tmp_path / "c.json"
    f.write_text(json.dumps([{"name": "t.mxl", "coll": "bach", "key": 0, "time": "4/4", "parts": parts}]))
    D.CORPUS, D.CORPUS_SHARE, D._CORPUS = str(f), 1.0, None
    seen = set()
    for seed in range(12):
        s = D.build_system(random.Random(seed), 0, 28)
        if s is None:
            continue
        text, (up, lo) = s
        assert up["sys"]["music"] == "corpus:t.mxl" and up["bars"] == lo["bars"] <= 2
        seen.add(up["bars"])
        heads = [h["midi"] for b in up["truth2"] for n in b["notes"] for h in n["heads"]]
        assert set(heads) <= {72, 74, 76, 77, 67, 69}
        low = [h["midi"] for b in lo["truth2"] for n in b["notes"] for h in n["heads"]]
        assert set(low) <= {60, 59, 48, 41}
        if up["bars"] == 2 and "v1" in up["tokens"]:
            toks = " ".join(up["tokens"])
            assert "v1 p5 d4 v2 p2 d2 v1 p6 d4 v1 p7 d2 v2 p2 d2 |" in toks
    assert seen
