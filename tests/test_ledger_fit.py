#!/usr/bin/env python3
"""Tests of reader_job.ledger_mismatch with the height premise (+lfit, strand vetoes, 26 Dec 2026).

Usage: python -I test_ledger_fit.py      (plain asserts, prints "ok")
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_job as J  # noqa: E402

SP = 20
STAFF = [(0, 400, [0, 400], [200, 200])]          # one staff, middle line at y = 200


def page(ledger_rows=()):
    cls = np.zeros((400, 400), np.uint8)
    for y in ledger_rows:
        cls[y - 1:y + 2, 170:230] = 17
    return cls


def bar(y):
    # A5 in the treble clef: staff position 10, the first ledger line above, at y = 140
    return {"clef": "G2", "notes": [{"step": "A", "octave": 5, "x": 200, "y": y}]}


def test_production_check_unchanged():
    assert J.ledger_mismatch(bar(140), page([140]), STAFF, SP) is False       # its line is there
    assert J.ledger_mismatch(bar(140), page(), STAFF, SP) is True             # need 1, seen 0
    assert J.ledger_mismatch(bar(140), page([140]), STAFF, SP, fit=J.LEDGER_FIT) is False
    assert J.ledger_mismatch(bar(140), page(), STAFF, SP, fit=J.LEDGER_FIT) is True


def test_a_head_off_its_height_gives_no_opinion():
    # the head stands four spaces above where an A5 is on this staff (a note of a full score that
    # is nearer to the staff above, or a bar whose clef the manifest does not name)
    assert J.ledger_mismatch(bar(60), page(), STAFF, SP) is True
    assert J.ledger_mismatch(bar(60), page(), STAFF, SP, fit=J.LEDGER_FIT) is False
    # within the tolerance the check speaks
    assert J.ledger_mismatch(bar(140 - 14), page(), STAFF, SP, fit=J.LEDGER_FIT) is True
    assert J.ledger_mismatch(bar(140 - 16), page(), STAFF, SP, fit=J.LEDGER_FIT) is False
    # one note off its height does not hide the mismatch of another
    b = {"clef": "G2", "notes": [{"step": "A", "octave": 5, "x": 200, "y": 60},
                                 {"step": "A", "octave": 5, "x": 300, "y": 140}]}
    assert J.ledger_mismatch(b, page(), STAFF, SP, fit=J.LEDGER_FIT) is True


def test_the_notes_left_out_say_how_far_off_they_stand():
    """off (the bar's "ledger_off"): the misfit of every note the height premise leaves out, in staff
    spaces; a note that fits is not in the list, and the list does not change the verdict."""
    for y, want in ((140, []), (140 - 14, []), (140 - 16, [0.8]), (120, [1.0]), (60, [4.0]), (180, [2.0])):
        off = []
        v = J.ledger_mismatch(bar(y), page(), STAFF, SP, fit=J.LEDGER_FIT, off=off)
        assert off == want and v == J.ledger_mismatch(bar(y), page(), STAFF, SP, fit=J.LEDGER_FIT), (y, off)
    off = []
    J.ledger_mismatch(bar(60), page(), STAFF, SP, off=off)       # without the premise nothing is left out
    assert off == []


def test_debug_list_does_not_change_the_verdict():
    for y, rows in ((140, [140]), (140, []), (60, [])):
        dbg = []
        assert J.ledger_mismatch(bar(y), page(rows), STAFF, SP, dbg=dbg) == \
            J.ledger_mismatch(bar(y), page(rows), STAFF, SP)
        assert len(dbg) == 1 and dbg[0]["need"] == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("ok")
