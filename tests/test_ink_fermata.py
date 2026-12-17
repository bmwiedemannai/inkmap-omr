import numpy as np

from inkmap_omr import ink_fermata as F


def strip(blobs, width=400):
    """maps (32, 128, width): paper everywhere, script (class 7) rectangles
    (x, y_centre_sp_above_staff_centre, w_sp, h_sp) at 8 px per staff space."""
    m = np.zeros((32, 128, width), np.uint8)
    m[0] = 255
    for x, cy, w, h in blobs:
        y0 = int(64 - cy * 8 - h * 4)
        m[0, y0:y0 + int(h * 8), x:x + int(w * 8)] = 0
        m[F.SCRIPT, y0:y0 + int(h * 8), x:x + int(w * 8)] = 255
    return m


TOK = ["p4", "d4", "^", "p5", "d4", "|"]


def test_arc_keeps():
    out, info = F.check(TOK, strip([(100, 3.0, 2.0, 1.0)]))
    assert out == TOK and info[0]["kept"] and info[0]["why"] == "arc"


def test_tr_glyph_demotes():
    out, info = F.check(TOK, strip([(100, 3.0, 0.9, 1.0)]))
    assert out == ["p4", "d4", "?^", "p5", "d4", "|"]
    assert not info[0]["kept"] and info[0]["why"] == "no fermata arc in bar"


def test_no_script_keeps():
    out, info = F.check(TOK, strip([]))
    assert out == TOK and info[0]["why"] == "no script ink"


def test_outside_zone_ignored():
    # a wide blob far from the staff (lyrics zone) is no arc: the bar counts as without script ink
    out, info = F.check(TOK, strip([(100, 7.0, 2.0, 1.0)]))
    assert out == TOK and info[0]["why"] == "no script ink"


def test_no_fermata_untouched():
    t = ["p4", "d4", "|"]
    assert F.check(t, strip([])) == (t, [])
