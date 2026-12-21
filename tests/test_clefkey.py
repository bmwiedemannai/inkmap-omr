import random
import re

import numpy as np

from inkmap_omr import clefkey, clefkey_synth


def test_crop_shape_and_padding():
    maps = np.full((33, 128, 100), 7, np.uint8)
    grey = np.full((128, 100), 200, np.uint8)
    x = clefkey.crop(maps, grey)
    assert x.shape == (len(clefkey.CHANNELS) + 1, clefkey.Y1 - clefkey.Y0, clefkey.W)
    assert x[0, 0, 99] == 7 and x[0, 0, 100] == 0      # a narrow strip is padded on the right
    assert x[-1, 0, 0] == 55                             # grey as ink: 255 - grey


def test_clef_names():
    assert clefkey.clef_name("C", 3) == "C3"
    assert clefkey.clef_name("percussion", 0) == "perc"
    assert clefkey.clef_name("none", 0) == "none"
    assert clefkey.clef_name("G", 5) is None


def test_shift_by_steps():
    assert clefkey_synth.shift("b'", 1) == "c''"
    assert clefkey_synth.shift("d", -2) == "b,"
    assert clefkey_synth.shift("c'", 0) == "c'"


def test_page_labels_match_the_staffs_written():
    rng = random.Random(5)
    ly, labels = clefkey_synth.page_ly(rng, 5)
    staffs = len(re.findall(r"\\new Staff\s", ly))
    assert staffs == sum(len(s) for s in labels)
    assert len(re.findall(r"\\score", ly)) == len(labels)
    # no line breaks: a broken system would show more staffs than are labelled
    assert ly.count("line-break-permission = ##f") == len(labels)
    for system in labels:
        for lab in system:
            assert clefkey.clef_name(lab["sign"], lab["line"]) in clefkey.CLEFS
            assert -7 <= lab["key"] <= 7


def test_page_is_deterministic():
    a = clefkey_synth.page_ly(random.Random(11), 11)
    b = clefkey_synth.page_ly(random.Random(11), 11)
    assert a == b
