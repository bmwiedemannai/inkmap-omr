#!/usr/bin/env python3
"""reader_orchlabels.pickup_lengths: the pickup bar of a movement and its length (20 Dec 2026).

Usage: python -I test_orchlabels_pickup.py      (plain asserts, prints "ok")
"""
import os
import sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr import reader_orchlabels as O  # noqa: E402


def test_pickup_lengths():
    tr = {(23, "S", 1): {"fmt": "G5/3/2"}, (23, "Fl2", 1): {"fmt": "R"},
          (23, "S", 2): {"fmt": "G5/6"}, (5, "S", 1): {"fmt": "E4/1"}}
    mv = {"23": {"pickup0": True, "time": "12/8"}, "5": {"time": "4/4"}}
    assert O.pickup_lengths(tr, mv) == {23: (1, F(3, 2))}


def test_no_pickup_without_notes():
    tr = {(7, "S", 0): {"fmt": "R"}, (7, "S", 1): {"fmt": "E4/4"}}
    assert O.pickup_lengths(tr, {"7": {"pickup0": True}}) == {}


if __name__ == "__main__":
    test_pickup_lengths()
    test_no_pickup_without_notes()
    print("ok")
