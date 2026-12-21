#!/usr/bin/env python3
"""Tests of reader_confirm.py.  Usage: python -I test_reader_confirm.py (prints "ok")"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from inkmap_omr.reader_confirm import confirm  # noqa: E402

first = {"model": "m7/reader.pt", "bars": {
    "P1/s1/b1": {"agrees": True, "reading": "a", "conf": 0.9, "fill_ok": True},
    "P1/s1/b2": {"agrees": True, "reading": "b", "conf": 0.9, "fill_ok": True},
    "P1/s1/b3": {"agrees": True, "reading": "c", "conf": 0.9, "fill_ok": True},
    "P1/s1/b4": {"agrees": False, "reading": "d", "conf": 0.5, "fill_ok": True},
    "P1/s1/b5": {"agrees": True, "reading": "e", "conf": 0.9, "fill_ok": False}}}
second = {"model": "v4/reader.pt", "model_sha256": "x", "bars": {
    "P1/s1/b1": {"agrees": True, "reading": "a"},
    "P1/s1/b2": {"agrees": False, "reading": "z", "fill_ok": False},
    "P1/s1/b4": {"agrees": True, "reading": "d"},
    "P1/s1/b5": {"agrees": True, "reading": "e", "fill_ok": False}}}
out = confirm(first, second)
b = out["bars"]
assert b["P1/s1/b1"]["agrees"] and b["P1/s1/b1"]["confirm"] is True and "why" not in b["P1/s1/b1"]
assert not b["P1/s1/b2"]["agrees"] and b["P1/s1/b2"]["why"] == "confirm_differs"
assert not b["P1/s1/b3"]["agrees"] and b["P1/s1/b3"]["why"] == "confirm_missing"
assert b["P1/s1/b3"]["confirm"] is None and "confirm_fill_ok" not in b["P1/s1/b3"]
assert b["P1/s1/b1"]["confirm_fill_ok"] is None and b["P1/s1/b4"]["confirm_fill_ok"] is None
assert not b["P1/s1/b4"]["agrees"] and "why" not in b["P1/s1/b4"]   # never turns a mark into agreed
assert b["P1/s1/b2"]["confirm_fill_ok"] is False
assert b["P1/s1/b2"]["reading"] == "b" and out["model"] == "m7/reader.pt"
assert out["confirm_model"] == "v4/reader.pt" and first["bars"]["P1/s1/b2"]["agrees"]  # input untouched
assert not b["P1/s1/b5"]["agrees"] and b["P1/s1/b5"]["why"] == "fill_bad"   # all agree, bar too short/long
print("ok")
