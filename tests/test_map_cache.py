#!/usr/bin/env python3
"""reader_job --cache: a page's class maps appear in the cache whole or not at all."""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from inkmap_omr import reader_job as J

cls = np.arange(12, dtype=np.uint8).reshape(3, 4)
with tempfile.TemporaryDirectory() as d:
    cf = os.path.join(d, "a.npz")
    J.save_maps(cf, cls)
    assert os.listdir(d) == ["a.npz"] and (np.load(cf)["cls"] == cls).all()

    # a write that fails half way leaves the old file and nothing else
    real = np.savez_compressed

    def broken(f, **kw):
        f.write(b"half")
        raise OSError("disk full")
    np.savez_compressed = broken
    try:
        J.save_maps(cf, cls + 1)
        raise AssertionError("the error is not reported")
    except OSError:
        pass
    finally:
        np.savez_compressed = real
    assert os.listdir(d) == ["a.npz"] and (np.load(cf)["cls"] == cls).all()
print("ok")
