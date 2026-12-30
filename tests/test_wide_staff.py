"""Lines wider than the readers' strip, and pages with two staff sizes."""
import unittest

import numpy as np

from inkmap_omr import reader_data as D
from inkmap_omr import reader_job as J


def page(tops, w=1600, h=1400):
    """Staff-line mask with staves at [(top line y, staff space)]."""
    m = np.zeros((h, w), bool)
    for y, sp in tops:
        for k in range(5):
            r = int(round(y + k * sp))
            m[r:r + 2, 100:w - 100] = True
    return m


class TwoSizes(unittest.TestCase):
    def test_second_size_is_found_and_first_unchanged(self):
        small, big = 16, 21
        m = page([(100, small), (250, small), (400, big), (560, big), (800, small), (950, small), (1100, big), (1250, big)])
        for sp, n1, n2 in ((small, 4, big), (big, 4, small)):
            found = D.find_staves(m, sp)
            self.assertEqual(len(found), n1)
            before = [f[:2] + f[4:] for f in found]
            more, s2 = D.second_size(m, sp, found)
            self.assertEqual(len(more), 4)
            self.assertAlmostEqual(s2, n2, delta=0.6)
            self.assertEqual([f[:2] + f[4:] for f in found], before)
            ys = sorted(f[4] for f in found + more)
            want = sorted(y + 2 * s for y, s in
                          [(100, small), (250, small), (400, big), (560, big), (800, small), (950, small), (1100, big), (1250, big)])
            for a, b in zip(ys, want):
                self.assertAlmostEqual(a, b, delta=2)

    def test_one_size_gives_nothing(self):
        m = page([(100, 18), (300, 18), (500, 18), (700, 18)])
        self.assertEqual(D.second_size(m, 18, D.find_staves(m, 18)), ([], None))
        self.assertEqual(D.second_size(m, 18, []), ([], None))

    def test_bars_go_to_the_size_of_their_staff(self):
        m = page([(100, 16), (400, 21)])
        found = D.find_staves(m, 16)
        more, s2 = D.second_size(m, 16, found)
        bar = lambda i, y: {"id": i, "notes": [{"x": 800, "y": y, "rest": False}]}
        bars = [bar("a", 130), bar("b", 440), {"id": "c", "notes": []}]
        g = J.size_groups(bars, found + more, [16] * len(found) + [s2] * len(more), 16)
        self.assertEqual([[b["id"] for b in x[1]] for x in g], [["a", "c"], ["b"]])
        one = J.size_groups(bars, found, [16] * len(found), 16)
        self.assertEqual(len(one), 1)
        self.assertIs(one[0][1], bars)


class LongLines(unittest.TestCase):
    def test_only_wide_strips_change(self):
        import torch
        x = torch.rand(3, D.STRIP_H, D.MAX_W)
        self.assertIs(J.fit_width(x), x)
        y = torch.zeros(3, D.STRIP_H, D.MAX_W + 400)
        y[:, :, -100:] = 1
        z = J.fit_width(y)
        self.assertEqual(tuple(z.shape), (3, D.STRIP_H, D.MAX_W))
        self.assertTrue(bool((z[:, :, -60:] == 1).all()))      # the end of the line is kept


if __name__ == "__main__":
    unittest.main()
