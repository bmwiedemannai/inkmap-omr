"""find_staves: staff ends that bend away from the straight line (phone photo near the gutter)."""
import numpy as np

from inkmap_omr import reader_data as D


def page(curve, sp=20, w=2400, h=700, x0=150, x1=2250, y0=300, thick=2):
    """boolean staff mask: five lines sp apart, centre y0 + curve(x)"""
    m = np.zeros((h, w), bool)
    xs = np.arange(x0, x1)
    yc = y0 + curve(xs.astype(float))
    for k in range(-2, 3):
        for t in range(thick):
            m[(yc + k * sp).round().astype(int) + t, xs] = True
    return m, xs, yc + (thick - 1) / 2


def centre_err(st, xs, yc, sp):
    got = np.interp(xs, st[2], st[3])
    inside = (xs >= st[0]) & (xs <= st[1])
    return np.abs(got - yc)[inside].max() / sp, st[0], st[1]


def test_straight_staff_is_untouched():
    for tilt in (0.0, 0.01, -0.02):
        m, xs, yc = page(lambda x: tilt * (x - 1200))
        a = D.find_staves(m, 20.0, trace=False)
        b = D.find_staves(m, 20.0, trace=True)
        assert len(a) == len(b) == 1
        assert a[0][0] == b[0][0] and a[0][1] == b[0][1] and a[0][4] == b[0][4]
        assert np.array_equal(a[0][3], b[0][3])


def test_light_bow_is_untouched():
    # the bow the old code already follows (bands within 0.4 spaces of the line)
    m, xs, yc = page(lambda x: 6.0 * ((x - 1200) / 1050) ** 2)
    a = D.find_staves(m, 20.0, trace=False)
    b = D.find_staves(m, 20.0, trace=True)
    assert np.array_equal(a[0][3], b[0][3]) and a[0][:2] == b[0][:2]


def test_curled_ends_are_followed():
    # gutter curl at the left end (slope up to 0.3 over 10 spaces) and a bend at the right end
    def curve(x):
        return 60.0 * np.exp(-(x - 150) / 200.0) - 0.25 * np.clip(x - 1900, 0, None) ** 2 / 350.0
    m, xs, yc = page(curve)
    old = D.find_staves(m, 20.0, trace=False)
    new = D.find_staves(m, 20.0, trace=True)
    assert len(new) == 1
    e_new, x0, x1 = centre_err(new[0], xs, yc, 20.0)
    assert e_new < 0.2, e_new
    assert x0 <= 150 + 20 and x1 >= 2250 - 20, (x0, x1)
    # the old finder either cut the staff short or left its centre
    if old:
        e_old, o0, o1 = centre_err(old[0], xs, yc, 20.0)
        assert e_old > 0.4 or o0 > 150 + 40 or o1 < 2250 - 40, (e_old, o0, o1)


def test_trace_does_not_run_past_the_staff_end():
    # a stray stroke beyond the end: the traced staff ends where the untraced one does
    m, xs, yc = page(lambda x: 0.0 * x)
    m[300 - 1:300 + 1, 2300:2390] = True
    a = D.find_staves(m, 20.0, trace=False)
    b = D.find_staves(m, 20.0, trace=True)
    assert a[0][:2] == b[0][:2] and np.array_equal(a[0][3], b[0][3])
    assert b[0][1] <= 2255


def test_track_on_a_neighbouring_line_does_not_win_by_tracing():
    # NBA2 p. 37: a long flat tie under the staff is called staff, the comb locks two spaces low
    # along it; traced along the whole staff that track must not replace the staff itself
    m, xs, yc = page(lambda x: 0.0 * x)
    sp = 20
    a, b = 500, 1150
    for k in (-2, -1):                     # the upper two lines are not seen there
        m[300 + k * sp:300 + k * sp + 2, a:b] = False
    for k in (3, 4):                       # two flat strokes below the staff
        m[300 + k * sp:300 + k * sp + 2, a:b] = True
    old = D.find_staves(m, 20.0, trace=False)
    new = D.find_staves(m, 20.0, trace=True)
    assert len(old) == len(new) == 1
    e_old, _, _ = centre_err(old[0], xs, yc, 20.0)
    e_new, _, _ = centre_err(new[0], xs, yc, 20.0)
    assert e_old < 0.2 and e_new < 0.2, (e_old, e_new)
