"""Unit tests for the window geometry and the scoring (no dataset needed):  python -m pytest -q"""
import numpy as np

from closeup import data as D
from closeup.evaluate import match, prf


def bar(h=200, w=160, angle_deg=30.0):
    """A synthetic elongated 'tooth' tilted by angle_deg from vertical."""
    yy, xx = np.mgrid[0:h, 0:w]
    a = np.deg2rad(angle_deg)
    u = (xx - w / 2) * np.cos(a) + (yy - h / 2) * np.sin(a)      # across the bar
    v = -(xx - w / 2) * np.sin(a) + (yy - h / 2) * np.cos(a)     # along the bar
    return (np.abs(u) < 12) & (np.abs(v) < 70)


def test_round_trip():
    pts = D.region_points(bar())
    for method_angle in (0.0, 0.7, -2.1):
        v = D.View(pts, 384, margin=0.25, angle=method_angle, shift=(0.03, -0.02))
        p = np.array([[10.0, 20.0], [150.5, 80.25]])
        assert np.allclose(v.to_native(v.to_view(p)), p)


def test_upright_makes_the_long_axis_vertical():
    mask = bar(angle_deg=30.0)
    pts = D.region_points(mask)
    v = D.View(pts, 256, margin=0.1, angle=D.long_axis_angle(pts))
    q = v.to_view(pts)
    assert np.ptp(q[:, 1]) > 4 * np.ptp(q[:, 0])  # taller than wide once turned upright


def test_window_contains_region():
    pts = D.region_points(bar())
    v = D.View(pts, 384, margin=0.25)
    q = v.to_view(pts)
    assert q.min() >= 0 and q.max() <= 383


def test_heatmap_peak_at_point():
    hm = D.heatmap([[10.3, 20.7]], 64)
    y, x = np.unravel_index(hm.argmax(), hm.shape)
    assert (x, y) in {(10, 21), (10, 20), (11, 21)}


def test_matching_is_one_to_one():
    tp, fp, fn, err = match([[0, 0], [1, 0]], [[0.5, 0]], tol=2)
    assert (tp, fp, fn) == (1, 1, 0) and len(err) == 1
    tp, fp, fn, _ = match([[0, 0]], [[5, 0]], tol=2)
    assert (tp, fp, fn) == (0, 1, 1)
    p, r, f = prf(np.array([[1, 1, 0]], float))
    assert np.isclose(p, 0.5) and np.isclose(r, 1.0)
