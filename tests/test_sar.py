import numpy as np
import pytest

from sarfs import SAR, C, raw_data, range_compress, rda, backprojection, image_x, irw_pslr, peak_cut

TARGETS = [(0.0, 5000.0, 1.0), (25.0, 5030.0, 0.6), (-30.0, 4975.0, 0.8)]


@pytest.fixture(scope="module")
def scene():
    s = SAR()
    Src = range_compress(s, raw_data(s, TARGETS))
    return s, Src, rda(s, Src)


def _sub_peak(img, i, j, axis):
    """Quadratic interpolation of |img| around (i, j) along one axis: fractional index offset."""
    a = np.abs(img)
    if axis == 0:
        y0, y1, y2 = a[i - 1, j], a[i, j], a[i + 1, j]
    else:
        y0, y1, y2 = a[i, j - 1], a[i, j], a[i, j + 1]
    return 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)


def test_range_compression_resolution():
    s = SAR(Na=64)
    Src = range_compress(s, raw_data(s, [(0.0, 5000.0, 1.0)]))
    w, pslr = irw_pslr(Src[32], C / (2 * s.fs))
    assert abs(w / (0.886 * s.range_res()) - 1) < 0.02
    assert abs(pslr + 13.26) < 0.3


def test_range_migration_matches_geometry(scene):
    s, Src, _ = scene
    one = range_compress(s, raw_data(s, [(0.0, 5000.0, 1.0)]))
    on = np.abs(one).max(1) > 0
    r = s.r_axis()[np.argmax(np.abs(one), 1)[on]]
    assert abs((r.max() - r.min()) - s.migration(5000.0)) < C / (2 * s.fs)   # within one range sample
    assert s.migration(5000.0) > 5 * s.range_res()                          # migration matters here


def test_rda_resolution_and_sidelobes(scene):
    s, _, img = scene
    wa, pa = irw_pslr(peak_cut(img, 0)[0], s.v / s.prf)
    wr, pr = irw_pslr(peak_cut(img, 1)[0], C / (2 * s.fs))
    assert abs(wa / (0.886 * s.v / s.azimuth_bandwidth()) - 1) < 0.02
    assert abs(wr / (0.886 * s.range_res()) - 1) < 0.03
    assert abs(pa + 13.26) < 0.3 and abs(pr + 13.26) < 0.4


def test_targets_land_at_their_positions(scene):
    s, _, img = scene
    x, r = image_x(s), s.r_axis()
    dx, dr = s.v / s.prf, C / (2 * s.fs)
    for x0, R0, _ in TARGETS:
        i0 = np.argmin(np.abs(x - x0)); j0 = np.argmin(np.abs(r - R0))
        win = np.abs(img[i0 - 5:i0 + 6, j0 - 3:j0 + 4])
        di, dj = np.unravel_index(np.argmax(win), win.shape)
        i, j = i0 - 5 + di, j0 - 3 + dj
        xe = x[i] + _sub_peak(img, i, j, 0) * dx
        re = r[j] + _sub_peak(img, i, j, 1) * dr
        assert abs(xe - x0) < 0.1 and abs(re - R0) < 0.15


def test_rda_matches_backprojection(scene):
    s, Src, img = scene
    x, r = image_x(s), s.r_axis()
    i0, j0 = np.argmin(np.abs(x - 0.0)), np.argmin(np.abs(r - 5000.0))
    rows, cols = slice(i0 - 10, i0 + 11), slice(j0 - 4, j0 + 5)
    bp = backprojection(s, Src, x[rows], r[cols])
    a, b = np.abs(img[rows, cols]).ravel(), np.abs(bp).ravel()
    rho = np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)
    assert rho > 0.99


def test_rcmc_needed_only_when_migration_exceeds_resolution():
    # wide beam (La = 2 m): migration 8.3 m against a 1.5 m range cell
    s = SAR()
    Src = range_compress(s, raw_data(s, [(0.0, 5000.0, 1.0)]))
    on, off = rda(s, Src), rda(s, Src, rcmc=False)
    loss = 20 * np.log10(np.abs(off).max() / np.abs(on).max())
    w_off = irw_pslr(peak_cut(off, 0)[0], s.v / s.prf)[0]
    assert loss < -6 and w_off > 1.5 * 0.886 * s.v / s.azimuth_bandwidth()
    # narrow beam (La = 8 m): migration 0.52 m, about a third of a cell: RCMC changes little
    s = SAR(La=8.0, Na=1024)
    Src = range_compress(s, raw_data(s, [(0.0, 5000.0, 1.0)]))
    loss = 20 * np.log10(np.abs(rda(s, Src, rcmc=False)).max() / np.abs(rda(s, Src)).max())
    assert loss > -1.0
