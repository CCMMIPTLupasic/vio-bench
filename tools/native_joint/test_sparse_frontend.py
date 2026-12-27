import numpy as np
from .sparse_frontend import gather_depth, heatmap_nms
from .uncertainty import local_depth_geometry


def test_sparse_geometry_masks_borders_holes_and_invalid_centres():
    rng = np.random.default_rng(42)
    maps = rng.uniform(-.3, 1, (4, 2, 64, 48)).astype("f")
    maps[0, 0, 1, 0] = np.nan
    maps[0, 1, 0, 1] = np.inf
    xy = rng.uniform(-.5, 65, (500, 2))
    xy[:6] = [[np.nan, 1], [0, 0], [47, 63], [47.9, 60], [-.3, 1], [1.5, 2.5]]
    C = rng.normal(size=(len(xy), 2, 2))
    frames = rng.integers(len(maps), size=len(xy))
    frames[:6] = 0
    rho, p, mask, slope, extra, missing = gather_depth(frames, xy, C, maps.__getitem__, .1)
    assert np.all(rho[~mask] == 0) and np.all(p[~mask] == 0)
    assert not mask[[0, 3, 4]].any()
    for f, m in enumerate(maps):
        indices = frames == f
        a, b, c = local_depth_geometry(*m, xy[indices], C[indices])
        np.testing.assert_equal(slope[indices], a)
        np.testing.assert_allclose(extra[indices], b, rtol=1e-14)
        np.testing.assert_equal(missing[indices], c)


def test_greedy_nms_handles_chains_and_ties_at_edges():
    # Pixel 3 is suppressed by 0 so it cannot suppress 6.
    pts = np.array([[0, 3, 6, 9, 5], [0, 0, 0, 9, 9], [.9, .8, .7, .6, .6]])
    out, indices = heatmap_nms(pts, 10, 10, 4)
    assert indices[:2].tolist() == [0, 2]
    assert len(indices) == 3 and indices[2] in (3, 4)
    np.testing.assert_equal(out, pts[:, indices])
