"""Soft membership in the principal translation for one delivered tracker packet."""

import numpy as np

if __package__:
    from .motion_groups import fit_groups
    from .short_window import Pair
else:
    from motion_groups import fit_groups
    from short_window import Pair


def packet_membership(point, frame, xy, visible, calibration, size, sample_depth):
    """Use only the last transition. Unseen and depthless tracks remain neutral."""
    values = np.ones(len(point), dtype=np.float32)
    if not len(point):
        return values, False, 0
    last = int(frame.max())
    a = np.flatnonzero((frame == last - 1) & visible)
    b = np.flatnonzero((frame == last) & visible)
    keys, ia, ib = np.intersect1d(point[a], point[b], return_indices=True)
    if len(keys) < 12:
        return values, False, 0
    a, b = a[ia], b[ib]
    rho, precision, valid = sample_depth(frame[a], xy[a])
    n = int(valid.sum())
    if n < 12:
        return values, False, n
    fx, fy, cx, cy = calibration
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    pair = Pair(
        source=xy[a[valid]].astype(float),
        target=xy[b[valid]].astype(float),
        rho=rho[valid],
        precision=precision[valid],
        omega=np.empty((0, 3)),
        durations=np.empty(0),
        gyro_sigma=1.0,
    )
    weights, _, split = fit_groups(pair, K, *size)
    if split:
        keys = keys[valid]
        index = np.searchsorted(keys, point).clip(0, len(keys) - 1)
        matched = keys[index] == point
        values[matched] = weights[index[matched]]
    return values, split, n


def measure_packet(slam, start):
    rows = slice(start, None)

    def cpu(t):
        return t.detach().cpu().numpy()

    frame = cpu(slam.jj[rows])
    intrinsics = cpu(slam.intrinsics_[int(frame.max())]) if len(frame) else None
    return packet_membership(
        cpu(slam.kk[rows]),
        frame,
        cpu(slam.targets[0, rows]),
        cpu(slam.weights[0, rows, 0]) > 0,
        intrinsics,
        (slam.wd, slam.ht),
        slam.tracked_depth.sample,
    )
