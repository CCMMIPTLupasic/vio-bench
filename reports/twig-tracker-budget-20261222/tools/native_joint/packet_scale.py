"""Estimate local metric scale from adjacent stereo anchors in two-step packets.

All input poses map IMU coordinates to the world. The timestamp of the third
frame determines when both steps can be released. No reference poses required.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .motion_bias import integrate


def integrated_rotation(clock, stamps, rates, updates, *, interpolation="hold"):
    """Apply motion bias estimates to samples at or after their availability."""
    times, biases = (), ()
    if len(updates):
        indices, biases = zip(*updates)
        times = clock[list(indices)]
        if np.any(np.diff(times) <= 0):
            raise ValueError("Bias updates must be ordered")
    valid = (clock >= stamps[0]) & (clock <= stamps[-1])
    rot = Rotation.identity(len(clock))
    if valid.sum() > 1:
        rot[valid] = integrate(clock[valid], stamps, np.asarray(rates, dtype=float),
                               interpolation=interpolation, bias_times=times, biases=biases)
    return rot, valid


def bridge(packet, gyro):
    """Interpolate position and distribute end rotation error over the interval."""
    v = packet.copy()
    t = v[:, 0]
    fraction = (t[1] - t[0]) / (t[2] - t[0])
    v[1, 1:4] = v[0, 1:4] + fraction*(v[2, 1:4]-v[0, 1:4])
    start, end = Rotation.from_quat(v[[0, 2], 4:])
    anchor = start * gyro[0].inv()
    residual = (anchor * gyro[2]).inv() * end
    v[1, 4:] = (anchor * gyro[1] * Rotation.from_rotvec(fraction*residual.as_rotvec())).as_quat()
    return v


def track_rows(source, target, points, inverse_depth, i, j):
    """Return matched source and target pixels with a measured source depth."""
    import cv2

    if len(points) < 8:
        return np.empty((0, 7))
    opts = dict(winSize=(17, 17), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    u = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
    v, ok, _ = cv2.calcOpticalFlowPyrLK(source, target, u, u.copy(), **opts)
    if v is None:
        return np.empty((0, 7))
    back, valid, _ = cv2.calcOpticalFlowPyrLK(target, source, v, u.copy(), **opts)
    if back is None:
        return np.empty((0, 7))
    xy = v[:, 0].astype(float)
    h, w = target.shape
    mask = ok[:, 0].astype(bool) & valid[:, 0].astype(bool)
    mask &= np.linalg.norm(back[:, 0]-points, axis=1) < .5
    mask &= (xy >= 13).all(1) & (xy < [w-13, h-13]).all(1)
    n = mask.sum()
    return np.column_stack([np.full(n, i), np.full(n, j), points[mask], xy[mask],
                            inverse_depth[mask].astype(np.float32)])


def packet_observer(image, depth, sample_maps):
    """Build a bounded-cache callback for adjacent forward and backward tracks."""
    import cv2

    @lru_cache(maxsize=3)
    def anchors(index):
        a = image(index)
        h, w = a.shape
        corners = cv2.goodFeaturesToTrack(a, 700, .005, 10, blockSize=5)
        if corners is None:
            return a, np.empty((0, 2)), np.empty(0)
        u = corners[:, 0].astype(float)
        u = u[(u > 14).all(1) & (u < [w-14, h-14]).all(1)]
        rho, _, valid = sample_maps(*depth(index), u)
        return a, u[valid], rho[valid]

    def observe(start):
        frames = [anchors(start+k) for k in range(3)]
        rows = []
        for i, j in ((0, 1), (1, 0), (1, 2), (2, 1)):
            a, u, rho = frames[i]
            rows.append(track_rows(a, frames[j][0], u, rho, i, j))
        return np.vstack(rows)
    return observe


def measure(packet, rows, K, Tbc):
    """Return unscaled robust projection cost, step gains and geometric errors.

    Each row contains local indices i,j, pixels ui,vi,uj,vj and inverse depth.
    The extrinsic lever arm is metric and must stay outside the scale variable.
    """
    r = Rotation.from_quat(packet[:, 4:])
    world_camera = r.as_matrix() @ Tbc[:3, :3]
    arm = r.apply(Tbc[:3, 3])
    pos = packet[:, 1:4]
    i, j = rows[:, 0].astype(int), rows[:, 1].astype(int)
    f, center = np.diag(K)[:2], K[:2, 2]
    rays = np.column_stack([(rows[:, 2:4]-center)/f, np.ones(len(rows))])
    src = np.einsum("nij,nj->ni", world_camera[i], rays)
    target = (rows[:, 4:6]-center)/f
    rho = rows[:, 6]

    def plane(x):
        z = np.einsum("nji,nj->ni", world_camera[j], x)
        return (z[:, :2] - target*z[:, 2, None])*f

    A = plane(pos[i]-pos[j])
    b = -plane(src) - rho[:, None]*plane(arm[i]-arm[j])
    inferred = (A*b).sum(1) / np.maximum(1e-8, (A*A).sum(1))
    parallax = np.linalg.norm(b, axis=1)
    epi = np.linalg.norm(A*inferred[:, None]-b, axis=1)
    error = A*rho[:, None]-b
    cost = np.log1p(np.sum(error**2, axis=1)/4).sum()
    return cost, inferred/rho, parallax, epi


def refine(poses, ids, gyro, covered, observe, K, Tbc, parallax_px=10.):
    """Choose the middle-pose model from *past* evidence, then fit scale locally."""
    if (poses.ndim != 2 or poses.shape[1] != 8 or not np.isfinite(poses).all()
            or np.any(np.diff(poses[:, 0]) <= 0) or not np.all(np.diff(ids) > 0)
            or not len(gyro) == len(ids) == len(poses) == len(covered) or parallax_px <= 0):
        raise ValueError("Expected finite TUM poses with increasing frame indices and times")
    out = poses.copy()
    total = np.zeros(2)
    history = []
    displacement = np.zeros(3)
    for k in range(0, len(poses)-2, 2):
        section = slice(k, k+3)
        native = poses[section]
        use_bridge = False
        gain, support = 1., 0
        selected = native
        if ids[k+2] - ids[k] == 2 and np.all(covered[section]):
            rows = observe(k)
            if len(rows):
                alt = bridge(native, gyro[section])
                use_bridge = bool(total[1] < total[0])
                scores = [measure(x, rows, K, Tbc) for x in (native, alt)]
                total += [scores[0][0], scores[1][0]]
                selected = alt if use_bridge else native
                _, ratios, parallax, epi = scores[int(use_bridge)]
                keep = (ratios > .3) & (ratios < 3) & (epi < 1) & (parallax > parallax_px)
                support = int(keep.sum())
                if support >= 10:
                    gain = float(np.median(ratios[keep]))
        history.append((k+2, use_bridge, gain, support))
        out[k+1, 4:] = selected[1, 4:]
        relative = selected[1:, 1:4]-native[0, 1:4]
        out[k+1:k+3, 1:4] = native[0, 1:4]+displacement+gain*relative
        displacement += (gain-1.)*relative[-1]
    if len(poses) % 2 == 0 and len(poses):
        out[-1, 1:4] += displacement
    return out, history
