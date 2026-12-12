"""Bundle metric track landmarks, camera poses and body gyro bias in a short block.

Poses map the first camera frame to each camera frame. Landmarks can acquire
their first metric depth anywhere in the block. Each point/frame contributes
one pixel or RGB-D observation. The first pose fixes the coordinate gauge.
"""

from dataclasses import dataclass, replace
import numpy as np

if __package__:
    from .short_window import gyro_jacobians, initial_pose, skew_vectors, transform_left
    from .uncertainty import conditional_whitener, local_depth_geometry
else:
    from short_window import gyro_jacobians, initial_pose, skew_vectors, transform_left
    from uncertainty import conditional_whitener, local_depth_geometry


@dataclass
class Observations:
    ids: np.ndarray
    pixels: np.ndarray
    rho: np.ndarray
    whitener: np.ndarray
    dimension: np.ndarray


def detector_segment(tracks, visibility, query_frame, query_pixels):
    """Keep the part of each track from detection to the next detector time.

    The normal cache contains repeated, equally spaced query times. For mixed
    schedules use each birth's observed next time; the last birth inherits
    the preceding interval. A packet with a single birth keeps its visible tail.
    """
    query_frame = np.asarray(query_frame)
    if not np.all(np.isfinite(query_frame)) or not np.all(
        query_frame == np.rint(query_frame)
    ):
        raise ValueError("Integer detector times required")
    times, groups = np.unique(query_frame.astype(int), return_inverse=True)
    gaps = np.diff(times)
    duration = np.r_[gaps, gaps[-1] if len(gaps) else len(tracks)]
    age = np.arange(len(tracks))[:, None] - query_frame
    keep = visibility & (age >= 0) & (age <= duration[groups])
    tracks = tracks.copy()
    frame, point = np.where(age == 0)
    tracks[frame, point] = query_pixels[point]
    return tracks, keep


def initialize(
    tracks,
    visibility,
    query_frame,
    depth_maps,
    K,
    poses,
    sample,
    *,
    separate_births=False,
):
    """Choose one landmark per 16 px cell among tracks visible at least twice."""
    frames, count = visibility.shape
    valid = visibility.copy()
    depths = np.zeros((frames, count))
    precision = np.zeros_like(depths)
    for k, (uv, maps) in enumerate(zip(tracks, depth_maps)):
        height, width = maps[0].shape
        valid[k] &= np.isfinite(uv).all(axis=1) & (uv >= 20).all(axis=1)
        valid[k] &= (uv < [width - 20, height - 20]).all(axis=1)
        rho, prec, ok = sample(*maps, uv)
        depths[k] = np.where(valid[k] & ok, rho, 0.0)
        precision[k] = np.where(valid[k] & ok, prec, 0.0)
    has_depth = precision > 0
    candidates = np.flatnonzero((valid.sum(axis=0) >= 2) & has_depth.any(axis=0))
    # Initialize at the first available depth closest in time to its query.
    age = np.abs(np.arange(frames)[:, None] - query_frame)
    anchor = np.argmin(np.where(has_depth, age, np.inf), axis=0)
    # Choose the representative in the frame nearest the block midpoint.
    center = (frames - 1) / 2.0
    mid = np.argmin(
        np.where(valid, np.abs(np.arange(frames)[:, None] - center), np.inf), axis=0
    )
    cells = np.floor(tracks[mid[candidates], candidates] / 16.0).astype(int)
    if separate_births:
        cells = np.column_stack((cells, query_frame[candidates].astype(int)))
    order = np.lexsort(
        (
            candidates,
            age[anchor[candidates], candidates],
            -valid[:, candidates].sum(axis=0),
            cells[:, 0],
            cells[:, 1],
        )
    )
    _, first = np.unique(cells[order], axis=0, return_index=True)
    ids = candidates[order[first]]
    if len(ids) < 3:
        raise ValueError("Insufficient metric landmarks in block")
    src = anchor[ids]
    uv = tracks[src, ids]
    rays = np.column_stack(((uv - K[:2, 2]) / np.diag(K)[:2], np.ones(len(ids))))
    Xsrc = rays / depths[src, ids, None]
    T = np.stack(poses)[src]
    points = np.einsum("nji,nj->ni", T[:, :3, :3], Xsrc - T[:, :3, 3])
    observations = []
    for k, pose in enumerate(poses):
        z = points @ pose[2, :3] + pose[2, 3]
        ix = np.flatnonzero(valid[k, ids] & (z > 0.01))
        measured = tracks[k, ids[ix]].astype(float)
        rho, prec = depths[k, ids[ix]], precision[k, ids[ix]]
        C = np.broadcast_to(np.eye(2), (len(ix), 2, 2))
        g, extra, _ = local_depth_geometry(*depth_maps[k], measured, C)
        W = conditional_whitener(C, g, prec, extra)
        observations.append(Observations(ix, measured, rho, W, 2 + (prec > 0)))
    return points, observations


def image_factor(pose, points, obs, K, jacobians):
    camera = points[obs.ids] @ pose[:3, :3].T + pose[:3, 3]
    z = camera[:, 2]
    if np.any(z <= 0.01):
        raise ValueError("Trial projects an observed point behind the camera")
    f = np.diag(K)[:2]
    pixels = camera[:, :2] / z[:, None] * f + K[:2, 2]
    error = np.column_stack((pixels - obs.pixels, 1 / z - obs.rho))
    r = np.einsum("nij,nj->ni", obs.whitener, error)
    squared = np.einsum("ni,ni->n", r, r)
    dimension = 4.0 + obs.dimension
    cost = np.sum(0.5 * dimension * np.log1p(squared / 4.0))
    if not jacobians:
        return cost
    D = np.zeros((len(z), 3, 3))
    D[:, 0, 0], D[:, 1, 1] = f[0] / z, f[1] / z
    D[:, :2, 2] = -f * camera[:, :2] / z[:, None] ** 2
    D[:, 2, 2] = -1 / z**2
    weight = np.sqrt(dimension / (4.0 + squared))
    D = np.einsum("nij,njk->nik", obs.whitener, D) * weight[:, None, None]
    A = np.concatenate((D, -D @ skew_vectors(camera)), axis=2)
    B = D @ pose[:3, :3]
    return cost, r * weight[:, None], A, B


def linearize(poses, points, bias, obs, imu, K, camera_to_body, mean, prior, gyro):
    n = len(imu)
    size = 6 * n + 3
    H = np.zeros((size, size))
    rhs = np.zeros(size)
    L = np.zeros((len(points), 3, 3))
    h = np.zeros((len(points), 3))
    cross = np.zeros((len(points), size, 3))
    delta = bias - mean
    cost = 0.5 * delta @ prior @ delta
    H[-3:, -3:] = prior
    rhs[-3:] = -prior @ delta
    for k, (pose, measurements) in enumerate(zip(poses, obs)):
        val, r, A, B = image_factor(pose, points, measurements, K, True)
        cost += val
        ids = measurements.ids
        Bt = B.transpose(0, 2, 1)
        L[ids] += Bt @ B
        h[ids] -= np.einsum("nji,nj->ni", B, r)
        if k:
            s = slice(6 * (k - 1), 6 * k)
            H[s, s] += A.reshape(-1, 6).T @ A.reshape(-1, 6)
            rhs[s] -= A.reshape(-1, 6).T @ r.ravel()
            cross[ids, s, :] = A.transpose(0, 2, 1) @ B
    if gyro:
        for i, pair in enumerate(imu):
            rel = np.eye(4)
            rel[:3, :3] = poses[i + 1][:3, :3] @ poses[i][:3, :3].T
            e, A, B = gyro_jacobians(pair, rel, bias, camera_to_body)
            J = np.zeros((3, size))
            J[:, 6 * i + 3 : 6 * i + 6] = A[:, 3:]
            if i:
                J[:, 6 * i - 3 : 6 * i] = -A[:, 3:] @ rel[:3, :3]
            J[:, -3:] = B
            H += J.T @ J
            rhs -= J.T @ e
            cost += 0.5 * e @ e
    return cost, H, rhs, L, h, cross


def eliminate(H, rhs, L, h, cross, damping):
    L = L.copy()
    ii = np.arange(3)
    L[:, ii, ii] += damping * (1.0 + L[:, ii, ii])
    H = H + np.diag(damping * (1.0 + np.diag(H)))
    solved = np.linalg.solve(
        L, np.concatenate((h[:, :, None], cross.transpose(0, 2, 1)), axis=2)
    )
    t, V = solved[:, :, 0], solved[:, :, 1:]
    reduced = H - np.einsum("nik,nkj->ij", cross, V)
    return 0.5 * (reduced + reduced.T), rhs - np.einsum("nik,nk->i", cross, t), t, V


def solve(
    pairs,
    tracks,
    visible,
    queries,
    maps,
    K,
    camera_to_body,
    mean,
    covariance,
    sample,
    use_gyro,
    iterations=6,
    *,
    query_pixels=None,
):
    from scipy.spatial.transform import Rotation

    if __package__:
        from .short_window import gyro_measurement
    else:
        from short_window import gyro_measurement
    poses = [np.eye(4)]
    for pair in pairs:
        seed, _ = initial_pose(pair, K)
        poses.append((np.linalg.inv(seed) if pair.backward else seed) @ poses[-1])
    imu = [replace(p, backward=False) for p in pairs]
    if query_pixels is not None:
        tracks, visible = detector_segment(tracks, visible, queries, query_pixels)
    points, obs = initialize(
        tracks,
        visible,
        queries,
        maps,
        K,
        poses,
        sample,
        separate_births=query_pixels is not None,
    )
    prior = np.linalg.inv(covariance)
    bias = mean.copy()
    accepted = 0
    for _ in range(iterations):
        cost, *system = linearize(
            poses, points, bias, obs, imu, K, camera_to_body, mean, prior, use_gyro
        )
        H, rhs, t, V = eliminate(*system, damping=1e-6)
        dx = np.linalg.solve(H, rhs)
        dl = t - V @ dx
        success = False
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            cams = [poses[0]] + [
                transform_left(T, alpha * d)
                for T, d in zip(poses[1:], dx[:-3].reshape(-1, 6))
            ]
            pt, b = points + alpha * dl, bias + alpha * dx[-3:]
            try:
                trial = sum(image_factor(T, pt, m, K, False) for T, m in zip(cams, obs))
            except ValueError:
                continue
            trial += 0.5 * (b - mean) @ prior @ (b - mean)
            if use_gyro:
                for i, pair in enumerate(imu):
                    rg = gyro_measurement(pair, b, camera_to_body)
                    err = (
                        Rotation.from_matrix(
                            cams[i + 1][:3, :3] @ cams[i][:3, :3].T @ rg.T
                        ).as_rotvec()
                        / pair.gyro_sigma
                    )
                    trial += 0.5 * err @ err
            if trial <= cost + 1e-10:
                poses, points, bias = cams, pt, b
                accepted += 1
                success = True
                break
        if not success or np.max(np.abs(alpha * dx)) < 1e-6:
            break
    if use_gyro:
        _, *system = linearize(
            poses, points, bias, obs, imu, K, camera_to_body, mean, prior, True
        )
        H, _, _, _ = eliminate(*system, damping=0.0)
        # Conditioning world and marginalizing every relative pose and 3D point.
        covariance = np.linalg.inv(
            H[-3:, -3:] - H[-3:, :-3] @ np.linalg.solve(H[:-3, :-3], H[:-3, -3:])
        )
        covariance = 0.5 * (covariance + covariance.T)
        np.linalg.cholesky(covariance)
    return (
        poses,
        bias,
        covariance,
        dict(
            accepted=accepted,
            landmarks=len(points),
            observations=sum(len(m.ids) for m in obs),
            depth_rows=sum(int(np.sum(m.dimension == 3)) for m in obs),
        ),
    )
