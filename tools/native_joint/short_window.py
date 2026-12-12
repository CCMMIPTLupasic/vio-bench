"""Raw RGB-D correspondences and angular increments in a short joint solve.

Each relative camera pose maps source to target. Source inverse-depth noise
is marginalized to first order in the pixel factor. All relative poses in a
block share one body-frame gyro bias. Blocks are disjoint in gyro intervals.
"""

from dataclasses import dataclass
import numpy as np
import cv2

if __package__:
    from . import paired_depth
else:
    import paired_depth
from scipy.spatial.transform import Rotation


@dataclass
class Pair:
    source: np.ndarray
    target: np.ndarray
    rho: np.ndarray
    precision: np.ndarray
    omega: np.ndarray
    durations: np.ndarray
    gyro_sigma: float
    backward: bool = False
    target_rho: np.ndarray = None
    target_precision: np.ndarray = None
    source_gradient: np.ndarray = None
    source_extra: np.ndarray = None
    target_gradient: np.ndarray = None
    target_extra: np.ndarray = None
    scene_weight: np.ndarray = None
    scene_seed: np.ndarray = None
    gyro_xy_only: bool = False


def gyro_measurement(pair, bias, camera_to_body):
    body_rotation = Rotation.identity()
    for inc in Rotation.from_rotvec((pair.omega - bias) * pair.durations[:, None]):
        body_rotation = body_rotation * inc
    relative = camera_to_body.T @ body_rotation.as_matrix().T @ camera_to_body
    return relative.T if pair.backward else relative


def skew_vectors(v):
    x, y, z = v.T
    zero = np.zeros_like(x)
    return np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=1).reshape(-1, 3, 3)


def transform_left(T, step):
    """Use a rotation and translation product retraction at the identity."""
    delta = Rotation.from_rotvec(step[3:]).as_matrix()
    out = T.copy()
    out[:3, :3] = delta @ T[:3, :3]
    out[:3, 3] = delta @ T[:3, 3] + step[:3]
    return out


def project(points, K):
    return points[:, :2] / points[:, 2, None] * np.diag(K)[:2] + K[:2, 2]


def metric_points(pair, K):
    rays = np.column_stack(
        ((pair.source - K[:2, 2]) / np.diag(K)[:2], np.ones(len(pair.rho)))
    )
    return rays / pair.rho[:, None]


def initial_pose(pair, K):
    if pair.scene_seed is not None:
        return pair.scene_seed.copy(), True
    X = metric_points(pair, K)
    if len(X) < 3:
        raise ValueError("Fewer than three source metric anchors")
    if len(X) < 6:
        return np.eye(4), False
    cv2.setRNGSeed(0)
    ok, r, t, inliers = cv2.solvePnPRansac(
        X,
        np.ascontiguousarray(pair.target),
        K,
        None,
        iterationsCount=200,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        # Identity is a proposal for a robust objective using all the tracks.
        return np.eye(4), False
    r, t = cv2.solvePnPRefineLM(
        X[inliers[:, 0]], pair.target[inliers[:, 0]], K, None, r, t
    )
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(r)[0]
    T[:3, 3] = t.ravel()
    # RANSAC and LM check only their inliers. The joint step is evaluated
    # on every supported metric track, so its starting pose must be feasible.
    camera_z = np.einsum("j,nj->n", T[2, :3], X) + T[2, 3]
    if not np.isfinite(T).all() or np.any(camera_z <= 0.01):
        return np.eye(4), False
    return T, True


def pixel_linearization(pair, T, K):
    if pair.target_rho is not None:
        return paired_depth.linearization(pair, T, K, metric_points, skew_vectors)
    X = metric_points(pair, K)
    rotated = np.einsum("ij,nj->ni", T[:3, :3], X)
    Y = rotated + T[:3, 3]
    if np.any(Y[:, 2] <= 0.01):
        raise ValueError("Metric anchor behind camera")
    xy = Y[:, :2] / Y[:, 2, None]
    fx, fy = K[0, 0], K[1, 1]
    Jp = np.zeros((len(X), 2, 3))
    Jp[:, 0, 0] = fx
    Jp[:, 1, 1] = fy
    Jp[:, 0, 2] = -fx * xy[:, 0]
    Jp[:, 1, 2] = -fy * xy[:, 1]
    Jp /= Y[:, 2, None, None]
    J = np.concatenate([Jp, -np.einsum("nij,njk->nik", Jp, skew_vectors(Y))], axis=2)
    depth_column = -np.einsum("nij,nj->ni", Jp, rotated) / pair.rho[:, None]
    # Jacobian of target pixels with respect to the two measured source pixels.
    src_jac = (
        np.einsum("nij,jk->nik", Jp, T[:3, :2])
        / pair.rho[:, None, None]
        / np.array([fx, fy])
    )
    C = np.eye(2)[None] + np.einsum("nik,njk->nij", src_jac, src_jac)
    C += (
        np.einsum("ni,nj->nij", depth_column, depth_column)
        / pair.precision[:, None, None]
    )
    L = np.linalg.cholesky(C)
    return (
        np.linalg.solve(L, (project(Y, K) - pair.target)[:, :, None])[:, :, 0],
        np.linalg.solve(L, J),
        L,
    )


def gyro_residual(pair, camera_rotation, measured, camera_to_body):
    """Rotation innovation in the chronological target frame for the IMU-XY factor."""
    if pair.gyro_xy_only and pair.backward:
        camera_rotation, measured = camera_rotation.T, measured.T
    error = (
        Rotation.from_matrix(camera_rotation @ measured.T).as_rotvec() / pair.gyro_sigma
    )
    return (camera_to_body @ error)[:2] if pair.gyro_xy_only else error


def gyro_jacobians(pair, T, bias, camera_to_body):
    M = gyro_measurement(pair, bias, camera_to_body)

    def residual(R, G):
        return gyro_residual(pair, R, G, camera_to_body)

    e = residual(T[:3, :3], M)
    eps = 1.0e-6
    J = np.zeros((len(e), 6))
    B = np.empty((len(e), 3))
    for k, v in enumerate(np.eye(3) * eps):
        J[:, 3 + k] = (
            residual(Rotation.from_rotvec(v).as_matrix() @ T[:3, :3], M) - e
        ) / eps
        B[:, k] = (
            residual(T[:3, :3], gyro_measurement(pair, bias + v, camera_to_body)) - e
        ) / eps
    return e, J, B


def student_dimension_factor(pair):
    factor = 6.0 if pair.target_precision is None else 6.0 + (pair.target_precision > 0)
    return factor if pair.scene_weight is None else factor * pair.scene_weight


def solve_block(
    pairs, K, camera_to_body, prior_mean, prior_cov, *, use_gyro=True, iterations=5
):
    """Profile independent 6-DoF increments out of the one shared bias solve."""
    seed = [initial_pose(pair, K) for pair in pairs]
    poses = [x[0] for x in seed]
    bias = np.array(prior_mean, float)
    P = np.linalg.inv(prior_cov)
    stats = {"pairs": len(pairs), "pnp_valid": sum(ok for _, ok in seed), "accepted": 0}
    for _ in range(iterations):
        info = P.copy()
        bias_rhs = -P @ (bias - prior_mean)
        blocks = []
        cost = 0.5 * (bias - prior_mean) @ P @ (bias - prior_mean)
        Ls = []
        for pair, T in zip(pairs, poses):
            r, J, L = pixel_linearization(pair, T, K)
            Ls.append(L)
            s = np.einsum("ni,ni->n", r, r)
            weights = student_dimension_factor(pair) / (4.0 + s)
            cost += np.sum(0.5 * student_dimension_factor(pair) * np.log1p(s / 4.0))
            H = np.einsum("n,nij,nik->jk", weights, J, J)
            rhs = -np.einsum("n,nij,ni->j", weights, J, r)
            cross = np.zeros((6, 3))
            if use_gyro:
                e, A, B = gyro_jacobians(pair, T, bias, camera_to_body)
                cost += 0.5 * e @ e
                H += A.T @ A
                rhs -= A.T @ e
                cross = A.T @ B
                info += B.T @ B
                bias_rhs -= B.T @ e
            H += np.diag(1e-6 * (1.0 + np.diag(H)))
            inv_cross = np.linalg.solve(H, cross)
            inv_rhs = np.linalg.solve(H, rhs)
            info -= cross.T @ inv_cross
            bias_rhs -= cross.T @ inv_rhs
            blocks.append((inv_rhs, inv_cross))
        db = np.linalg.solve(info, bias_rhs)
        steps = [z - X @ db for z, X in blocks]
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = [transform_left(T, alpha * d) for T, d in zip(poses, steps)]
            b = bias + alpha * db
            trial = 0.5 * (b - prior_mean) @ P @ (b - prior_mean)
            for T, pair, L in zip(candidate, pairs, Ls):
                Y = np.einsum("ij,nj->ni", T[:3, :3], metric_points(pair, K)) + T[:3, 3]
                if np.any(Y[:, 2] <= 0.01):
                    trial = np.inf
                    break
                raw = (
                    project(Y, K) - pair.target
                    if pair.target_rho is None
                    else paired_depth.observations(pair, Y, K)
                )
                r = np.linalg.solve(L, raw[:, :, None])[:, :, 0]
                trial += np.sum(
                    0.5
                    * student_dimension_factor(pair)
                    * np.log1p(np.einsum("ni,ni->n", r, r) / 4.0)
                )
                if use_gyro:
                    e = gyro_residual(
                        pair,
                        T[:3, :3],
                        gyro_measurement(pair, b, camera_to_body),
                        camera_to_body,
                    )
                    trial += 0.5 * e @ e
            if trial <= cost + 1e-10:
                poses, bias = candidate, b
                stats["accepted"] += 1
                accepted = True
                break
        if not accepted or max(np.linalg.norm(d) for d in steps) * alpha < 1e-5:
            break
    return poses, bias, stats


def conditional_bias_covariance(pairs, poses, bias, camera_to_body, K, prior_cov):
    """Marginalize the local relative poses using only undamped information.

    This is conditional local curvature. Tracks shared across image intervals
    can correlate residuals, so this is not a calibrated physical covariance.
    """
    information = np.linalg.inv(prior_cov)
    for pair, pose in zip(pairs, poses):
        residual, pixel_J, _ = pixel_linearization(pair, pose, K)
        squared = np.einsum("ni,ni->n", residual, residual)
        weights = student_dimension_factor(pair) / (4.0 + squared)
        pixel_H = np.einsum("n,nij,nik->jk", weights, pixel_J, pixel_J)
        _, gyro_J, bias_J = gyro_jacobians(pair, pose, bias, camera_to_body)
        pose_H = pixel_H + gyro_J.T @ gyro_J
        cross = gyro_J.T @ bias_J
        if np.linalg.matrix_rank(pose_H, hermitian=True) < 6:
            raise ValueError("Unobservable relative pose in bias marginal")
        contribution = bias_J.T @ bias_J - cross.T @ np.linalg.solve(pose_H, cross)
        information += 0.5 * (contribution + contribution.T)
    np.linalg.cholesky(information)
    return np.linalg.inv(information)
