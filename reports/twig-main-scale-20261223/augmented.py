from tools.native_joint.joint_packet import _vision, _cross
import numpy as np
from scipy.spatial.transform import Rotation


def augmented(
    lengths,
    packet,
    gyro,
    rows,
    K,
    T,
    gain,
    start,
    noise,
    weights=None,
    *,
    normal_out=None,
):
    """Robust linearized MAP in [dtheta1, dtheta2, residual body bias, dgain]."""
    r, J, A, edge = _vision(packet, rows, K, T, gain)
    n = len(rows)
    H = np.zeros((n, 2, 10))
    H[:, :, :3] = J * (1 - 2 * edge)[:, None, None]
    H[:, :, 3:6] = J * edge[:, None, None]
    H[:, :, 9] = A
    r = r - (J @ start) * (edge == 0)[:, None]
    R = Rotation.from_quat(packet[:, 4:])
    dt = np.diff(packet[:, 0])
    dg = gyro[:-1].inv() * gyro[1:]
    innov = (R[:-1] * dg * R[1:].inv()).as_rotvec()
    innov[0] += start
    G = np.zeros((2, 3, 10))
    G[0, :, :3] = np.eye(3)
    G[1, :, :3] = -np.eye(3)
    G[1, :, 3:6] = np.eye(3)
    G[:, :, 6:9] = R[:-1].as_matrix() * dt[:, None, None]
    G = G.reshape(-1, 10) / noise.gyro
    prior = G.T @ G + np.diag([noise.angle**-2] * 6 + [noise.bias**-2] * 3 + [0.0])
    rhs = G.T @ (innov.ravel() / noise.gyro)
    prior[3:6, 3:6] += np.eye(3) * (noise.end_weight - 1) / noise.angle**2
    if noise.camera_y_angle is not None and noise.camera_y_angle != noise.angle:
        # The unknown increments are in world axes. Only replace precision along
        # the physical camera Y at each pose, including the end-anchor multiplier.
        directions = R[1:].apply(T[:3, 1])
        diff = noise.camera_y_angle**-2 - noise.angle**-2
        for i, weight in enumerate((1.0, noise.end_weight)):
            block = slice(3 * i, 3 * i + 3)
            prior[block, block] += (
                weight * diff * np.outer(directions[i], directions[i])
            )
    if noise.depth_rel:
        # Whiten along the image displacement caused by inverse depth.
        # For nonzero camera lever arm the full translation matters.
        i, j = rows[:, 0].astype(int), rows[:, 1].astype(int)
        arm = R.apply(T[:3, 3])
        center = packet[:, 1:4] * gain + arm
        delta = (center[i] - center[j]) * rows[:, 6:7]
        cam = R.as_matrix() @ T[:3, :3]
        ray = np.einsum("nji,nj->ni", cam[j], delta)
        par = ray[:, :2] * np.diag(K)[:2] - ray[:, 2:] * (rows[:, 4:6] - K[:2, 2])
        norm = np.linalg.norm(par, axis=1)
        unit = par / np.maximum(norm[:, None], 1.0e-10)
        shrink = 1 - 1 / np.sqrt(1 + (noise.depth_rel * norm / noise.pixel) ** 2)
        W = np.eye(2) - shrink[:, None, None] * unit[:, :, None] * unit[:, None, :]
        H = W @ H
        r = (W @ r[:, :, None])[:, :, 0]
    # Hold the orientation estimate fixed in the two additional length terms.
    step = np.diff(packet[:, 1:4], axis=0)
    arm = np.diff(R.apply(T[:3, 3]), axis=0)
    target, prec = lengths.T
    h = H.reshape(-1, 10)
    x = np.zeros(10)
    for _ in range(5):
        e = r + H @ x
        w = min(1.0, noise.max_tracks / n) / (noise.pixel**2 + (e * e).sum(1))
        if weights is not None:
            w *= weights
        ht = h.T * np.repeat(w, 2)
        normal = prior + np.einsum("ik,kj->ij", ht, h)
        delta = step * (gain + x[9]) + arm
        length = np.linalg.norm(delta, axis=1)
        err = (length - target) * prec
        deriv = prec * np.sum(step * delta, axis=1) / np.maximum(length, 1.0e-10)
        rw = 1.0 / (1.0 + err**2 / 4)
        normal[9, 9] += np.sum(rw * deriv**2)
        b = rhs - np.einsum("ik,k->i", ht, r.ravel())
        b[9] += np.sum(rw * deriv * (deriv * x[9] - err))
        x = np.linalg.solve(normal, b)
    if normal_out is not None:
        normal_out[:] = normal
    return x
