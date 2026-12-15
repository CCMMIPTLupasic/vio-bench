"""One conditional Gauss-Newton translation step. No mutation of the BA state."""

import numpy as np
import torch


def scatter(x, idx, n):
    out = x.new_zeros((n, *x.shape[1:]))
    return out.index_add_(0, idx, x)


def normal_blocks(
    rows, source, target, points, n, m, birth_weight, birth_residual, profile=True
):
    """Pose increments in camera coordinates. Index -1 denotes a pinned pose."""
    r, A, B, z, w = rows
    i, j = (source + 1).clamp_min(0), (target + 1).clamp_min(0)
    stride = n + 1
    J = torch.cat((A[0, :, :, :3], B[0, :, :, :3]), -1)
    JT = (w[0] * J).transpose(1, 2)
    H = JT @ J
    rhs = JT @ r[0]
    h = scatter(H[:, :3, :3], i * stride + i, stride**2)
    h.index_add_(0, i * stride + j, H[:, :3, 3:])
    h.index_add_(0, j * stride + i, H[:, 3:, :3])
    h.index_add_(0, j * stride + j, H[:, 3:, 3:])
    h = h.view(stride, stride, 3, 3)[1:, 1:].permute(0, 2, 1, 3).reshape(n * 3, n * 3)
    v = scatter(rhs[:, :3, 0], i, stride)
    v.index_add_(0, j, rhs[:, 3:, 0])
    v = v[1:].reshape(-1)
    result = {"fixed": (h, v)}
    if profile:
        e = JT @ z[0]
        E = scatter(e[:, :3, 0], i * m + points, stride * m)
        E.index_add_(0, j * m + points, e[:, 3:, 0])
        E = E.view(stride, m, 3)[1:].transpose(1, 2).reshape(n * 3, m)
        Z = (z[0] * w[0]).transpose(1, 2)
        depth = scatter((Z @ z[0]).flatten(), points, m) + birth_weight + 1.0e-4
        b = scatter((Z @ r[0]).flatten(), points, m) + birth_weight * birth_residual
        E_Q = E / depth[None]
        result["schur"] = (h - E_Q @ E.T, v - E_Q @ b)
    return result


def solve(blocks, rotation):
    """Small dense SPD solve in double precision, native ep/lm regularizers."""
    from scipy.linalg import cho_factor, cho_solve

    keys = list(blocks)
    systems = (
        torch.stack([torch.cat([H, g[:, None]], 1) for H, g in blocks.values()])
        .detach()
        .cpu()
        .double()
        .numpy()
    )
    out = {}
    for key, s in zip(keys, systems):
        H, g = s[:, :-1], s[:, -1]
        H = 0.5 * (H + H.T)
        H += np.diag(10 + 1.0e-4 * np.maximum(np.diag(H), 0))
        dx = cho_solve(cho_factor(H), g).reshape(-1, 3)
        # Left-camera translation increment -> camera centre shift in world.
        out[key] = -np.einsum("nij,nj->ni", rotation, dx)
    return out


def reliability(model, C, ids, inv):
    mask = (
        (model.o.valid_revision_count >= 2)
        & (model.raw > 0).all(-1)
        & (model.ii != model.jj)
    )
    valid = mask.to(C.dtype)
    variance = (0.5 * (C[:, 0, 0] + C[:, 1, 1]) - 1.0).clamp_min(0)
    sums = scatter(torch.stack([valid, valid / (1 + variance)], 1), inv, len(ids))
    trust = (1 + sums[:, 1]) / (1 + sums[:, 0])
    return torch.where(model.ii != model.jj, trust[inv], 1.0)


def apply_time_deltas(delta, n, first, last, lag=0):
    """Extract visual step changes, accounting for the fixed part of the window."""
    t = np.arange(first, last + 1) - lag
    local = t - (n - len(delta))
    z = np.vstack([np.zeros((1, 3)), delta])
    return z[(local + 1).clip(min=0)] - z[local.clip(min=0)]


class HeadCorrection:
    """Relative camera-centre corrections inside a single graph linearization.

    The first batch defines the stream origin. At every next two-frame publication
    use the common window reference. The caller handles any unpaired last frame
    by holding the last world displacement.
    """

    def __init__(self):
        self.start = None
        self.last = np.zeros(3)

    def step(self, delta, n, first, last, support):
        if (
            delta.ndim != 2
            or delta.shape[1] != 3
            or not np.isfinite(delta).all()
            or first < 0
            or first > last
            or last != n - 1
            or len(delta) > n
        ):
            raise ValueError("Invalid publication or camera offsets")
        if self.start is None:
            self.start = first
            return np.zeros((last - first + 1, 3))
        if last == first:
            return self.last[None].copy()
        if (
            first <= self.start
            or last - first != 1
            or support < 2
            or support >= len(delta)
        ):
            raise ValueError("Unsupported head or optimization window")
        cutoff = max(self.start, last - support)
        result = (
            delta[first + len(delta) - n : last + 1 + len(delta) - n]
            - delta[cutoff + len(delta) - n]
        )
        self.last = result[-1].copy()
        return result
