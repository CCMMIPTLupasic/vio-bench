"""Protect conditional visual translation information when downweighting tracks."""

import numpy as np
import torch


def camera_blocks(J, Z, inv, prior, weights):
    """Pose information with inverse depths profiled. Other camera poses fixed.

    J is [factors, residuals, 6], Z is [factors, residuals, 1],
    weights are [variants, factors] including robust & motion terms.
    """
    m = len(prior)
    J = J.double()
    Z = Z.double()
    w = weights.double()
    n = len(w)
    # Row support, robust weights and depth priors stay frozen.
    WJ = w[:, :, None, None] * J[None]
    H = WJ.flatten(1, 2).transpose(1, 2) @ J.flatten(0, 1)
    E = J.new_zeros((m, n, 6))
    E.index_add_(0, inv, (w[:, :, None] * (Z * J).sum(1)[None]).transpose(0, 1))
    depth = J.new_zeros((m, n))
    depth.index_add_(0, inv, (w * Z.square().sum((1, 2))).T)
    depth += prior.double()[:, None] + 1.0e-4
    E = E.transpose(0, 1)
    return H - E.transpose(1, 2) @ (E / depth.T[:, :, None])


def translations(H):
    """Remove the newest rotation with a pseudoinverse for rank-deficient cases."""
    H = 0.5 * (H + H.swapaxes(-1, -2))
    E = H[:, :3, 3:]
    R = H[:, 3:, 3:]
    S = H[:, :3, :3] - E @ np.linalg.pinv(
        R, rcond=1.0e-12, hermitian=True
    ) @ E.transpose(0, 2, 1)
    return 0.5 * (S + S.transpose(0, 2, 1))


def ratios(H):
    """Weakest-direction curvature of each alternative relative to linear q."""
    S = translations(H)
    eig, U = np.linalg.eigh(S[0])
    if eig[0] <= max(1.0e-9, 1.0e-10 * eig[-1]):
        return None
    W = U / np.sqrt(eig)[None, :]
    return np.linalg.eigvalsh(W.T @ S[1:] @ W)[:, 0]


def soften(ratio, floor=0.90):
    """Mix the hard gate with q. Schur concavity makes this conservative."""
    if not 0 < floor < 1:
        raise ValueError("Expected a relative information floor between zero and one")
    if ratio is None or not np.isfinite(ratio):
        return 1.0
    if ratio >= floor:
        return 0.0
    return float((floor - ratio) / (1.0 - ratio))


def attach_geometry(model, mode, trust_fn, trace, floor=0.90, cutoff=0.85):
    if mode not in ("geometry", "mass", "sparse"):
        raise ValueError("Unknown protection rule")
    original = model.rows

    def rows(poses, patches, intrinsics, r, Ji, Jj, Jz, valid):
        ids, inv = torch.unique(model.kk, return_inverse=True, sorted=True)
        q = trust_fn(model, model.o.covariance_px2, ids, inv)
        hard = (q >= cutoff).to(q.dtype)
        head = model.jj.max()
        i = model.ii == head
        j = model.jj == head
        if mode == "sparse":
            active = j & (~i) & (model.membership > 0) & (model.raw > 0).all(-1)
            total, bad, frame = torch.stack(
                [active.sum(), (active & (q < cutoff)).sum(), head]
            ).tolist()
            if not should_check(total, bad):
                model.membership = model.membership * q
                trace.append((int(frame), None, None, 1.0))
                return original(poses, patches, intrinsics, r, Ji, Jj, Jz, valid)
        res, A, B, Z, w = original(poses, patches, intrinsics, r, Ji, Jj, Jz, valid)
        J = A[0] * i[:, None, None] + B[0] * j[:, None, None]
        mid = patches.shape[-1] // 2
        birth = model.birth(
            ids,
            patches[0, ids, 2, mid, mid],
            model.slam.dprior_[ids],
            model.slam.dprior_w_[ids],
        )
        base = w[0, :, 0, 0]
        W = torch.stack([q, hard]) * base[None]
        active = (i ^ j) & model.pixel_support
        mass = W @ active.to(base.dtype)
        blocks = camera_blocks(J, Z[0], inv, birth, W)
        vals = (
            torch.cat([blocks.flatten(), mass.double(), head.reshape(1).double()])
            .detach()
            .cpu()
            .numpy()
        )
        h = vals[:-3].reshape(2, 6, 6)
        rel = ratios(h)
        weak = None if rel is None else float(rel[0])
        mass_ratio = None if vals[-3] <= 1.0e-12 else float(vals[-2] / vals[-3])
        alpha = soften(mass_ratio if mode == "mass" else weak, floor)
        # Recompute the exact objective at the current iterate under the new
        # memberships. energy() will use these SAME weights in the line search.
        factor = hard + alpha * (q - hard)
        model.membership = model.membership * factor
        s = res[0, :, :, 0].square().sum(-1)
        cost = 0.5 * (model.nu + model.dims) * torch.log1p(s / model.nu)
        model.data_cost = float((cost * model.membership).double().sum())
        trace.append((int(vals[-1]), weak, mass_ratio, alpha))
        return res, A, B, Z, w * factor[None, :, None, None]

    model.rows = rows


def should_check(total, bad):
    """Check only if the removed share would reach at least one tenth."""
    return total > 0 and 10 * bad >= total
