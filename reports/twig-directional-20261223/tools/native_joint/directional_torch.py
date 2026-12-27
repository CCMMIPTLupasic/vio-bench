"""Whitened image axes, frozen during one nonlinear line search."""

import torch


def rotate(M, Jz, angle=0.0):
    d = (M[:, :2, :2] @ Jz[0])[..., 0]
    mag = torch.linalg.vector_norm(d, dim=1, keepdim=True)
    mask = torch.isfinite(d).all(1) & (mag[:, 0] > 1.0e-8)
    d = torch.where(mask[:, None], d / mag.clamp_min(1.0e-8), torch.zeros_like(d))
    u, v = d.unbind(1)
    if angle:
        if angle != 45:
            raise ValueError("only the 45-degree control is supported")
        u, v = (u - v) * (0.5**0.5), (u + v) * (0.5**0.5)
    R = torch.stack([u, v, -v, u], dim=-1).reshape(-1, 2, 2)
    B = M.clone()
    B[:, :2] = torch.where(mask[:, None, None], R @ M[:, :2], M[:, :2])
    return B, mask


def separated(res, dims, nu, mask, fraction, kind="split"):
    # Same quadratic curvature at zero as the default radial Student loss.
    sq = res.square()
    total = sq.sum(1, keepdim=True)
    scale = (nu + dims.to(res.dtype))[:, None]
    mix = mask.to(res.dtype)[:, None] * fraction
    if kind in ("protect_cross", "protect_along"):
        # The extra term is bounded by u. A large v can no longer
        # restore the full small-residual precision of the other axis.
        i, j = (0, 1) if kind == "protect_cross" else (1, 0)
        u = sq[:, i : i + 1] / nu
        v = sq[:, j : j + 1] / nu
        val = total / nu + u * (v / (1 + v))
        grad = torch.ones_like(res)
        grad[:, i : i + 1] += v / (1 + v)
        grad[:, j : j + 1] += u / (1 + v).square()
        cost = (
            0.5 * scale * ((1 - mix) * torch.log1p(total / nu) + mix * torch.log1p(val))
        )
        weight = scale * ((1 - mix) / (nu + total) + mix * grad / (nu * (1 + val)))
        return cost[:, 0], weight
    cost = (
        0.5
        * scale
        * (
            (1 - mix) * torch.log1p(total / nu)
            + mix * torch.log1p(sq / nu).sum(1, keepdim=True)
        )
    )
    weight = scale * ((1 - mix) / (nu + total) + mix / (nu + sq))
    return cost[:, 0], weight
