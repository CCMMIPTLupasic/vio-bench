"""Tensor implementation of the joint pixel/depth scale and Student-t cost."""

import math
import torch


def conditional_whitener_torch(C, g, precision, extra):
    n = len(precision)
    if C.shape != (n, 2, 2) or g.shape != (n, 2) or extra.shape != (n,):
        raise ValueError("Aligned covariance/gradient/depth arrays required")
    if not bool(torch.isfinite(C).all() and torch.isfinite(precision).all()) or bool(
        (precision < 0).any()
    ):
        raise ValueError("Finite covariance and nonnegative precision required")
    if not torch.allclose(C, C.transpose(-1, -2), rtol=1e-5, atol=1e-7):
        raise ValueError("Symmetric pixel covariance required")
    active = precision > 0
    g = torch.where(active[:, None], g, torch.zeros_like(g))
    extra = torch.where(active, extra, torch.zeros_like(extra))
    if not bool(torch.isfinite(g).all() and torch.isfinite(extra).all()) or bool(
        (extra < 0).any()
    ):
        raise ValueError("Finite gradient and nonnegative extra variance required")
    # Fixed 2x2 analytic Cholesky avoids multi-GiB cuSOLVER batch workspace
    # for the native window's ~19000 independent tiny covariance matrices.
    a = C[:, 0, 0]
    if bool((a <= 0).any()):
        raise ValueError("Positive definite pixel covariance required")
    l00 = a.sqrt()
    l10 = C[:, 1, 0] / l00
    tail = C[:, 1, 1] - l10.square()
    if bool((tail <= 0).any()):
        raise ValueError("Positive definite pixel covariance required")
    l11 = tail.sqrt()
    W = C.new_zeros((n, 3, 3))
    W[:, 0, 0] = 1 / l00
    W[:, 1, 0] = -l10 / (l00 * l11)
    W[:, 1, 1] = 1 / l11
    variance = 1 / torch.where(active, precision, torch.ones_like(precision)) + extra
    scale = torch.where(active, variance.rsqrt(), torch.zeros_like(variance))
    W[:, 2, :2] = -g * scale[:, None]
    W[:, 2, 2] = scale
    return W


def student_t_torch(residual, dimensions, *, degrees_of_freedom=4.0):
    nu = float(degrees_of_freedom)
    if (
        residual.ndim != 2
        or dimensions.shape != (len(residual),)
        or not math.isfinite(nu)
        or nu <= 2
        or not bool(torch.isfinite(residual).all() and torch.isfinite(dimensions).all())
        or bool((dimensions < 0).any() | (dimensions > residual.shape[1]).any())
    ):
        raise ValueError("Finite Student-t residuals and dimensions required")
    squared = residual.square().sum(-1)
    cost = 0.5 * (nu + dimensions) * torch.log1p(squared / nu)
    weight = (nu + dimensions) / (nu + squared)
    return cost, weight
