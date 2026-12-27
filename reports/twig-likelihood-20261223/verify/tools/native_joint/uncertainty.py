"""Correlated pixel/depth errors and a joint heavy-tailed likelihood.

The local model is e_rho = gradient(rho)^T e_pixel + independent depth noise.
A depth sampled at a noisy tracked pixel is not independent of that pixel.
All scales are nominal measurement models, not calibrated posterior covariance.
"""

import numpy as np


def conditional_whitener(
    pixel_covariance, depth_gradient, depth_precision, extra_depth_variance=None
):
    C = np.asarray(pixel_covariance, float)
    g = np.asarray(depth_gradient, float)
    p = np.asarray(depth_precision, float)
    n = len(p)
    extra = (
        np.zeros(n)
        if extra_depth_variance is None
        else np.asarray(extra_depth_variance, float)
    )
    if (
        C.shape != (n, 2, 2)
        or g.shape != (n, 2)
        or p.shape != (n,)
        or extra.shape != (n,)
    ):
        raise ValueError("Aligned 2D pixel and scalar depth arrays required")
    if not np.isfinite(C).all() or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Finite covariance and nonnegative depth precision required")
    active = p > 0
    g = np.where(active[:, None], g, 0.0)
    extra = np.where(active, extra, 0.0)
    if not np.isfinite(g).all() or not np.isfinite(extra).all() or (extra < 0).any():
        raise ValueError(
            "Finite gradient and nonnegative extra depth variance required"
        )
    if not np.allclose(C, C.transpose(0, 2, 1), rtol=1e-8, atol=1e-10):
        raise ValueError("Symmetric pixel covariance required")
    L = np.linalg.cholesky(C)
    W = np.zeros((n, 3, 3))
    W[:, :2, :2] = np.linalg.solve(L, np.broadcast_to(np.eye(2), (n, 2, 2)))
    variance = np.ones(n)
    variance[active] = 1 / p[active] + extra[active]
    scale = np.zeros(n)
    scale[active] = 1 / np.sqrt(variance[active])
    W[:, 2, :2] = -g * scale[:, None]
    W[:, 2, 2] = scale
    return W


def joint_covariance(
    pixel_covariance, depth_gradient, depth_precision, extra_depth_variance=None
):
    C = np.asarray(pixel_covariance, float)
    g = np.asarray(depth_gradient, float)
    p = np.asarray(depth_precision, float)
    if (p <= 0).any():
        raise ValueError("Full covariance requires an available depth measurement")
    conditional_whitener(C, g, p, extra_depth_variance)
    extra = (
        np.zeros(len(p))
        if extra_depth_variance is None
        else np.asarray(extra_depth_variance, float)
    )
    cross = np.einsum("nij,nj->ni", C, g)
    out = np.zeros((len(p), 3, 3))
    out[:, :2, :2] = C
    out[:, :2, 2] = cross
    out[:, 2, :2] = cross
    out[:, 2, 2] = 1 / p + extra + np.einsum("ni,ni->n", g, cross)
    return out


def student_t(residual, dimensions, *, degrees_of_freedom=4.0):
    """Return exact Student-t NLL (up to fixed constants) and GN/IRLS weight.

    Residuals are already whitened by the nominal Gaussian scale matrix.
    Missing channels must be zero; dimensions counts the present channels.
    The covariance of a Student-t is not identical to its scale matrix.
    """
    r = np.asarray(residual, float)
    d = np.asarray(dimensions)
    nu = float(degrees_of_freedom)
    if (
        r.ndim != 2
        or d.shape != (len(r),)
        or not np.isfinite(r).all()
        or not np.isfinite(nu)
        or nu <= 2
        or (d < 0).any()
        or (d > r.shape[1]).any()
        or not np.isfinite(d).all()
    ):
        raise ValueError(
            "Finite residuals, dimensions and Student-t degrees of freedom >2 required"
        )
    s = np.einsum("ni,ni->n", r, r)
    cost = 0.5 * (nu + d) * np.log1p(s / nu)
    weight = (nu + d) / (nu + s)
    return cost, weight


def local_depth_geometry(rho, precision, xy, pixel_covariance, *, unknown_relative=0.1):
    """Local inverse-depth slope and conservative unmodeled-field variance.

    Measurements remain the recorded nearest pixels. Valid neighbours estimate
    a local slope; missing directions add nominal uncertainty. Curvature adds
    a variance term rather than inventing depth at an unobserved pixel.
    """
    rho = np.asarray(rho, float)
    precision = np.asarray(precision, float)
    xy = np.asarray(xy, float)
    C = np.asarray(pixel_covariance, float)
    if (
        rho.ndim != 2
        or precision.shape != rho.shape
        or xy.ndim != 2
        or xy.shape[1] != 2
        or C.shape != (len(xy), 2, 2)
        or not np.isfinite(unknown_relative)
        or unknown_relative <= 0
    ):
        raise ValueError("Aligned map/pixel geometry required")

    def sample(points):
        inside = (
            np.isfinite(points).all(1)
            & (points[:, 0] >= 0)
            & (points[:, 1] >= 0)
            & (points[:, 0] < rho.shape[1])
            & (points[:, 1] < rho.shape[0])
        )
        uv = np.rint(np.where(inside[:, None], points, 0)).astype(int)
        inside &= (uv[:, 0] < rho.shape[1]) & (uv[:, 1] < rho.shape[0])
        v = np.zeros(len(points))
        p = np.zeros(len(points))
        ids = np.flatnonzero(inside)
        x, y = uv[ids].T
        v[ids] = rho[y, x]
        p[ids] = precision[y, x]
        valid = inside & np.isfinite(v) & np.isfinite(p) & (v > 0) & (p > 0)
        return np.where(valid, v, 0), np.where(valid, p, 0), valid

    center, p, valid = sample(xy)
    stencil = np.rint(xy)
    gradient = np.zeros_like(xy)
    H = np.zeros_like(xy)
    unknown = np.zeros_like(xy, dtype=bool)
    for axis in [0, 1]:
        offset = np.eye(2)[axis]
        plus, _, vp = sample(stencil + offset)
        minus, _, vm = sample(stencil - offset)
        both = valid & vp & vm
        right = valid & vp & ~vm
        left = valid & vm & ~vp
        gradient[both, axis] = (plus[both] - minus[both]) * 0.5
        H[both, axis] = plus[both] + minus[both] - 2 * center[both]
        gradient[right, axis] = plus[right] - center[right]
        gradient[left, axis] = center[left] - minus[left]
        unknown[:, axis] = valid & ~(vp | vm)
    diagonal = C.diagonal(axis1=1, axis2=2)
    variance = np.zeros(len(xy))
    bound = np.zeros(len(xy))
    bound[valid] = np.maximum(1 / p[valid], (unknown_relative * center[valid]) ** 2)
    variance += np.sum(unknown * diagonal, axis=1) * bound
    curvature = 0.5 * (
        H[:, 0] ** 2 * C[:, 0, 0] ** 2
        + H[:, 1] ** 2 * C[:, 1, 1] ** 2
        + 2 * H[:, 0] * H[:, 1] * C[:, 0, 1] ** 2
    )
    variance += np.maximum(curvature, 0)
    return gradient, variance, unknown
