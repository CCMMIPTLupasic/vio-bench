"""Linearized joint source/target RGB-D residual for a single camera transition."""

import numpy as np


def observations(pair, transformed, K):
    z = transformed[:, 2]
    xy = transformed[:, :2] / z[:, None] * np.diag(K)[:2] + K[:2, 2]
    metric = pair.target_precision > 0
    return np.column_stack(
        (xy - pair.target, np.where(metric, 1 / z - pair.target_rho, 0.0))
    )


def linearization(pair, T, K, metric_points, skew_vectors):
    """Propagate both measured pixels and inverse depths at the current pose."""
    X = metric_points(pair, K)
    rotated = np.einsum("ij,nj->ni", T[:3, :3], X)
    Y = rotated + T[:3, 3]
    z = Y[:, 2]
    if np.any(z <= 0.01):
        raise ValueError("Metric anchor behind camera")
    f = np.diag(K)[:2]
    output_J = np.zeros((len(z), 3, 3))
    output_J[:, 0, 0] = f[0] / z
    output_J[:, 1, 1] = f[1] / z
    output_J[:, :2, 2] = -f * Y[:, :2] / z[:, None] ** 2
    metric = pair.target_precision > 0
    output_J[:, 2, 2] = np.where(metric, -1 / z**2, 0.0)
    J = np.concatenate(
        (output_J, -np.einsum("nij,njk->nik", output_J, skew_vectors(Y))), axis=2
    )
    # The source depth was sampled at a measured source pixel. Its change
    # along the inverse-depth gradient contributes to the same pixel error.
    depth_J = -np.einsum("nij,nj->ni", output_J, rotated) / pair.rho[:, None]
    source_J = (
        np.einsum("nij,jk->nik", output_J, T[:3, :2]) / pair.rho[:, None, None] / f
    )
    source_J += depth_J[:, :, None] * pair.source_gradient[:, None, :]
    covariance = np.einsum("nik,njk->nij", source_J, source_J)
    covariance += (
        np.einsum("ni,nj->nij", depth_J, depth_J)
        * (1 / pair.precision + pair.source_extra)[:, None, None]
    )
    # Target pixel and target inverse-depth errors share the local gradient.
    target_J = np.zeros((len(z), 3, 2))
    target_J[:, :2, :] = np.eye(2)
    target_J[:, 2, :] = np.where(metric[:, None], pair.target_gradient, 0.0)
    covariance += np.einsum("nik,njk->nij", target_J, target_J)
    covariance[:, 2, 2] += np.where(
        metric,
        1 / np.where(metric, pair.target_precision, 1.0) + pair.target_extra,
        1.0,
    )
    L = np.linalg.cholesky(covariance)
    r = observations(pair, Y, K)
    return np.linalg.solve(L, r[:, :, None])[:, :, 0], np.linalg.solve(L, J), L
