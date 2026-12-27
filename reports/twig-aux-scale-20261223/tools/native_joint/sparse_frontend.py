"""Equivalent CPU operations for the pinned detector and tracked depth model."""
import inspect
from types import MethodType

import numpy as np


def heatmap_nms(in_corners, H, W, dist_thresh):
    """Greedy square suppression, preserving the original row-major tie order.

    SuperPoint supplies at most one candidate per pixel. The small boolean
    mask replaces two dense integer images and a scan of all image pixels.
    """
    pts = np.asarray(in_corners)
    if pts.shape[1] < 2:
        return pts.copy(), np.arange(pts.shape[1])
    order = np.argsort(-pts[2])
    x, y = pts[:2, order].astype(np.intp)
    if (x.min() < 0 or y.min() < 0 or x.max() >= W or y.max() >= H
            or not np.array_equal(pts[:2], np.floor(pts[:2]))):
        raise ValueError("Expected integer heatmap samples")
    pad = dist_thresh
    blocked = np.zeros((H+2*pad, W+2*pad), bool)
    extent = 2*pad+1
    kept = []
    for i, (u, v) in enumerate(zip(x.tolist(), y.tolist())):
        if not blocked[v+pad, u+pad]:
            kept.append(i)
            blocked[v:v+extent, u:u+extent] = True
    # Match the order of the reference scan before its final confidence sort.
    pix = y[kept]*W+x[kept]
    indices = order[kept][np.argsort(pix)]
    indices = indices[np.argsort(-pts[2, indices])]
    return pts[:, indices], indices


def gather_depth(frames, xy, covariance, maps, relative):
    """Read centre and four neighbours in the original precision, cast only samples."""
    xy = np.asarray(xy, dtype=float)
    C = np.asarray(covariance, dtype=float)
    if relative <= 0 or not np.isfinite(relative) or C.shape != (len(xy), 2, 2):
        raise ValueError("Invalid depth uncertainty")
    finite = np.isfinite(xy).all(1)
    uv = np.rint(np.where(finite[:, None], xy, 0)).astype(np.int64)
    u = uv[:, 0, None]+np.array([0, 1, 0, -1, 0])
    v = uv[:, 1, None]+np.array([0, 0, 1, 0, -1])
    values = np.zeros((len(uv), 5))
    prec = np.zeros_like(values)
    for f in np.unique(frames):
        depth, confidence = maps(f)
        h, w = depth.shape
        idx = np.flatnonzero(frames == f)
        inside = ((u[idx] >= 0) & (v[idx] >= 0) & (u[idx] < w) & (v[idx] < h))
        inside[:, 0] &= (finite[idx] & (xy[idx, 0] >= 0) & (xy[idx, 0] < w)
                         & (xy[idx, 1] >= 0) & (xy[idx, 1] < h))
        i, j = np.nonzero(inside)
        ids = idx[i]
        pixels = v[ids, j], u[ids, j]
        values[ids, j] = depth[pixels]
        prec[ids, j] = confidence[pixels]
    ok = np.isfinite(values) & np.isfinite(prec) & (values > 0) & (prec > 0)
    values[~ok] = prec[~ok] = 0
    valid = ok[:, 0]
    rho, p = values[:, 0], prec[:, 0]
    plus, minus = values[:, 1:3], values[:, 3:5]
    vp, vm = ok[:, 1:3], ok[:, 3:5]
    slope = np.where(vp, plus, rho[:, None]) - np.where(vm, minus, rho[:, None])
    slope *= np.where(vp & vm, .5, 1.)
    slope[~valid] = 0.
    curvature = np.where(valid[:, None] & vp & vm, plus+minus-2*rho[:, None], 0.)
    unknown = valid[:, None] & ~(vp | vm)
    bound = np.zeros(len(uv))
    bound[valid] = np.maximum(1/p[valid], (relative*rho[valid])**2)
    extra = np.sum(unknown*C.diagonal(axis1=1, axis2=2), axis=1)*bound
    a, b = curvature.T
    extra += np.maximum(.5*(a*a*C[:, 0, 0]**2+b*b*C[:, 1, 1]**2+
                             2*a*b*C[:, 0, 1]**2), 0)
    return rho, p, valid, slope, extra, unknown


def measurements(model):
    """Update only the measurements affected by a new CT3 revision."""
    if model.data_version == model.buffer.version:
        return
    import torch

    depth = model.slam.tracked_depth
    frames = model.jj.detach().cpu().numpy()
    xy = model.targets[0].detach().cpu().numpy()
    covariance = model.o.covariance_px2.detach().cpu().numpy()
    rho, p, valid, g, extra, unknown = gather_depth(
        frames, xy, covariance, depth._map, model.edge_relative)
    data = np.column_stack((rho, np.minimum(p, depth.max_precision), g, extra))
    z = torch.as_tensor(data, device=model.targets.device, dtype=model.targets.dtype)
    model.rho, model.precision, model.gradient, model.extra = z[:, 0], z[:, 1], z[:, 2:4], z[:, 4]
    model.map_unknown_fraction = float(unknown[valid].mean()) if valid.any() else 0.
    model.data_version = model.buffer.version


def install(slam):
    """Patch the two estimator instances only. Leave their source modules intact."""
    detector = inspect.getclosurevars(slam.generate_patches).nonlocals["detector"]
    model = slam.joint_revision_model
    if type(detector).__name__ != "SuperPointFrontend" or type(model).__name__ != "RevisionModel":
        raise ValueError("Unexpected native frontend")
    detector.nms_fast = heatmap_nms
    model._measurements = MethodType(measurements, model)
