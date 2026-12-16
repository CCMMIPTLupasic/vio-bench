"""Experimental single-graph TWIG factors. No change to the Balanced preset."""

import math

import torch

from .conditional_step import reliability


def normalized_factors(xy, pair, slot, capacity, mass, *, sigma=40.0, amplitude=0.78):
    """Discount coincident tracks, then restore each frame pair's total mass.

    Input rows are unique (frame pair, local track index). Each xy is a
    source pixel in rectified image coordinates. Mass is the visible motion
    membership before robustification, not a posterior inlier probability.
    """
    if not (math.isfinite(sigma) and sigma > 0 and 0 <= amplitude <= 1):
        raise ValueError("Invalid kernel")
    size = len(mass)
    if (
        capacity < 1
        or xy.shape != (size, 2)
        or any(t.shape != (size,) for t in (mass, pair, slot))
    ):
        raise ValueError("Expected xy[N,2] and three vectors with N rows")
    if slot.dtype not in (torch.int32, torch.int64) or pair.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError("Integer frame pairs and track slots required")
    if mass.dtype != xy.dtype or mass.dtype not in (torch.float32, torch.float64):
        raise TypeError("Use the same float32 or float64 dtype for pixels and mass")
    if not size:
        return mass.clone()
    pairs, index = torch.unique(pair, sorted=True, return_inverse=True)
    valid = (
        (slot >= 0)
        & (slot < capacity)
        & (mass >= 0)
        & torch.isfinite(mass)
        & torch.isfinite(xy).all(-1)
    )
    if not valid.all() or torch.unique(index * capacity + slot).numel() != size:
        raise ValueError("Invalid mass, pixel, repeated track or out-of-range slot")
    shape = (len(pairs), capacity)
    pos = xy.new_zeros((*shape, 2))
    pos[index, slot] = xy
    weights = mass.new_zeros(shape)
    weights[index, slot] = mass
    dist = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    kernel = amplitude * torch.exp(-0.5 * (dist / sigma).square())
    neighbors = (kernel @ weights[:, :, None])[:, :, 0] - amplitude * weights
    scale = 1.0 / (1.0 + neighbors.clamp_min(0))
    total = weights.sum(1, keepdim=True)
    mean = (weights * scale).sum(1, keepdim=True) / torch.where(total > 0, total, 1.0)
    factors = scale / torch.where(mean > 0, mean, 1.0)
    return torch.where(mass > 0, factors[index, slot], 1.0)


def triggered(source, target, visible, mass, q):
    """At least 10% of newest active rows have trust strictly below 0.85."""
    if not target.numel():
        return False
    use = (source < target) & (target == target.max()) & visible & (mass > 0)
    total, bad = torch.stack([use.sum(), (use & (q < 0.85)).sum()]).tolist()
    return total > 0 and bad * 10 >= total


def factors(model, *, guarded):
    if model.membership is None:
        raise ValueError("Enable packet_motion for the spatial experiment")
    visible = (model.raw > 0).all(-1)
    if guarded:
        ids, inv = torch.unique(model.kk, sorted=True, return_inverse=True)
        q = reliability(model, model.o.covariance_px2, ids, inv)
        if not triggered(model.ii, model.jj, visible, model.membership, q):
            return torch.ones_like(model.membership), False
    slam = model.slam
    mid = slam.P // 2
    src = slam.patches_.view(-1, 3, slam.P, slam.P)[model.kk, :2, mid, mid]
    pair = model.ii.long() * slam.N + model.jj.long()
    mass = model.membership * (visible & (model.ii != model.jj))
    return normalized_factors(src, pair, model.kk % slam.M, slam.M, mass), True


def attach_spatial(model, *, guarded=True):
    """Attach once to a RevisionModel. Return a callable restoring select.

    RevisionModel.select rebuilds memberships from the buffer. Freeze the
    multiplier during repeated BA steps on the same canonical observations.
    """
    original = model.select
    if getattr(original, "spatial", False):
        raise ValueError("Spatial factors already installed")
    previous = None
    scale = None
    stats = {"updates": 0, "active": 0, "guarded": guarded}
    model.summary["spatial"] = stats

    def select(*args, **kwargs):
        nonlocal previous, scale
        answer = original(*args, **kwargs)
        if scale is None or previous != model.buffer.version:
            scale, active = factors(model, guarded=guarded)
            previous = model.buffer.version
            stats["updates"] += 1
            stats["active"] += int(active)
        model.membership = model.membership * scale
        return answer

    select.spatial = True
    model.select = select

    def restore():
        if model.select is not select:
            raise RuntimeError("The current select hook has changed")
        model.select = original

    return restore
