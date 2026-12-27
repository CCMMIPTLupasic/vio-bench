"""Native factor-buffer integration for causal, unique tracker observations."""

from dataclasses import dataclass
import math
from numbers import Integral, Real
import torch


@dataclass(frozen=True)
class TensorObservations:
    indices: torch.Tensor
    covariance_px2: torch.Tensor
    revision_count: torch.Tensor
    valid_revision_count: torch.Tensor


def canonical_observations_torch(
    source,
    target,
    point,
    xy,
    raw_weights,
    prediction,
    *,
    available_prediction,
    sigma_floor_px=1.0,
):
    n = point.numel()
    if (
        any(
            x.shape != (n,) or x.dtype != torch.int64
            for x in [source, target, point, prediction]
        )
        or xy.shape != (n, 2)
        or raw_weights.shape != (n, 2)
        or not isinstance(sigma_floor_px, Real)
        or not math.isfinite(sigma_floor_px)
        or sigma_floor_px <= 0
        or not isinstance(available_prediction, Integral)
        or available_prediction < 0
    ):
        raise ValueError("Aligned int64 IDs and two-coordinate observations required")
    # Half precision can overflow even for many identical image coordinates.
    # Keep native float32 fast; preserve float64 and use it for integer inputs.
    if xy.dtype == torch.bool or xy.is_complex():
        raise ValueError("Real image coordinates required")
    dtype = (
        torch.float64
        if xy.dtype == torch.float64 or not xy.is_floating_point()
        else torch.float32
    )
    xy = xy.to(dtype=dtype)
    if (
        not bool(torch.isfinite(xy).all() and torch.isfinite(raw_weights).all())
        or bool((raw_weights < 0).any())
        or any(bool((x < 0).any()) for x in [source, target, point, prediction])
        or bool((prediction > available_prediction).any())
        or bool((source > prediction).any())
        or bool((target > prediction).any())
    ):
        raise ValueError("Nonfinite, negative or unavailable observation")
    if not n:
        ids = point.clone()
        return TensorObservations(ids, xy.new_empty((0, 2, 2)), ids, ids)
    _, pg = torch.unique(point, sorted=True, return_inverse=True)
    size = int(pg.max()) + 1
    lo = torch.full(
        (size,), torch.iinfo(torch.int64).max, device=point.device, dtype=torch.int64
    )
    hi = torch.zeros_like(lo)
    lo.scatter_reduce_(0, pg, source, reduce="amin", include_self=True)
    hi.scatter_reduce_(0, pg, source, reduce="amax", include_self=True)
    if bool((lo != hi).any()):
        raise ValueError("Point ID changed source anchor")
    _, group = torch.unique(
        torch.stack((point, target), dim=1), dim=0, sorted=True, return_inverse=True
    )
    size = int(group.max()) + 1
    newest = torch.full((size,), -1, device=point.device, dtype=torch.int64)
    newest.scatter_reduce_(0, group, prediction, reduce="amax", include_self=True)
    order = torch.arange(n, device=point.device)
    candidate = torch.where(
        prediction == newest[group], order, torch.full_like(order, -1)
    )
    latest = torch.full_like(newest, -1)
    latest.scatter_reduce_(0, group, candidate, reduce="amax", include_self=True)
    count = torch.bincount(group, minlength=size)
    valid = (raw_weights > 0).all(dim=1)
    vc = torch.bincount(group[valid], minlength=size)
    mean = xy.new_zeros((size, 2))
    mean.index_add_(0, group[valid], xy[valid])
    mean = mean / vc.clamp_min(1)[:, None]
    centered = xy[valid] - mean[group[valid]]
    cov = xy.new_zeros((size, 2, 2))
    cov.index_add_(0, group[valid], centered[:, :, None] * centered[:, None, :])
    cov = cov / (vc - 1).clamp_min(1)[:, None, None]
    cov = cov + torch.eye(2, device=xy.device, dtype=xy.dtype)[None] * sigma_floor_px**2
    sort = torch.argsort(latest)
    return TensorObservations(latest[sort], cov[sort], count[sort], vc[sort])


class RevisionBuffer:
    def __init__(self, slam, *, sigma_floor_px=1.0, measure_packet=None):
        self.slam = slam
        self.sigma_floor_px = float(sigma_floor_px)
        self.raw_weights = slam.weights.new_empty((0, 2))
        self.measure_packet = measure_packet
        self.motion = None if measure_packet is None else slam.weights.new_empty(0)
        self.motion_stats = dict(
            packets=0, splits=0, sampled_anchors=0, attenuated_rows=0
        )
        self.prediction = torch.empty(0, dtype=torch.int64, device=slam.weights.device)
        self.version = 0
        self.cached_version = -1
        self.cached = None
        self.summary = {}

    def appended(self, start, prediction):
        if start != len(self.raw_weights):
            raise ValueError("Raw measurement buffer lost alignment before prediction")
        added = self.slam.weights[0, start:].detach().clone()
        if self.motion is not None:
            values, split, anchors = self.measure_packet(self.slam, start)
            if len(values) != len(added) or len(self.motion) != start:
                raise ValueError("Motion memberships lost tracker-row alignment")
            self.motion = torch.cat((self.motion, added.new_tensor(values)))
            self.motion_stats["packets"] += 1
            self.motion_stats["splits"] += int(split)
            self.motion_stats["sampled_anchors"] += anchors
            self.motion_stats["attenuated_rows"] += int((values < 0.5).sum())
        self.raw_weights = torch.cat((self.raw_weights, added))
        self.prediction = torch.cat(
            (
                self.prediction,
                torch.full(
                    (len(added),),
                    int(prediction),
                    dtype=torch.int64,
                    device=added.device,
                ),
            )
        )
        self.version += 1

    def removing(self, mask):
        if mask.dtype != torch.bool or mask.shape != (len(self.raw_weights),):
            raise ValueError("Factor removal lost raw measurement alignment")
        if self.motion is not None:
            self.motion = self.motion[~mask]
        self.raw_weights = self.raw_weights[~mask]
        self.prediction = self.prediction[~mask]
        self.version += 1

    def canonical(self):
        s = self.slam
        if len(self.raw_weights) != s.targets.shape[1] or len(self.raw_weights) != len(
            s.kk
        ):
            raise ValueError("Native factor/measurement buffers differ")
        if self.cached_version != self.version:
            self.cached = canonical_observations_torch(
                s.ii,
                s.jj,
                s.kk,
                s.targets[0],
                self.raw_weights,
                self.prediction,
                available_prediction=int(s.n),
                sigma_floor_px=self.sigma_floor_px,
            )
            self.cached_version = self.version
            o = self.cached
            C = o.covariance_px2
            mid = 0.5 * (C[:, 0, 0] + C[:, 1, 1])
            radius = torch.sqrt(
                0.25 * (C[:, 0, 0] - C[:, 1, 1]).square() + C[:, 0, 1].square()
            )
            sigma = (
                torch.stack((mid - radius, mid + radius), dim=-1).clamp_min(0).sqrt()
            )
            self.summary = dict(
                schema="causal-latest-tracker-revision-v1",
                input_rows=len(self.raw_weights),
                unique_rows=len(o.indices),
                repeated_rows_removed=len(self.raw_weights) - len(o.indices),
                multi_revision_observations=int((o.revision_count > 1).sum()),
                nominal_sigma_floor_px=self.sigma_floor_px,
                dispersion_is_calibrated=False,
                median_sigma_px=float(sigma.median()) if sigma.numel() else None,
                available_prediction=int(s.n),
            )
        self.summary["available_prediction"] = int(s.n)
        return self.cached


def install_revision_buffer(slam, *, sigma_floor_px=1.0, measure_packet=None):
    """Capture data-only weights before native map filtering; follow row removal."""
    if hasattr(slam, "revision_buffer"):
        raise ValueError("Revision buffer is already installed")
    if slam.targets.shape[1] or slam.weights.shape[1]:
        raise ValueError("Install before the first tracker prediction")
    buffer = RevisionBuffer(
        slam, sigma_floor_px=sigma_floor_px, measure_packet=measure_packet
    )
    predict = slam.predict_target
    remove = slam.remove_factors

    def predicted(*args, **kwargs):
        start = slam.targets.shape[1]
        result = predict(*args, **kwargs)
        buffer.appended(start, int(slam.frontend_prediction_frame))
        return result

    def removed(mask, *args, **kwargs):
        buffer.removing(mask)
        return remove(mask, *args, **kwargs)

    slam.predict_target = predicted
    slam.remove_factors = removed
    slam.revision_buffer = buffer
    return buffer
