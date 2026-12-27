"""Causal latest observations and dispersion of correlated tracker revisions.

Revision spread is a nominal inconsistency signal, not calibrated uncertainty.
It is not divided by the number of predictions of the same physical pixel.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CanonicalObservations:
    indices: np.ndarray
    covariance_px2: np.ndarray
    revision_count: np.ndarray
    valid_revision_count: np.ndarray
    total_rows: int

    @property
    def unique_rows(self):
        return len(self.indices)


def canonical_observations(
    source,
    target,
    point,
    coordinates,
    raw_weights,
    prediction,
    *,
    available_prediction,
    sigma_floor_px=1.0,
):
    """Keep newest available revision, including a newest invisible result.

    Weights must precede the pose-based reprojection gate. Buffer removals must
    preserve their alignment with point/frame IDs. Newest wins by availability
    ID then input row, never by highest weight or smallest pose residual.
    """
    arrays = [np.asarray(x) for x in (source, target, point, prediction)]
    source, target, point, prediction = arrays
    xy = np.asarray(coordinates, dtype=float)
    weight = np.asarray(raw_weights, dtype=float)
    n = len(point)
    if (
        any(x.shape != (n,) or not np.issubdtype(x.dtype, np.integer) for x in arrays)
        or xy.shape != (n, 2)
        or weight.shape != (n, 2)
        or not np.isfinite(xy).all()
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or any((x < 0).any() for x in arrays)
        or not np.isfinite(sigma_floor_px)
        or sigma_floor_px <= 0
        or not isinstance(available_prediction, (int, np.integer))
        or available_prediction < 0
    ):
        raise ValueError(
            "Aligned finite observations, integer IDs and positive pixel floor required"
        )
    if n and (
        (prediction > available_prediction).any()
        or (target > prediction).any()
        or (source > prediction).any()
    ):
        raise ValueError("Observation from unavailable prediction")
    if not n:
        return CanonicalObservations(
            np.empty(0, dtype=np.int64),
            np.empty((0, 2, 2)),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            0,
        )
    _, point_group = np.unique(point, return_inverse=True)
    lo = np.full(point_group.max() + 1, np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.zeros_like(lo)
    np.minimum.at(lo, point_group, source)
    np.maximum.at(hi, point_group, source)
    if (lo != hi).any():
        raise ValueError("Point ID changed source anchor")
    _, group = np.unique(np.column_stack((point, target)), axis=0, return_inverse=True)
    groups = int(group.max()) + 1
    latest = np.full(groups, -1, dtype=np.int64)
    for i in np.lexsort((np.arange(n), prediction)):
        g = group[i]
        if latest[g] >= 0 and source[latest[g]] != source[i]:
            raise ValueError("Point ID changed source anchor")
        latest[g] = i
    valid = (weight > 0).all(axis=1)
    count = np.bincount(group, minlength=groups)
    vc = np.bincount(group[valid], minlength=groups)
    means = np.zeros((groups, 2))
    np.add.at(means, group[valid], xy[valid])
    means /= np.maximum(vc, 1)[:, None]
    centered = xy - means[group]
    cov = np.zeros((groups, 2, 2))
    np.add.at(
        cov, group[valid], np.einsum("ni,nj->nij", centered[valid], centered[valid])
    )
    cov /= np.maximum(vc - 1, 1)[:, None, None]
    cov += np.eye(2)[None] * float(sigma_floor_px) ** 2
    order = np.argsort(latest)
    return CanonicalObservations(latest[order], cov[order], count[order], vc[order], n)


class RawRevisionWeights:
    """Reference lifecycle for raw weights before the mutable pose hard gate."""

    def __init__(self):
        self.weights = np.empty((0, 2))
        self.prediction = np.empty(0, dtype=np.int64)

    def append(self, weights, prediction):
        w = np.asarray(weights, dtype=float)
        if w.ndim != 2 or w.shape[1] != 2 or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Finite nonnegative two-coordinate raw weights required")
        if not isinstance(prediction, (int, np.integer)) or prediction < 0:
            raise ValueError("Nonnegative prediction ID required")
        self.weights = np.concatenate((self.weights, w.copy()))
        self.prediction = np.r_[
            self.prediction, np.full(len(w), prediction, dtype=np.int64)
        ]

    def remove(self, mask):
        m = np.asarray(mask)
        if m.dtype != bool or m.shape != (len(self.weights),):
            raise ValueError("Removal mask must align with factor buffer")
        self.weights = self.weights[~m]
        self.prediction = self.prediction[~m]
