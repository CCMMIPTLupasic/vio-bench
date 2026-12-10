"""Finite image-supported coordinate block and causal image-offset prior."""
import numpy as np
from coordinate_image import Config


def huber_cost(residual, threshold):
    a = np.abs(residual)
    return np.where(a <= threshold, .5*a*a, threshold*(a-.5*threshold))


def select_candidate(evidence, projection, weights, config=Config(), *, depth=None,
                     predicted_rho=None, depth_multiplier=1., prior=None,max_visual_error=None):
    raw = evidence.raw
    unchanged = dict(xy=raw.copy(), delta=np.zeros(2), accepted=False, reason=evidence.reason,
                     depth_used=False, cost_visual=0., cost_image=0., cost_prior=0.,
                     cost_history=0., cost_depth=0.)
    if not evidence.usable:
        return unchanged
    p = np.asarray(projection, float); w = np.asarray(weights, float)
    q = np.asarray(evidence.candidates, float)
    costs = np.asarray(evidence.costs, float)
    if (p.shape != (2,) or w.shape != (2,) or not np.isfinite(p).all()
            or not np.isfinite(w).all() or np.any(w < 0)):
        raise ValueError('Finite projection and nonnegative diagonal IRLS weights required')
    if (q.ndim != 2 or q.shape[1] != 2 or not len(q) or costs.shape != (len(q),)
            or not np.isfinite(q).all() or not np.isfinite(costs).all()
            or np.any(costs < -1e-6)
            or np.any(np.linalg.norm(q-raw, axis=1) > config.search_radius+1e-5)
            or np.any(np.linalg.norm(q-evidence.image_xy, axis=1) > config.image_basin_radius+1e-5)):
        raise ValueError('Malformed or unbounded image evidence')
    if not np.isfinite(depth_multiplier) or not 0 <= depth_multiplier <= 1:
        raise ValueError('Depth multiplier must be in [0,1]')
    delta = q-raw
    visual = .5*np.sum(w*(q-p)**2, axis=1)
    photo = config.photo_weight*np.maximum(costs, 0.)
    regularizer = .5*config.correction_precision*np.sum(delta**2, axis=1)
    temporal = np.zeros(len(q))
    if prior is not None and config.history_precision:
        prior = np.asarray(prior, float)
        if prior.shape != (2,) or not np.isfinite(prior).all():
            raise ValueError('Finite image-only temporal prior required')
        temporal = .5*config.history_precision*np.sum((delta-prior)**2, axis=1)
    depth_cost = np.zeros(len(q)); allowed = np.ones(len(q), bool); use_depth = False
    if max_visual_error is not None:
        allowed &= np.linalg.norm(q-p,axis=1)<max_visual_error
    if depth is not None and depth_multiplier > 0 and predicted_rho is not None:
        if not np.isfinite(predicted_rho) or predicted_rho <= 0:
            raise ValueError('Positive projected inverse depth required')
        rho = np.asarray(depth['rho'], float); precision = np.asarray(depth['precision'], float)
        valid = np.asarray(depth['valid'], bool).copy()
        if any(a.shape != (len(q),) for a in (rho, precision, valid)):
            raise ValueError('Candidate depth shape mismatch')
        valid &= np.isfinite(rho)&np.isfinite(precision)&(rho > 0)&(precision > 0)
        image_index = int(np.argmin(np.sum((q-evidence.image_xy)**2, axis=1)))
        # The image-only support decides whether this observation has a depth
        # factor. Geometry cannot gain by choosing a hole or inventing one.
        allowed &= valid == valid[image_index]
        use_depth = bool(valid[image_index])
        if use_depth:
            normalized = (rho[valid]-predicted_rho)*np.sqrt(precision[valid])
            depth_cost[valid] = depth_multiplier*huber_cost(normalized, config.depth_huber_sigma)
    total = visual+photo+regularizer+temporal+depth_cost
    total[~allowed] = np.inf
    chosen = int(np.argmin(total))
    if not np.isfinite(total[chosen]):
        return dict(unchanged, reason='no_consistent_candidate')
    return dict(xy=q[chosen].copy(), delta=delta[chosen].copy(), accepted=True,
                reason='image_supported_coordinate_block', depth_used=use_depth,
                cost_visual=float(visual[chosen]), cost_image=float(photo[chosen]),
                cost_prior=float(regularizer[chosen]), cost_history=float(temporal[chosen]),
                cost_depth=float(depth_cost[chosen]))


class ImageHistory:
    """First image-supported offsets only; predictions never consume geometry."""
    def __init__(self, config=Config()):
        self.config = config
        self.records = {}
        self.latest = -1

    def observe(self, point, target, delta, *, recorded_at):
        if any(type(x) not in (int, np.int32, np.int64) or x < 0 for x in (point, target, recorded_at)) or recorded_at < target:
            raise ValueError('Past integer observation identity required')
        delta = np.asarray(delta, float)
        if delta.shape != (2,) or not np.isfinite(delta).all():
            raise ValueError('Finite image offset required')
        bucket = self.records.setdefault(int(point), {})
        bucket.setdefault(int(target), (delta.copy(), int(recorded_at)))
        self.latest = max(self.latest, int(recorded_at))
        oldest = self.latest-self.config.history_frames
        for pid in list(self.records):
            self.records[pid] = {t: v for t, v in self.records[pid].items() if t >= oldest}
            if not self.records[pid]:
                del self.records[pid]

    def predict(self, point, target, *, recorded_at):
        rows = [(t, value[0]) for t, value in self.records.get(int(point), {}).items()
                if t < target and value[1] <= recorded_at]
        rows.sort(key=lambda x: x[0])
        rows = rows[-self.config.history_samples:]
        if len(rows) < self.config.history_min_samples:
            return None
        return np.mean([x[1] for x in rows], axis=0)
