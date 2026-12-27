"""Always use the same GT times, sensor lever and rigid frame, no scale fitting."""

import numpy as np
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.score import metrics
from tools.route_map.verify import slides


class Scores:
    def __init__(self, n):
        self.name = n
        self.tr, self.gt, self.lever, self.R, self.b = get_align(n)
        self.ids, self.y = matched(self.gt, self.tr[:, 0])
        self.t = self.tr[self.ids, 0] - self.tr[0, 0]
        self.start = self.tr[int(0.4 * len(self.tr)) - 1, 0] - self.tr[0, 0] + 15

    def __call__(self, tr, details=False):
        assert np.array_equal(tr[:, 0], self.tr[:, 0])
        x = sensor(tr[self.ids, 1:8], self.lever)
        p = np.einsum("ni,ij->nj", x, self.R) + self.b
        stats = metrics(tr, self.gt, self.lever, self.R, self.b)
        stats["common"] = slides(self.name, tr, self.lever)
        for dt in (5, 10, 20):
            j = np.searchsorted(self.t, self.t + dt)
            h = np.minimum(j, len(j) - 1)
            truth = self.y[h] - self.y
            pred = p[h] - p
            take = (
                (self.t >= self.start)
                & (j < len(j))
                & (self.t[h] - self.t < dt + 1.0)
                & (np.linalg.norm(truth, axis=1) >= 1.0)
            )
            a = truth[take]
            b = pred[take]
            angle = np.rad2deg(
                np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1))
            )
            angular = np.where(np.linalg.norm(b, axis=1) > 1.0e-6, angle, 180)
            if not len(a):
                continue
            e = np.linalg.norm(a - b, axis=1)
            stats.update(
                {
                    f"direction{dt}": rmse(angular),
                    f"rpe{dt}": rmse(e),
                    f"count{dt}": len(a),
                    f"median{dt}": np.median(angular),
                    f"p95dir{dt}": np.percentile(angular, 95),
                }
            )
        stats["last"] = np.linalg.norm(p[-1] - self.y[-1])
        if details:
            return stats, p, self.y, self.t
        return stats
