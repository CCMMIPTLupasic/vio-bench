"""Optional camera-motion hypotheses for the shared gain in TWIG Observer."""

import numpy as np
from .short_scale import measure


class GainMixture:
    """One robust likelihood per pair, irrespective of how many modes it has.

    Targets may be camera-centre lengths (N x 1) or vectors (N x 3) in the
    earlier camera. The auxiliary term holds the orientation of the camera fixed.
    """

    def __init__(self, targets, inv_sd, prior):
        self.targets = np.asarray(targets)
        self.inv_sd = np.asarray(inv_sd)
        self.prior = np.asarray(prior) / np.sum(prior)

    def linearize(self, step, lever, gain):
        delta = gain * step + lever
        if self.targets.shape[1] == 1:
            length = np.linalg.norm(delta)
            deriv = np.array([step @ delta / max(1.0e-10, length)])
            residual = length - self.targets
        else:
            deriv = step
            residual = delta - self.targets
        weight = self._weights(residual)
        return float(weight.sum() * (deriv @ deriv)), float(weight @ (residual @ deriv))

    def linearize_steps(self, delta, jac):
        """IRLS information and gradient w.r.t. gain and step corrections."""
        if self.targets.shape[1] == 1:
            length = np.linalg.norm(delta)
            jac = (delta[None, :] @ jac) / max(1.0e-10, length)
            residual = length - self.targets
        else:
            residual = delta - self.targets
        weight = self._weights(residual)
        return weight.sum() * (jac.T @ jac), weight @ (residual @ jac)

    def _weights(self, residual):
        precision = self.inv_sd**2
        scale = 1.0 + 0.25 * precision * np.sum(residual**2, axis=1)
        # Relative posterior mass of each Student component. The component
        # precision is a scale, not a second vote from every overlapping fit.
        mass = self.prior * self.inv_sd ** self.targets.shape[1] / scale**2
        return (mass / mass.sum()) * precision / scale


def lengths(rows, K, fb, R, layers):
    fits = [measure(rows, K, fb, R, True)]
    priors = [1.0]
    if layers and len(rows) >= 16:
        near = rows[:, 6] > np.median(rows[:, 6])
        for group in (near, ~near):
            fits.append(measure(rows[group], K, fb, R, True))
            priors.append(0.5)
    valid = np.array(fits)[:, 1] > 0
    if not valid.any():
        return None
    d, w = np.array(fits)[valid].T
    return GainMixture(d[:, None], w, np.array(priors)[valid])


class ObserverMotion:
    """Collect two camera increments per Observer update, with no added lag."""

    def __init__(self, mode, K, T, fb):
        if mode not in ("length", "layers", "depth", "depth-mean"):
            raise ValueError("Unknown Observer motion mode")
        if not np.isfinite(fb) or fb <= 0:
            raise ValueError("Expected positive stereo focal length times baseline")
        self.mode, self.K, self.Rbc, self.fb = mode, K, T[:3, :3], fb
        self.filter = None
        if mode.startswith("depth"):
            from .depth_motion import DepthMotion

            self.filter = DepthMotion(lag=0)
        self.prev_cam = self.prev_cloud = None
        self.edges = []
        self.pairs = self.usable = 0

    def _bank(self, image, rho, R):
        from .depth_motion import cloud, candidates

        if rho is None or image is None or rho.shape != image.shape:
            raise ValueError("Expected registered grayscale image and inverse depth")
        cur = cloud(image, rho[::3, ::3], self.K)
        prev, self.prev_cloud = self.prev_cloud, cur
        return None if prev is None else candidates(prev, cur, R)

    def frame(self, raw, image, rho):
        cam = raw.as_matrix() @ self.Rbc
        R = None if self.prev_cam is None else self.prev_cam.T @ cam
        bank = None if self.filter is None else self._bank(image, rho, R)
        if R is not None:
            self.edges.append((R, bank))
        self.prev_cam = cam

    def packet(self, times, points):
        if len(self.edges) != 2:
            raise ValueError("Expected two consecutive camera increments")
        edges, self.edges = self.edges, []
        factors = []
        for i, (R, bank) in enumerate(edges):
            if points is None:
                rows = np.empty((0, 7))
            else:
                rows = points[np.minimum(points[:, 0], points[:, 1]) == i].copy()
                rows[:, :2] -= i
            if self.filter is None:
                factor = lengths(rows, self.K, self.fb, R, self.mode == "layers")
            else:
                # The KLT length guides mode probabilities only. No second
                # length residual is added for the same data in depth mode.
                length = measure(rows, self.K, self.fb, R, True)
                _, result = self.filter.push(times[i], times[i + 1], R, bank, length)
                factor = None
                support = bank[:, 3].max()
                if support > 0:
                    modes, w = self.filter.last_mixture
                    if self.mode == "depth-mean":
                        modes, w = result[None, :3], np.ones(1)
                    inv_sd = support / (support + 4.0) / 0.022
                    factor = GainMixture(modes, np.full(len(w), inv_sd), w)
            factors.append(factor)
            self.pairs += 1
            self.usable += int(factor is not None)
        return factors if any(factors) else None
