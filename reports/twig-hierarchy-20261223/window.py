"""Ablate TWIG's empirical quadratic mapping from gain sigma to the IMU window."""

import numpy as np
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from tools.native_joint import velocity_window as vw
import experiment as ex
from collect import ROUTES


def task(n):
    stats = []
    outputs = []
    orig = ex.joint_packet.JointStepper.step
    base = vw._prior

    def step(self, packet, gyro, rows):
        p, info = orig(self, packet, gyro, rows)
        if self.covariance is not None:
            sigma = np.sqrt(self.covariance[9, 9]) / max(0.3, info[1])
            d = np.linalg.norm(np.diff(packet[:, 1:4], axis=0), axis=1).sum() * info[1]
            cache.append(
                [*packet[:, 0], d, sigma, np.sqrt(base(self.covariance, info[1])[3, 3])]
            )
        return p, info

    def direct(cov, gain):
        C = base(cov, gain)
        if cov is None:
            return C
        sd = np.clip(np.sqrt(cov[9, 9]) / max(0.3, gain), 0.0075, 0.12)
        scale = np.r_[1.0, 1.0, 1.0, sd / np.sqrt(C[3, 3])]
        return C * np.outer(scale, scale)

    for mode in ("centre", "both", "pair_cross"):
        cache = []
        with (
            patch.object(ex.joint_packet.JointStepper, "step", step),
            patch.object(vw, "_prior", direct),
        ):
            r = ex.task((n, [mode], "direct-" + mode))[0]
        r["model"] = "direct_" + mode
        outputs.append(r)
        a = np.array(cache)
        g = np.load("data/" + n + ".npz")["gt"]
        a = a[(a[:, 0] >= g[0, 0]) & (a[:, 2] <= g[-1, 0])]
        p = np.stack([np.interp(a[:, :3], g[:, 0], v) for v in g[:, 1:4].T], axis=-1)
        ref = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
        good = (ref > 0.5) & (a[:, 3] > 0.1)
        error = a[good, 3] / ref[good] - 1
        stats.append(
            dict(
                route=n,
                model=mode,
                packets=len(a),
                moving=good.sum(),
                med_gain_sd=np.median(a[:, 4]),
                med_window_sd=np.median(a[:, 5]),
                at_cap=(a[:, 5] >= 0.11999).mean(),
                med_abs=np.median(abs(error)),
                p90_abs=np.percentile(abs(error), 90),
            )
        )
    return stats, outputs


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        a, b = zip(*pool.map(task, ROUTES[:4]))
    ex.save("scale", sum(a, []))
    ex.save("direct", sum(b, []))
