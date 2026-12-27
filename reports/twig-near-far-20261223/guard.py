"""Conservative follow-up: hold off until several disjoint windows agree."""

from aggregate import estimate
from depth import ROUTES
from state import estimate as inertial
import numpy as np


def causal(v, imu, skip=0, width=25):
    out = np.zeros(len(v))
    assert len(imu) == len(v)
    b = imu[skip:]
    proxy = inertial((b, b, b), "inertial", size=width)[0]
    prev = []
    for j in range(skip + width, len(v) + 1, width):
        r = estimate(v[j - width : j])[3]
        if np.isfinite(r):
            prev.append(r)
        if len(prev) < 3:
            continue
        mu = np.median(prev)
        deviation = max(0.15, 1.4826 * np.median(abs(np.array(prev) - mu)))
        error = 1.253 * deviation / np.sqrt(len(prev))
        out[j : j + width] = -np.sign(mu) * np.clip(abs(mu) - 2 * error, 0, 0.5)
    agree = np.zeros_like(out)
    agree[skip:] = np.where(out[skip:] * proxy > 0, out[skip:], 0.0)
    return out, agree


if __name__ == "__main__":
    for n in ROUTES:
        z = np.load("votes/" + n + ".npz")
        for case in ("clean", "neg", "pos"):
            code = "ref" if case == "clean" else case
            imu = np.load("logs/" + n + "-" + code + ".npy")
            for skip in [0, 5, 10, 15, 20] if case == "clean" else [0]:
                suffix = ("_" + case if case != "clean" else "") + (
                    str(skip) if skip else ""
                )
                for name, val in zip(["guard", "agree"], causal(z[case], imu, skip)):
                    np.save(
                        "logs/" + n + "-" + name + suffix,
                        val + {"clean": 0.0, "neg": -0.25, "pos": 0.25}[case],
                    )
