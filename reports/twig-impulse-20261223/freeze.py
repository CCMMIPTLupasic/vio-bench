"""One-time IMU export. The archive already includes these inputs."""

import numpy as np
from pathlib import Path
from pipeline import NAMES

for n in NAMES:
    z = np.load("../twig-tracker-roles-20261223/data/" + n + ".npz")
    ts = z["live"][:, 0]
    if n != "m3ed":
        ts = (
            np.loadtxt(
                Path("../vio-joint-development-20261211/diagnostic")
                / n
                / "metadata/data.csv",
                delimiter=",",
                usecols=0,
            )
            * 1e-9
        )
    start = int(z["keys"][0])
    s = z["stamps"]
    sl = slice(s.searchsorted(ts[start], side="right") - 1, s.searchsorted(ts[-1]))
    np.testing.assert_array_equal(np.diff(ts), np.load("inputs/" + n + ".npz")["dt"])
    np.savez_compressed(
        "inputs/" + n + "_imu.npz",
        ts=ts,
        start=start,
        T=z["T"],
        lever=z["lever"],
        **{k: z[k][sl] for k in ["stamps", "rates", "acc"]},
    )
