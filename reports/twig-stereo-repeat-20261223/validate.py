"""Specificity controls. KLT Tree Tunnel has identical packet and camera data."""

import numpy as np
from experiment import task, save
from concurrent.futures import ProcessPoolExecutor

if __name__ == "__main__":
    a = np.load("data/klt-m3ed.npz")
    b = np.load("data/m3ed.npz")
    for k in ("K", "T", "stamps", "rates", "obs"):
        np.testing.assert_array_equal(a[k], b[k][: len(a[k])])
    np.testing.assert_array_equal(a["cut"], b["cuts"][1 : len(a["cut"]) + 1])
    np.testing.assert_array_equal(a["init"][:, 0], b["main_native"][:, 0])
    np.save("offsets/klt-m3ed-past", np.load("offsets/m3ed-past.npy")[: len(a["obs"])])
    modes = ["pair_cross_neutral_past_point_perm" + str(i) for i in [3, 11, 29, 53, 71]]
    runs = [
        (
            "klt-m3ed",
            ["pair_cross_neutral_past_point", "pair_cross_risk_past_point"],
            "check",
        ),
        ("m3ed", modes[:3], "shuffle1"),
        ("m3ed", modes[3:], "shuffle2"),
    ]
    with ProcessPoolExecutor(3) as pool:
        save("validate", sum(pool.map(task, runs), []))
