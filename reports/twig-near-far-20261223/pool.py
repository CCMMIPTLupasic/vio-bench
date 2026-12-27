import numpy as np
from guard import causal
from depth import ROUTES


def pool(v, imu, width=25):
    parts = [causal(v, imu, skip, width) for skip in range(0, width, width // 5)]
    return np.median(np.array(parts), axis=0)


if __name__ == "__main__":
    for n in ROUTES:
        z = np.load("votes/" + n + ".npz")
        for case, mode, delta in [
            ("clean", "ref", 0.0),
            ("neg", "neg", -0.25),
            ("pos", "pos", 0.25),
        ]:
            imu = np.load("logs/" + n + "-" + mode + ".npy")
            guard, merged = pool(z[case], imu)
            suffix = "" if mode == "ref" else "_" + mode
            np.save("logs/" + n + "-pool" + suffix, merged + delta)
            if not suffix:
                for width in (20, 30):
                    np.save(
                        "logs/" + n + "-pool" + str(width), pool(z[case], imu, width)[1]
                    )
                np.save("logs/" + n + "-visual", guard)
                np.save("logs/" + n + "-sign", np.sign(merged) * 0.2)
