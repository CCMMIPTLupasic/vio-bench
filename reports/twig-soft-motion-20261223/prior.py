"""Reproduce the past-only predictors in twig-impulse. No truth or current KLT used."""

import numpy as np
from pathlib import Path
from impulse import Forecast


def run():
    for n in ("winter", "summer"):
        root = Path("../twig-track-belief-20261223")
        k = dict(np.load(root / "bank" / f"{n}.npz"))
        z = dict(np.load(root / "inputs" / f"{n}_imu.npz"))
        f = Forecast(z, k["winner"])
        for path in sorted(Path("inputs").glob(n + "_???_??.npz")):
            _, pkt, j = path.stem.split("_")
            i = int(pkt) - 12 + int(j)
            h = f.predict(i, i, f.anchor(i))[1]
            assert np.isfinite(h).all()
            np.save("inputs/" + path.stem + "_prior", h)


if __name__ == "__main__":
    run()
