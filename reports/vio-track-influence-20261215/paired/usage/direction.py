"""Freshest observations. Score a direction from earlier revisions using the GT epipolar normal."""

import json
from pathlib import Path

import numpy as np

d = Path(__file__).parent


def summary(x):
    e = x["signed"]
    u = x["projection"]
    sq = x["square"]
    assert np.allclose(abs(e), x["error"])
    assert (u**2 <= sq + 1e-8).all()

    # Nominal Student-t marginal proxy in one dimension with nu=4.
    def loss(v):
        return 0.5 * np.log(v) + 2.5 * np.log1p(e**2 / (4 * v))

    # Compare matrices .5*du*du' vs rotated 90 degrees vs isotropic with same trace.
    vals = dict(
        unit=loss(1),
        aligned=loss(1 + 0.5 * u * u),
        rotated=loss(1 + 0.5 * np.maximum(sq - u**2, 0)),
        iso=loss(1 + 0.25 * sq),
    )
    corrected = {"raw": abs(e), "plus": abs(e + u), "minus": abs(e - u)}
    block = np.floor(x["source_s"] / 2.0).astype(int)
    sets = [np.flatnonzero(block == k) for k in np.unique(block)]
    rng = np.random.default_rng(20261215)
    cols = np.column_stack(
        [
            vals["aligned"] - vals["iso"],
            vals["aligned"] - vals["rotated"],
            vals["aligned"] - vals["unit"],
            corrected["plus"] - corrected["raw"],
        ]
    )
    boots = np.array(
        [
            cols[
                np.concatenate(
                    [sets[i] for i in rng.integers(len(sets), size=len(sets))]
                )
            ].mean(0)
            for _ in range(1500)
        ]
    )
    return dict(
        n=len(x),
        tracks=len(np.unique(x["pid"])),
        loss={k: float(v.mean()) for k, v in vals.items()},
        differences={
            k: dict(
                mean=float(cols[:, i].mean()),
                bootstrap95=np.percentile(boots[:, i], [2.5, 97.5]).tolist(),
            )
            for i, k in enumerate(
                ["aligned-iso", "aligned-rotated", "aligned-unit", "plus-raw"]
            )
        },
        corrections={
            k: dict(
                mae=float(v.mean()),
                med=float(np.median(v)),
                outlier3px=float((v > 3).mean()),
            )
            for k, v in corrected.items()
        },
    )


if __name__ == "__main__":
    x = np.genfromtxt(d / "fresh.csv", names=True, delimiter=",")
    good = x[np.isfinite(x["projection"])]
    output = summary(good)
    print(json.dumps(output, indent=2))
    (d / "direction.json").write_text(json.dumps(output, indent=2, allow_nan=False))
