"""Compare the reported poses and settled graph poses only where both exist."""

import csv
import numpy as np
from published import TiltStream
from replay_cpu import load, routes, evaluate, output


def compare(n):
    a = load(n)
    raw = a["raw"]
    base = output(a, None)[0]
    horizon = output(a, 15.0)[1]
    result = []
    for tau, label, current in [(None, "balanced", base), (15.0, "horizon", horizon)]:
        tilt = TiltStream(a["stamps"], a["acc"], speed_mps=3.0, reference_tau_s=tau)
        settled = np.array([tilt.advance(q) for q in raw])
        keys = np.arange(0, len(raw), 2)
        np.testing.assert_array_equal(current[keys, 0], settled[keys, 0])
        at = np.where(np.isfinite(a["at"]), a["at"], -np.inf)
        assert np.all(at[1:] >= at[:-1])
        available = np.searchsorted(at, settled[keys, 0])
        ok = available < len(at)
        keys = keys[ok]
        ticks = current[available[ok], 0] - settled[keys, 0]
        assert np.all(ticks >= 0.0)
        x = current[keys]
        y = settled[keys]
        delta = np.linalg.norm(x[:, 1:4] - y[:, 1:4], axis=1)
        if n == "m3ed":
            np.savetxt(
                "tree-" + label + ".csv",
                np.c_[x[:, 0] - x[0, 0], delta],
                delimiter=",",
                header="seconds,delta_m",
            )
        result.append(
            dict(
                ds=n,
                variant=label,
                anchors=len(keys),
                delay_s=np.median(ticks),
                published_ape=evaluate(a, x)[0],
                delayed_ape=evaluate(a, y)[0],
                median_position_change=np.median(delta),
                p90_position_change=np.quantile(delta, 0.9),
            )
        )
    return result


if __name__ == "__main__":
    rows = []
    for n in routes:
        r = compare(n)
        print(
            n,
            *[
                round(row[k], 4)
                for row in r
                for k in (
                    "delay_s",
                    "published_ape",
                    "delayed_ape",
                    "median_position_change",
                )
            ],
            flush=True,
        )
        rows += r
    with open("lag.csv", "w") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
