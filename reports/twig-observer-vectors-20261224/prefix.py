from bench import get, run, publish
import numpy as np

for n, mode in [
    ("rosario", "depth+vector"),
    ("winter", "layers+vector"),
    ("m3ed", "base+split"),
    ("garden", "layers+endpoint"),
]:
    x, obs, tuning, updates = get(n)
    # Truncate available input, including IMU samples and all course updates.
    for k in ("gt", "lever", "live", "pairs", "edges"):
        del x[k]
    prefix = []
    for count in (119, 201):
        end = x["native"][count - 1, 0]
        a = {k: x[k][x["stamps"] <= end] for k in ("stamps", "rates", "acc")}
        a.update(
            K=x["K"],
            T=x["T"],
            native=x["native"][:count],
            projected=x["projected"][:count],
            head=x["head"][x["head"][:, 0] <= end],
            at=x["at"][x["head"][:, 0] <= end],
        )
        y = run(
            a,
            {k: v for k, v in obs.items() if k < count - 2},
            tuning,
            {t: v for t, v in updates.items() if t <= end},
            n,
            mode,
            limit=count,
        )
        p = publish(a, y)
        full = np.load(
            "paths/"
            + n
            + "_"
            + ("endpoint" if mode == "layers+endpoint" else mode)
            + ".npy"
        )
        np.testing.assert_array_equal(p, full[:count])
        prefix.append(p)
    np.testing.assert_array_equal(prefix[0], prefix[1][:119])
    print(n, mode, "119 identical poses", flush=True)
