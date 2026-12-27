"""Exploratory offline comparison of short and long trajectory scales on common poses."""

import numpy as np
from diagnose import write
from replay import HERE, cases, align, rms


def radius(p):
    return rms(p - p.mean(0))


def score(q, gt, t):
    e = align(q, gt) - gt
    i, j = np.where(abs(t[:, None] - t[None, :] - 2.04) < 0.001)
    return rms(e), rms(e[i] - e[j])


def run():
    rows = []
    for s, n in cases():

        def read(key):
            folder = "controls" if key == "same_weight" else "runs"
            with np.load(HERE / folder / f"{s}-{n}-{key}.npz") as data:
                return data["q"], data["gt"], data["clock"]

        short, gt, t = read("short_repeat")
        for k in ("long_repeat", "same_weight"):
            q, ref, clock = read(k)
            np.testing.assert_array_equal(t, clock)
            np.testing.assert_array_equal(gt, ref)
            ratio = radius(short) / radius(q)
            for mode, factor in [
                ("unchanged", 1.0),
                ("short_scale", ratio),
                ("larger", max(1.0, ratio)),
                ("average", (1 + ratio) / 2),
            ]:
                ape, rpe = score(q * factor, gt, t)
                rows.append(
                    dict(
                        series=s,
                        route=n,
                        platform="spot" if n.startswith("spot") else "car",
                        shape=k,
                        mode=mode,
                        ratio=ratio,
                        factor=factor,
                        ape=ape,
                        rpe=rpe,
                        short_ape=score(short, gt, t)[0],
                        base_ape=score(q, gt, t)[0],
                    )
                )
    write("scale", rows)
    for group in ("car", "spot"):
        for k in ("long_repeat", "same_weight"):
            for mode in ("unchanged", "short_scale", "larger", "average"):
                subset = [
                    r
                    for r in rows
                    if r["platform"] == group and r["shape"] == k and r["mode"] == mode
                ]
                print(group, k, mode, end=" ")
                for field in ("short_ape", "base_ape"):
                    gain = np.array([100 * (1 - r["ape"] / r[field]) for r in subset])
                    print(
                        field,
                        int((gain > 1e-7).sum()),
                        "ties",
                        int((abs(gain) < 1e-7).sum()),
                        np.round([np.median(gain), min(gain), max(gain)], 2),
                        end=" ",
                    )
                print()


if __name__ == "__main__":
    run()
