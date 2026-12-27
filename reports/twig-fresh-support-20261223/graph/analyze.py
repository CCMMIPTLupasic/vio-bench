"""Recompute errors from saved trajectories and compare only identical timestamps."""

import csv
import numpy as np
from diagnose import write
from replay import ROOT, HERE, cases


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def verify(q, gt, t, row):
    q = q - q.mean(0)
    gt = gt - gt.mean(0)
    U, S, V = np.linalg.svd(np.einsum("ni,nj->ij", q, gt))
    sign = np.sign(np.linalg.det(U @ V))
    q = np.einsum("ni,ij->nj", q, (U * [1, 1, sign]) @ V)
    scale = (S[0] + S[1] + sign * S[2]) / np.sum(q * q)
    d = q - gt
    x, y = np.where(np.isclose(t[:, None] - t[None, :], 2.04, atol=0.001))
    rms = lambda v: np.linalg.norm(v) / np.sqrt(len(v))
    np.testing.assert_allclose(
        [rms(d), rms(d[x] - d[y]), scale, rms(scale * q - gt)],
        [float(row[k]) for k in ("ape", "rpe", "scale", "sim3")],
        atol=1e-8,
    )
    assert (
        float(row["step"]) < 1e-5 and float(row["cost"]) <= float(row["initial"]) + 1e-6
    )


def main():
    allrows = []
    results = {}
    comparisons = []
    for s, n in cases():
        group = "spot" if n.startswith("spot") else "car"
        values = {}
        t = None
        cnt = None
        for folder in ["runs", "controls"]:
            for row in load(HERE / folder / f"{s}-{n}.csv"):
                key = row["mode"]
                assert (
                    key not in values
                    and row["platform"] == group
                    and row["series"] == s
                    and row["route"] == n
                )
                if not key.startswith("short"):
                    if cnt is None:
                        cnt = row["N"]
                    assert cnt == row["N"]
                with np.load(HERE / folder / f"{s}-{n}-{key}.npz") as data:
                    if t is None:
                        t = data["clock"]
                        gt = data["gt"]
                    np.testing.assert_array_equal(t, data["clock"])
                    np.testing.assert_array_equal(gt, data["gt"])
                    assert len(t) == int(row["frames"]) and len(
                        data["estimate"]
                    ) == int(row["N"])
                    verify(data["q"], gt, t, row)
                allrows.append(row)
                values[key] = np.array(
                    [float(row[k]) for k in ("ape", "rpe", "sim3", "scale")]
                )
        assert len(values) == 17
        if (s, n) != ("confirm", "long"):
            for r in load(ROOT / s / (n + "-ablation.csv")):
                if r["mode"] in ["off", "local"]:
                    np.testing.assert_allclose(
                        values["long_repeat" if r["mode"] == "off" else "same_birth"][
                            0
                        ],
                        float(r["ape"]),
                        atol=1e-6,
                    )
        values["shuffle"] = np.median([values[f"shuffle{k}"] for k in range(3)], axis=0)
        results[s, n] = values
    write("metrics", allrows)
    tests = [
        ("long", "short"),
        ("weighted", "long"),
        ("local", "long"),
        ("short_repeat", "short"),
        ("long_repeat", "long"),
        ("long_repeat", "short_repeat"),
        ("local_repeat", "long_repeat"),
        ("late_repeat", "long_repeat"),
        ("frame_repeat", "long_repeat"),
        ("local_repeat", "frame_repeat"),
        ("weight_repeat", "long_repeat"),
        ("weight_repeat", "short_repeat"),
        ("weight_repeat", "shuffle"),
        ("support_only", "long_repeat"),
        ("carry", "long_repeat"),
        ("same_birth", "long_repeat"),
        ("same_weight", "same_birth"),
        ("same_weight", "long_repeat"),
        ("same_weight", "short_repeat"),
    ]
    for group in [
        "car",
        "spot",
        "m3ed",
        "sand",
        "ponds",
        "long",
        "spot_easy",
        "spot_hard",
        "car_full",
        "spot_full",
    ]:
        rows = [
            v
            for (s, n), v in results.items()
            if group == n
            or (
                group.removesuffix("_full")
                == ("spot" if n.startswith("spot") else "car")
                and (
                    not group.endswith("_full")
                    or any(
                        r["series"] == s and r["route"] == n and r["frames"] == "84"
                        for r in allrows
                    )
                )
            )
        ]
        assert len(rows) == {
            "car": 24,
            "spot": 10,
            "car_full": 18,
            "spot_full": 6,
            "spot_easy": 5,
            "spot_hard": 5,
        }.get(group, 6)
        for new, base in tests:
            a, b = [np.array([r[k] for r in rows]) for k in (new, base)]
            changes = 100 * (1 - a[:, :3] / b[:, :3])
            ape, rpe, sim3 = np.median(changes, 0)
            comparisons.append(
                dict(
                    group=group,
                    new=new,
                    base=base,
                    n=len(rows),
                    win=sum(changes[:, 0] > 0),
                    ape=ape,
                    rpe=rpe,
                    sim3=sim3,
                    worst=min(changes[:, 0]),
                    best=max(changes[:, 0]),
                    scale_win=sum(abs(a[:, 3] - 1) < abs(b[:, 3] - 1)),
                    median_scale=np.median(a[:, 3]),
                    baseline_scale=np.median(b[:, 3]),
                    median_mm=np.median(b[:, 0] - a[:, 0]) * 1000,
                )
            )
            if group in ("car", "spot"):
                print(
                    group,
                    new,
                    base,
                    sum(changes[:, 0] > 0),
                    *[
                        round(x, 2)
                        for x in (
                            ape,
                            rpe,
                            sim3,
                            min(changes[:, 0]),
                            max(changes[:, 0]),
                        )
                    ],
                )
    write("comparisons", comparisons)
    for g in ("car", "spot"):
        for k in (
            "initial",
            "short_repeat",
            "long",
            "long_repeat",
            "local_repeat",
            "weight_repeat",
            "same_weight",
        ):
            rows = [
                r
                for r in load(HERE / "depth.csv")
                if r["platform"] == g and r["mode"] == k
            ]
            print(
                g,
                k,
                sum(int(r["N"]) for r in rows),
                np.average(
                    [float(r["mae"]) for r in rows], weights=[int(r["N"]) for r in rows]
                ),
            )


if __name__ == "__main__":
    main()
