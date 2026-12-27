"""Synthetic odometry resets. Report latency, coverage and error in the original map frame."""

import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.night.restart import Restart
from tools.route_map.night.terra import P
from tools.route_map.verify import NAMES


def local(tr, start, seed):
    # All local outputs are relative to the starting pose, then re-expressed
    # in an arbitrary frame independent of the map and all future data.
    rng = np.random.default_rng(seed)
    q = Rotation.random(random_state=rng) * Rotation.from_quat(tr[start, 4:]).inv()
    b = rng.normal(size=3) * 20.0
    return np.c_[
        tr[:, 0],
        q.apply(tr[:, 1:4] - tr[start, 1:4]) + b,
        (q * Rotation.from_quat(tr[:, 4:])).as_quat(),
    ]


def replay(tr, rows, ready, start, end, seed=0):
    x = local(tr, start, seed)
    sys = Restart()
    out = np.full_like(tr, np.nan)
    j = np.searchsorted(rows[:, 1], start)
    for i in range(start, end):
        while j < len(rows) and ready[j] <= i:
            idx = int(rows[j, 1])
            assert start <= idx <= i and idx == rows[j, 1]
            sys.push(x[idx], rows[j], x[i, 0])
            j += 1
        val = sys.step(x[i])
        if val is not None:
            out[i] = val
    return out, sys


def evaluate(n, rows, ready, label, secs=30.0, spacing=10.0):
    tr, gt, l, R, b = get_align(n)
    ids, y = matched(gt, tr[:, 0])
    base = np.einsum("ij,jk->ik", sensor(tr[ids, 1:8], l), R) + b
    available = tr[:, 0]
    starts = np.arange(rows[0, 2], available[-1] - secs + 0.01, spacing)
    tests = []
    for j, t in enumerate(starts):
        start, end = available.searchsorted([t, t + secs])
        out, sys = replay(tr, rows, ready, start, end, j + 900)
        picked = np.isfinite(out[ids, 0])
        keep = ids[picked]
        result = dict(
            name=n,
            case=label,
            start=int(start),
            end=int(end),
            available=int(end - start),
            poses=int(np.isfinite(out[:, 0]).sum()),
            paired=len(keep),
            lock=sys.first is not None,
            latency=None,
            rmse=None,
            p95=None,
            worst=None,
            base=None,
            first=None,
        )
        if sys.first is not None:
            result["latency"] = sys.first - available[start]
        if len(keep):
            ae = np.linalg.norm(
                np.einsum("ij,jk->ik", sensor(out[keep, 1:8], l), R) + b - y[picked],
                axis=1,
            )
            be = np.linalg.norm(base[picked] - y[picked], axis=1)
            result.update(
                rmse=rmse(ae),
                p95=np.percentile(ae, 95),
                worst=ae.max(),
                base=rmse(be),
                first=ae[0],
            )
        tests.append(result)
    return tests


def summary(tests):
    lat = [x["latency"] for x in tests if x["lock"]]
    n = sum(v["paired"] for v in tests)

    def rms(k):
        return (
            np.sqrt(sum(x[k] ** 2 * x["paired"] for x in tests if x["paired"]) / n)
            if n
            else None
        )

    return dict(
        trials=len(tests),
        locks=len(lat),
        within5=sum(int(x <= 5.0) for x in lat),
        within10=sum(int(x <= 10.0) for x in lat),
        latency=np.percentile(lat, [50, 95, 100]).tolist() if lat else [],
        poses=sum(v["poses"] for v in tests),
        available=sum(v["available"] for v in tests),
        paired=n,
        rmse=rms("rmse"),
        base=rms("base"),
        worst=max((x["worst"] for x in tests if x["paired"]), default=None),
    )


def cached():
    groups = {}
    alltests = []
    for n in NAMES:
        tr = get_align(n)[0]
        for c in ("original", "blur", "exposure", "occluded", "wrong"):
            if n not in ["park", "garden"] and c != "original":
                continue
            if c == "wrong":
                ref = "garden" if n == "park" else "park"
                rows = np.load(ref + "_to_" + n + ".npy")
                rows = rows[
                    (rows[:, 1] >= 0.4 * len(tr) + 150) & (rows[:, 1] < len(tr))
                ]
                ready = np.searchsorted(tr[:, 0], rows[:, 2] + 0.2)
            elif n in ("park", "garden"):
                tag = P / f"bench_{n}_400_8_{c}.npz"
                if not tag.exists():
                    continue
                d = np.load(tag)
                rows = d["rows"]
                ready = d["events"][:, 0].astype(int)
                ready[ready < 0] = len(tr)
            else:
                rows = np.load(n + "_replay.npz")["out"]
                ready = np.searchsorted(tr[:, 0], rows[:, 2] + 0.2)
            z = evaluate(n, rows, ready, c)
            alltests.extend(z)
            groups[n + "_" + c] = summary(z)
            d = groups[n + "_" + c]
            print(
                n,
                c,
                d["locks"],
                d["trials"],
                d["latency"][:1],
                d["rmse"],
                d["worst"],
                flush=True,
            )
    (P / "reset.json").write_text(json.dumps(groups, indent=2))
    with (P / "reset.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=alltests[0])
        writer.writeheader()
        writer.writerows(alltests)


if __name__ == "__main__":
    cached()
