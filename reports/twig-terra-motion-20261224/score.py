"""Only this stage uses external reference positions for the continuous run."""

import csv
import numpy as np
from trial import integrate_steps
from fusion import smooth, combine
from graph_test import evaluate


def dump(name, rows):
    with open(name, "w") as file:
        w = csv.DictWriter(file, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def continuous():
    data = np.load("stream.npz")
    bank = np.load("banks.npy")
    t = data["time"]
    cam = data["visual"]
    rot = cam[:-1].transpose(0, 2, 1) @ cam[1:]
    paths = {
        name: integrate_steps(cam, obs)
        for name, obs in [
            ("direct+plain", combine(bank, rot, t, history=False)),
            ("direct+vec", combine(bank, rot, t)),
            ("direct+smooth", smooth(bank, rot, t)),
        ]
    }
    ref = np.load("reference.npz")
    gt = ref["gt"]
    paths["archive"] = ref["archive"]
    ok = (t >= gt[0, 0]) & (t <= gt[-1, 0])
    ts = t[ok]
    gtpos = np.stack([np.interp(ts, gt[:, 0], v) for v in gt[:, 1:].T], 1)

    def steps(p):
        return np.linalg.norm(np.diff(p, axis=0), axis=1)

    rows = []
    for name, p in paths.items():
        e = steps(p[ok]) - steps(gtpos)
        row = evaluate(gt, ts, p[ok], cam[ok], dict(T=np.eye(4), lever=np.zeros(3)))
        rows.append(
            dict(
                mode=name,
                poses=len(ts),
                **row,
                step_bias=e.mean(),
                step_mae=np.abs(e).mean(),
                step_median=np.median(abs(e)),
                step_p95=np.percentile(abs(e), 95),
                distance=steps(p[ok]).sum(),
                ref_distance=steps(gtpos).sum(),
            )
        )
    dump("stream.csv", rows)
    aux = []
    for split in ["dev", "test"]:
        with open(split + ".csv") as f:
            results = list(csv.DictReader(f))
        for n in sorted(set(r["name"] for r in results)):
            i = int(n.split("-")[1]) // 4
            seg = slice(i, i + 32)
            for name in ("archive", "direct+smooth"):
                aux.append(
                    dict(
                        name=n,
                        mode=name,
                        **evaluate(
                            gt,
                            t[seg],
                            paths[name][seg],
                            cam[seg],
                            dict(T=np.eye(4), lever=np.zeros(3)),
                        ),
                    )
                )
        for it in (2, 8):
            base = np.array(
                [
                    float(r["ape"])
                    for r in results
                    if r["mode"] == "base" and int(r["iterations"]) == it
                ]
            )
            for mode in dict.fromkeys(r["mode"] for r in results):
                data = [
                    r
                    for r in results
                    if r["mode"] == mode and int(r["iterations"]) in (it, 0)
                ]
                a = np.array([float(r["ape"]) for r in data])
                sc = np.array([float(r["scale"]) for r in data])
                yield dict(
                    split=split,
                    iterations=it,
                    mode=mode,
                    mean=a.mean(),
                    median=np.median(a),
                    median_change=100 * np.median(a / base - 1.0),
                    wins=int(np.sum(a < base)),
                    scale_median=np.nanmedian(sc),
                    failed=sum(int(r["failed"]) for r in data),
                )
    dump("external.csv", aux)


if __name__ == "__main__":
    dump("summary.csv", list(continuous()))
