from experiment import ROUTES
from experiment import save
from ape_metric import pairs, norm
from scipy.spatial.transform import Rotation
import csv, numpy as np


def read(name):
    with open(name + ".csv") as stream:
        return list(csv.DictReader(stream))


def metrics(n, m):
    z = np.load("data/" + n + ".npz")
    p = np.load("ct/" + n + "-" + m + ".npz")["path"]
    j, i = pairs(p[:, 0], z["gt"])
    gt = z["gt"][i, 1:4]
    est = p[j, 1:4].copy()
    if "lever" in z:
        est += Rotation.from_quat(p[j, 4:8]).apply(z["lever"])
    time = p[j, 0]
    k = time.searchsorted(time + 10)
    s = np.flatnonzero(k < len(time))
    s = s[time[k[s]] - time[s] < 10.3]
    a = norm(est[k[s]] - est[s])
    d = norm(gt[k[s]] - gt[s])
    valid = d > 5
    error = a[valid] / d[valid] - 1
    return dict(
        chords=len(error),
        scale_rms=100 * np.sqrt(np.mean(error**2)),
        scale_med=100 * np.median(error),
        scale_mae=100 * np.mean(abs(error)),
    )


if __name__ == "__main__":
    rows = sum(
        map(
            read,
            [
                "bank",
                "actual",
                "control",
                "integrated",
                "extbank",
                "external",
                "phases",
                "uniform",
            ],
        ),
        [],
    )
    out = []
    phase = []
    stress = []
    for n in ROUTES + ["klt-city"]:
        sel = [r for r in rows if r["route"] == n]
        assert len({r["checksum"] for r in sel}) == 1
        modes = {r["model"]: r for r in sel}
        assert len(modes) == len(sel)
        for r in sel:
            r.update(metrics(n, r["model"]))
        for r in sel:
            for k in ["ape", "p95", "along10", "across10", "scale_rms", "scale_mae"]:
                for m in ["base", "ref"]:
                    r[k + "_vs_" + m] = 100 * (float(r[k]) / float(modes[m][k]) - 1)
            out.append(r)
        if "live_phase5" in modes:
            for variant in ("live", "live_uniform"):
                variants = [
                    modes[variant + suffix]
                    for suffix in ("", "_phase5", "_phase10", "_phase15", "_phase20")
                ]
                stat = dict(route=n, model=variant)
                for k in ("ape", "scale_rms"):
                    x = np.array([float(m[k]) for m in variants])
                    ref = float(modes["ref"][k])
                    assert np.isfinite(x).all()
                    stat.update(
                        {
                            k + "_ref": ref,
                            k + "_min": min(x),
                            k + "_median": np.median(x),
                            k + "_max": max(x),
                            k + "_wins": sum(x < ref),
                        }
                    )
                phase.append(stat)
        print(
            n,
            [
                (m, round(float(modes[m]["ape"]), 3), round(modes[m]["scale_rms"], 3))
                for m in ["base", "ref", "live", "live_pool", "live_guard"]
                if m in modes
            ],
        )
        a = np.load("logs/" + n + "-live_neg.npy")
        b = np.load("logs/" + n + "-live_pos.npy")
        take = a[:, 0] - a[0, 0] >= 24 - 1.0e-6
        stress.append(
            dict(
                route=n,
                response=(a[take, 2] - b[take, 2]).mean() / 0.5,
                **{
                    m: float(modes[m]["ape"])
                    for m in ("neg", "live_neg", "pos", "live_pos")
                },
            )
        )
    save("metrics", out)
    save("phase_sensitivity", phase)
    save("online_stress", stress)
    avg = []
    for m in sorted(set(r["model"] for r in out)):
        sub = [r for r in out if r["route"] in ROUTES[:4] and r["model"] == m]
        if len(sub) == 4:
            avg.append(
                dict(
                    model=m,
                    wins=sum(r["ape_vs_ref"] < 0 for r in sub),
                    **{k: np.mean([r[k] for r in sub]) for k in out[0] if "_vs_" in k},
                )
            )
    save("average", avg)
