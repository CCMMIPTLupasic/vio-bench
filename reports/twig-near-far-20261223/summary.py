from depth import ROUTES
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


def summarize():
    rows = read("scores") + read("guarded") + read("pooled") + read("lengths")
    windows = read("windows")
    stress = []
    tables = []
    cases = []
    for n in ROUTES:
        obs = {r["model"]: r for r in rows if r["route"] == n}
        assert len(obs) == 36 and len({r["checksum"] for r in obs.values()}) == 1
        for m, r in obs.items():
            r.update(metrics(n, m))
            assert np.isfinite(r["scale_rms"])
        out = {"route": n}
        for m in [
            "base",
            "ref",
            "fixed",
            "matched",
            "joint",
            "guard",
            "agree",
            "visual",
            "sign",
            "pool",
            "pool20",
            "pool30",
        ]:
            for field in ("ape", "scale_rms"):
                out[m + "_" + field] = obs[m][field]
        shift = np.load("logs/" + n + "-pool.npy")
        out["active"] = np.mean(shift != 0)
        out["mean_shift"] = shift.mean()
        out["agree_worst"] = max(
            float(obs["agree" + suffix]["ape"])
            for suffix in ["", "5", "10", "15", "20"]
        )
        tables.append(out)
        group = [r for r in windows if r["route"] == n]
        for c in (
            "neg",
            "pos",
            "sp",
            "sm",
            "alongp",
            "alongm",
            "cross",
            "noise",
            "patch",
            "mimic",
            "mix",
            "both",
            "jump",
        ):

            def values(name):
                return np.array(
                    [
                        [float(r[k]) for k in ("matched", "joint", "flow")]
                        for r in group
                        if r["case"] == name
                    ]
                )

            a, b = values("clean"), values(c)
            use = np.isfinite(a + b).all(axis=1)
            change = (b - a)[use]
            if c == "jump":
                change *= np.where(np.arange(len(use))[use, None] // 4 % 2, -1, 1)
            result = dict(route=n, case=c, windows=len(a), paired=sum(use))
            target = (
                0.25
                if c in ("both", "mix", "pos", "jump")
                else (-0.25 if c == "neg" else 0.0)
            )
            for k, delta in zip(["matched", "joint", "flow"], change.T):
                desired = (
                    target
                    if k != "flow"
                    else (
                        0.3
                        if c in ("both", "alongp")
                        else (-0.3 if c == "alongm" else 0)
                    )
                )
                result[k] = np.median(delta)
                result[k + "_mae"] = np.mean(abs(delta - desired))
                result[k + "_p90"] = np.percentile(abs(delta - desired), 90)
            cases.append(result)
        for m in ["matched", "joint", "guard", "agree", "pool"]:
            diff = np.load("logs/" + n + "-" + m + "_pos.npy") - np.load(
                "logs/" + n + "-" + m + "_neg.npy"
            )
            stress.append(
                dict(
                    route=n,
                    method=m,
                    recovery=1 - diff[125:].mean() / 0.5,
                    neg=obs["neg"]["ape"],
                    pos=obs["pos"]["ape"],
                    after_neg=obs[m + "_neg"]["ape"],
                    after_pos=obs[m + "_pos"]["ape"],
                )
            )
    save("metrics", rows)
    save("comparison", tables)
    save("paired", cases)
    save("recovery", stress)
    for r in tables:
        print(
            r["route"], *(k + "=%.3f" % float(v) for k, v in r.items() if k != "route")
        )


if __name__ == "__main__":
    summarize()
