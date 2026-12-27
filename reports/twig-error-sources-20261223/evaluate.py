from model import *
from scipy.stats import rankdata
import csv

CLIPS = ["straight", "bend"]
OPTIONS = {
    "geom": (False, False),
    "stereo": (True, False),
    "anchor": (False, True),
    "both": (True, True),
}


def save(name, rows):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def auc(score, y):
    mask = np.isfinite(score)
    y = y[mask].astype(bool)
    n = y.sum()
    if not n or n == len(y):
        return np.nan
    return (rankdata(score[mask])[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def load(n):
    return dict(np.load("inputs/" + n + ".npz"))


def repeated(a, z, alt):
    # Recompute the final stereo sample. History up to the injected failure is unchanged.
    r = a["repeat"][z["ids"], 1:4].copy()
    if alt.ndim == 1:
        r[:, 2] = alt
    else:
        r[:] = alt
    for j in range(1, 4):
        R, t = compose(a, z["b"], j)
        q = np.einsum("ni,ni->n", R[:, 2], rays(z["u"], z["K"]))
        den = 1 - r[:, j - 1] * t[:, 2] / z["fb"]
        r[:, j - 1] = np.where(
            den > 0.1, r[:, j - 1] * q / np.maximum(0.1, den), np.nan
        )
    out = np.full(len(r), np.nan)
    ok = np.isfinite(r).any(1)
    out[ok] = np.nanmedian(r[ok], 1)
    return out


def perturb(n, suffix="", pattern="path"):
    a = load(n)
    z = batch(a, 3)
    p = load(n + "_inject" + suffix)
    d = dict(z, d=z["d"] + p["shift"])
    t = dict(z, y=p["y"], direct=p["direct"], rep=repeated(a, z, p[pattern]))
    size = norm(z["y"] - p["y"])
    use = p["valid"]
    rows = []
    for label, (rep, anchor) in OPTIONS.items():
        D = estimate(d, rep, anchor, False)
        T = estimate(t, rep, anchor, False)
        np.testing.assert_allclose(D["e"][use], T["e"][use], atol=1.0e-9)
        for tag, mask in [
            ("all", use),
            ("under4", use & (size < 4)),
            ("over4", use & (size >= 4)),
            (
                "both_direct",
                use & np.isfinite(p["direct"][:, 0]) & np.isfinite(z["direct"][:, 0]),
            ),
        ]:
            x, y = [(f["pD"] - f["pT"])[mask] for f in [D, T]]
            rows.append(
                dict(
                    scene=n,
                    pattern=pattern,
                    shift=abs(p["shift"][0]),
                    method=label,
                    subset=tag,
                    N=len(x),
                    median_shift=np.median(size[mask]),
                    auc=auc(np.r_[x, y], np.r_[np.ones(len(x)), np.zeros(len(y))]),
                    depth_recall=np.mean(x > 0),
                    drift_recall=np.mean(y < 0),
                    balanced=0.5 * (np.mean(x > 0) + np.mean(y < 0)),
                )
            )
    return rows


def lidar(z):
    l = load("lidar")
    D = l["patch"].astype(float)
    stable = ((D > 0).sum(1) >= 5) & (
        D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1)
    )
    depth = dict(
        zip(
            l["ids"][stable],
            np.nanmedian(np.where(D[stable] > 0, D[stable], np.nan), 1),
        )
    )
    inv = np.array([depth.get(i, np.nan) for i in z["ids"]])
    return np.where((inv > 0.025) & (inv < 1), inv * z["fb"], np.nan)


def reftruth(gt, z, h, plain=False):
    R = gt["Rs" if plain else "R"]
    pos = gt["ps" if plain else "p"]
    i = z["b"]
    j = i + h
    ray = np.einsum("nij,nj->ni", R[i], rays(z["u"], z["K"]))
    q = np.einsum("nji,nj->ni", R[j], ray)
    t = np.einsum("nji,nj->ni", R[j], pos[i] - pos[j])
    return q, t


def line_error(z, q, t, y):
    line = np.cross(q, t)
    return abs(np.sum(line * rays(y, z["K"]), axis=1)) / np.maximum(
        1.0e-10, norm(line[:, :2] / np.diag(z["K"])[:2])
    )


def corrected(z, v):
    d = z["d"] + v["delta"]
    return np.where(d > 0, d, z["d"])


def summarize(n, h):
    a = load(n)
    z = batch(a, h)
    estimates = {k: estimate(z, *opt, False) for k, opt in OPTIONS.items()}
    est = estimates["both"]
    ds = {
        "original": z["d"],
        "repeat_only": np.where(np.isfinite(z["rep"]), z["rep"], z["d"]),
    }
    ds.update({k: corrected(z, v) for k, v in estimates.items()})
    ds["soft"] = z["d"] + np.clip((1 - est["pT"]) * est["delta"], -0.5, 0.5)
    ds["equal_stereo"] = z["d"] + 0.5 * np.nan_to_num(z["rep"] - z["d"])
    # Taper the extra geometric update for large relative disparity uncertainty.
    for rel in [0.05, 0.10, 0.20]:
        alpha = 1 / (1 + (0.5 / (rel * z["d"])) ** 2)
        ds["relative_" + str(rel)] = ds["equal_stereo"] + alpha * (
            ds["both"] - ds["equal_stereo"]
        )
    gt = load(n + "_eval")
    valid = est["depth"] > 0.2
    dep = []
    tr = []
    fut = []
    if n == "straight":
        truth = lidar(z)
        ix = valid & np.isfinite(truth)
        for method, d in ds.items():
            error = abs(truth[ix] / d[ix] - 1) * 100
            dep.append(
                dict(
                    age=h,
                    method=method,
                    N=ix.sum(),
                    med=np.median(error),
                    mean=error.mean(),
                    p90=np.percentile(error, 90),
                    over10=sum(error > 10),
                    over20=sum(error > 20),
                    disp_mae=np.mean(abs(truth[ix] - d[ix])),
                )
            )
    for plain in [False, True]:
        q, t = reftruth(gt, z, h, plain)
        raw = line_error(z, q, t, z["y"])
        obs = {
            "original": z["y"],
            "direct": np.where(np.isfinite(z["direct"]), z["direct"], z["y"]),
        }
        obs.update({tag: z["y"] - v["offset"] for tag, v in estimates.items()})
        obs["toward_direct"] = z["y"] - 0.5 * np.nan_to_num(z["y"] - z["direct"])
        for tag, y in obs.items():
            err = line_error(z, q, t, y)
            for label, ix in [
                ("all", valid),
                ("verified", valid & np.isfinite(z["direct"][:, 0])),
                ("main", valid & z["main"]),
            ]:
                e = err[ix]
                tr.append(
                    dict(
                        scene=n,
                        age=h,
                        plain=plain,
                        subset=label,
                        method=tag,
                        N=len(e),
                        median=np.median(e),
                        p90=np.percentile(e, 90),
                        over2=sum(e > 2),
                        mean=e.mean(),
                        auc=auc(est["pT"][ix], raw[ix] > 2),
                    )
                )
    # Fixed survivors through step 5. No step 4 or 5 measurements enter fitting.
    target = gt["future"][z["ids"], 1]
    ix = valid & np.isfinite(target[:, 0])
    assert np.all(z["b"][ix] + 5 < len(gt["p"]))
    q, t = reftruth(gt, dict(z, b=np.where(ix, z["b"], 0)), 5)
    for tag, d in ds.items():
        pred, _, _ = project(q, t, d, z["K"], z["fb"])
        for subset, sel in [("all", ix), ("main", ix & z["main"])]:
            e = norm(target - pred)[sel]
            fut.append(
                dict(
                    scene=n,
                    age=h,
                    method=tag,
                    subset=subset,
                    N=len(e),
                    median=np.median(e),
                    p90=np.percentile(e, 90),
                    within2=sum(e <= 2),
                    rate=np.mean(e <= 2),
                )
            )
    return dep, tr, fut


if __name__ == "__main__":
    save(
        "injected",
        sum(
            [
                perturb(n, s, k)
                for n in CLIPS
                for s in ("", "_small")
                for k in ("last", "path")
            ],
            [],
        ),
    )
    tables = [summarize(n, h) for n in CLIPS for h in (1, 3)]
    for name, r in zip(["depth", "tracking", "future"], zip(*tables)):
        save(name, sum(r, []))
