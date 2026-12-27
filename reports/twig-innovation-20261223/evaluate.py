"""Out-of-route probability calibration. Each platform is evaluated separately."""

import csv
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from innovation import NAMES


def save(name, rows):
    with open(name + ".csv", "w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def design(q):
    out = {f"a{a}": (q["age"] == a).astype(float) for a in [3, 5, 7]}
    for k in (
        "disp",
        "fit",
        "support",
        "lever",
        "sd",
        "pre",
        "post",
        "along",
        "across",
        "previous",
        "step",
        "shift",
        "image_step",
        "lk",
        "rev",
    ):
        out[k] = np.log1p(q[k])
    for k in ("lk_missing", "rev_missing"):
        out[k] = q[k].astype(float)
    return out


AGE = ["a3", "a5", "a7"]
G = AGE + ["disp", "fit", "support", "lever", "sd"]
E = G + ["along", "across"]
D = ["step", "shift"]
L = ["lk_missing", "lk"]
R = ["rev_missing", "rev"]
H = E + ["previous"]
MODELS = {
    "age": AGE,
    "age_available": AGE + ["lk_missing"],
    "age_klt": AGE + L,
    "age_rev": AGE + R,
    "simple": AGE + R + L,
    "geometry": G,
    "post": G + ["post"],
    "pre": G + ["pre"],
    "axes": E,
    "step": E + ["step"],
    "depth": E + D,
    "history": H,
    "history_depth": H + D,
    "revision": H + R,
    "available": H + ["lk_missing"],
    "klt": H + L,
    "both": H + R + L,
    "full": H + R + L + D,
    "motion": H + ["image_step"],
}


def train_predict(X, y, train, test, weight, xt=None):
    x = X[train]
    z = X[test] if xt is None else xt
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 0.05)
    x = np.c_[np.ones(len(x)), (x - mu) / sd]
    z = np.c_[np.ones(len(z)), (z - mu) / sd]
    coef = np.zeros(x.shape[1])
    reg = np.diag([0.0] + [5.0] * (len(coef) - 1))
    w = weight[train]
    w = w / w.mean()
    for _ in range(25):
        p = expit(np.einsum("ij,j->i", x, coef))
        step = np.linalg.solve(
            np.einsum("ni,nj->ij", x * (w * p * (1 - p))[:, None], x) + reg,
            np.einsum("ni,n->i", x, w * (p - y[train])) + reg.diagonal() * coef,
        )
        coef -= step
        if np.max(abs(step)) < 1.0e-8:
            break
    else:
        raise ValueError("unconverged")
    return np.clip(expit(np.einsum("ij,j->i", z, coef)), 1.0e-8, 1 - 1.0e-8)


def metrics(y, p):
    k = int(y.sum())
    n = len(y)
    if k == 0 or k == n:
        raise ValueError("single class")
    q = rankdata(p)
    return dict(
        n=n,
        rate=y.mean(),
        prob=p.mean(),
        brier=np.mean((p - y) ** 2),
        nll=-np.mean(np.log(np.where(y, p, 1 - p))),
        auc=(q[y].sum() - k * (k + 1) / 2) / (k * (n - k)),
    )


def sample(q, target, cut):
    if target == "pixel":
        return np.isfinite(q["pixel"]), q["pixel"] > cut
    if target == "loss":
        return q["valid"], ~q["visible"]
    if target == "combined":
        return q["valid"], ~q["visible"] | (q["epi"] > cut)
    return q["visible"] & q["valid"], q["epi"] > cut


def evaluate(mode, group, names, target, cut, store=False):
    a = []
    rows = []
    unlabelled = []
    for n in names:
        with np.load(f"features/{n}_{mode}.npz") as raw:
            q = dict(raw)
        if store:
            unlabelled.append({**design(q), "pid": q["pid"], "t": q["t"]})
        ok, y = sample(q, target, cut)
        a.append(
            {
                k: v[ok]
                for k, v in dict(
                    **design(q), y=y, pid=q["pid"], t=q["t"], age=q["age"]
                ).items()
            }
        )
    allx = {k: np.concatenate([x[k] for x in a]) for k in a[0]}
    y = allx["y"]
    route = np.repeat(np.arange(len(a)), [len(x["y"]) for x in a])
    weight = 1 / np.bincount(route)[route]
    for i, n in enumerate(names):
        train = route != i
        test = route == i
        pred = {k: allx[k][test] for k in ("pid", "t", "y", "age")}
        if store:
            out = {k: unlabelled[i][k] for k in ("pid", "t")}
        for model, cols in MODELS.items():
            X = np.column_stack([allx[k] for k in cols])
            if store:
                # The test design includes all forecasts, with no reference visibility filter.
                xt = np.column_stack([unlabelled[i][k] for k in cols])
                out[model] = train_predict(X, y, train, test, weight, xt)
                lookup = {
                    (int(pid), int(t)): j
                    for j, (pid, t) in enumerate(zip(out["pid"], out["t"]))
                }
                p = out[model][[lookup[key] for key in zip(pred["pid"], pred["t"])]]
            else:
                p = train_predict(X, y, train, test, weight)
            pred[model] = p
            rows.append(
                dict(
                    mode=mode,
                    group=group,
                    route=n,
                    target=target,
                    cut=cut,
                    model=model,
                    **metrics(y[test], p),
                )
            )
        if store:
            np.savez_compressed("predictions/" + n, **pred)
            np.savez_compressed("predictions/" + n + "_all", **out)
    return rows


if __name__ == "__main__":
    Path("predictions").mkdir(exist_ok=True)
    rows = []
    for group, names in [("car", NAMES[:4]), ("spot", NAMES[4:])]:
        for mode in ("robust", "linear"):
            for target, cut in [
                ("epi", 2),
                ("epi", 1),
                ("epi", 3),
                ("combined", 2),
                ("loss", 0),
                ("pixel", 3),
            ]:
                if mode == "linear" and (target != "epi" or cut != 2):
                    continue
                rows.extend(
                    evaluate(
                        mode,
                        group,
                        names,
                        target,
                        cut,
                        mode == "robust" and target == "epi" and cut == 2,
                    )
                )
                print(group, mode, target, cut, flush=True)
    save("metrics", rows)
    summary = []
    for key in dict.fromkeys(
        (r["mode"], r["group"], r["target"], r["cut"], r["model"]) for r in rows
    ):
        a, b, c, d, e = key
        rr = [
            r
            for r in rows
            if (r["mode"], r["group"], r["target"], r["cut"], r["model"]) == key
        ]
        summary.append(
            dict(
                mode=a,
                group=b,
                target=c,
                cut=d,
                model=e,
                n=sum(r["n"] for r in rr),
                **{
                    k: np.mean([r[k] for r in rr])
                    for k in ("rate", "prob", "brier", "nll", "auc")
                },
            )
        )
    save("summary", summary)
