from features import *
from scipy.stats import rankdata


def read(name):
    with open(HERE / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def labeled():
    rows = read("features")
    results = []
    for n in {v["route"] for v in rows}:
        for branch in ("full", "klt"):
            group = [
                v
                for v in rows
                if v["route"] == n and (v["series"] == "full") == (branch == "full")
            ]
            if not group:
                continue
            with np.load(
                HERE.parent
                / "inputs"
                / ("twig.npz" if branch == "full" else "test-" + n + ".npz")
            ) as raw:
                p = raw["live"]
                gt = raw["gt"]
            t = p[:, 0]
            g = np.column_stack([np.interp(t, gt[:, 0], x) for x in gt[:, 1:4].T])
            for v in group:
                h = int(v["h"])
                end = int(t.round(6).searchsorted(round(float(v["time"]), 6)))
                assert abs(t[end] - float(v["time"])) < 1e-6

                def scale(stop):
                    if stop >= len(p):
                        return np.nan
                    x = p[stop - h : stop + 1, 1:4]
                    y = g[stop - h : stop + 1]
                    if np.linalg.norm(x[-1] - x[0]) < 1:
                        return np.nan
                    z = ev.align(x, y) - y.mean(0)
                    return 100 * (np.sum(z * (y - y.mean(0))) / np.sum(z * z) - 1)

                results.append(
                    dict(
                        **v,
                        branch=branch,
                        current=scale(end),
                        future=scale(end + h),
                        next_inside_clip=int(
                            branch == "full" or int(v["stop"]) + h <= 83
                        ),
                    )
                )
    return sorted(
        results, key=lambda v: (v["branch"], v["route"], int(v["h"]), float(v["time"]))
    )


def col(rows, key):
    return np.array([float(r[key]) for r in rows])


def residual(x, controls):
    return x - controls.dot(np.linalg.lstsq(controls, x, rcond=None)[0])


def rankstats(rows):
    results = []
    for branch in ("full", "klt"):
        for h in (20, 40):
            for target in ("current", "future"):
                part = [
                    r
                    for r in rows
                    if r["branch"] == branch
                    and int(r["h"]) == h
                    and np.isfinite(r[target])
                ]
                for key in list(part[0])[6:-4]:
                    raw = []
                    adjusted = []
                    counts = []
                    route_corr = []
                    for route in sorted(set(r["route"] for r in part)):
                        use = [r for r in part if r["route"] == route]
                        if len(use) < 6:
                            continue
                        pair = np.stack(
                            [rankdata(col(use, k)) for k in (key, target)], 1
                        )
                        X = np.stack(
                            [
                                np.ones(len(use)),
                                rankdata(col(use, "time")),
                                rankdata(col(use, "speed")),
                                rankdata(col(use, "rotation")),
                            ],
                            1,
                        )
                        pair = (pair - pair.mean(0)) / pair.std(0)
                        raw.append(pair)
                        counts.append(len(use))
                        route_corr.append(np.corrcoef(pair.T)[0, 1])
                        adjusted.append(residual(pair, X))
                    raw = np.vstack(raw)
                    adj = np.vstack(adjusted)
                    results.append(
                        dict(
                            branch=branch,
                            h=h,
                            target=target,
                            N=sum(counts),
                            feature=key,
                            rho=np.corrcoef(raw.T)[0, 1],
                            partial=np.corrcoef(adj.T)[0, 1]
                            if key not in ("rotation", "speed")
                            else None,
                            positive=sum(v > 0 for v in route_corr),
                            routes=len(route_corr),
                        )
                    )
    return results


groups = dict(
    motion=["speed", "rotation"],
    depth=["depth", "near", "far", "depth_iqr"],
    space=["left", "bottom", "radius", "density"],
    age=["survival", "short"],
    local=["scatter", "disagree", "supported", "fb"],
    parallax=["parallax"],
    stereo=["affine", "bias", "prop"],
)


def design(rows, keys):
    return np.stack([col(rows, k) for k in keys], 1)


def predict(train, test, keys):
    # All means, variances, coefficients and target levels come from other recordings.
    X = design(train, keys)
    Q = design(test, keys)
    mean = X.mean(0)
    sd = X.std(0)
    X = np.clip((X - mean) / sd, -3, 3)
    Q = np.clip((Q - mean) / sd, -3, 3)
    y = col(train, "future")
    n = len(y)
    beta = np.linalg.solve(
        X.T.dot(X) + np.eye(len(keys)) * n * 0.5, X.T.dot(y - y.mean())
    )
    return y.mean() + Q.dot(beta)


def transfer(rows):
    out = []
    for h in (20, 40):
        part = [r for r in rows if int(r["h"]) == h and np.isfinite(r["future"])]
        for branch in ("full", "klt"):
            for route in sorted(set(r["route"] for r in part if r["branch"] == branch)):
                train = [
                    r for r in part if r["branch"] == "klt" and r["route"] != route
                ]
                test = [
                    r for r in part if r["branch"] == branch and r["route"] == route
                ]
                truth = col(test, "future")
                features = dict(groups, all=sum(groups.values(), []))
                for name, keys in [("zero", []), ("mean", [])] + list(features.items()):
                    if not keys:
                        y = np.zeros(len(test)) + (
                            0 if name == "zero" else col(train, "future").mean()
                        )
                    else:
                        y = predict(
                            train,
                            test,
                            keys
                            if name in ("all", "motion")
                            else groups["motion"] + keys,
                        )
                    e = y - truth
                    out.append(
                        dict(
                            h=h,
                            branch=branch,
                            route=route,
                            features=name,
                            N=len(test),
                            mae=abs(e).mean(),
                            rmse=np.sqrt(np.mean(e**2)),
                            centered_rmse=e.std(),
                            correlation=np.corrcoef(truth, y)[0, 1] if keys else None,
                        )
                    )
    return out


if __name__ == "__main__":
    rows = labeled()
    save("labels", rows)
    rank = rankstats(rows)
    save("correlations", rank)
    out = transfer(rows)
    save("prediction", out)
    for branch in ("full", "klt"):
        for h in (20, 40):
            print(branch, h)
            for r in rank:
                if r["branch"] == branch and r["target"] == "future" and r["h"] == h:
                    print(
                        r["feature"],
                        round(r["rho"], 2),
                        round(r["partial"] or 0, 2),
                        r["positive"],
                    )
            for key in ["zero", "mean", *groups, "all"]:
                use = [
                    r
                    for r in out
                    if r["branch"] == branch and r["h"] == h and r["features"] == key
                ]
                print(
                    key,
                    np.round(
                        np.mean(
                            [
                                [r[k] for k in ("mae", "rmse", "centered_rmse")]
                                for r in use
                            ],
                            0,
                        ),
                        3,
                    ),
                )
