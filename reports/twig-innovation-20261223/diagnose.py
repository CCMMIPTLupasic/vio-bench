"""Controls at fixed frame pair and independent stereo-depth checks."""

from evaluate import NAMES, metrics, np, save


def auc(y, p):
    return metrics(y, p)["auc"]


def within(n):
    z = dict(np.load("predictions/" + n + ".npz"))
    y = z["y"]
    pair = z["t"] * 10 + z["age"]
    out = []
    for name in [
        "age",
        "axes",
        "depth",
        "age_available",
        "age_klt",
        "simple",
        "both",
        "full",
    ]:
        p = z[name]
        numer = 0
        total = 0
        for g in np.unique(pair):
            keep = g == pair
            count = int(y[keep].sum())
            pairs = count * (keep.sum() - count)
            if not pairs:
                continue
            numer += pairs * auc(y[keep], p[keep])
            total += pairs
        out.append(
            dict(
                route=n,
                model=name,
                n=len(y),
                pairs=total,
                within_pair_auc=numer / total,
                **{k: v for k, v in metrics(y, p).items() if k != "n"},
            )
        )
    return out


def depth(n):
    a = dict(np.load("features/" + n + "_robust.npz"))
    out = []
    counts = []
    cal = []
    for age in [1, 3, 5, 7]:
        ix = (a["age"] == age) & np.isfinite(a["refdisp"])
        assert len(np.unique(a["pid"][ix])) == ix.sum()
        for k in ["disp", "old", "after"]:
            e = 100 * abs(a["refdisp"][ix] / a[k][ix] - 1)
            out.append(
                dict(
                    route=n,
                    age=age,
                    model=k,
                    n=len(e),
                    median=np.median(e),
                    p90=np.percentile(e, 90),
                    mean=e.mean(),
                    improved=np.mean(
                        e < 100 * abs(a["refdisp"][ix] / a["old"][ix] - 1)
                    ),
                )
            )
    ok = a["valid"] & a["visible"]
    for label, idx in [
        ("missing", a["lk_missing"]),
        ("agree", ~a["lk_missing"] & (a["lk"] < 1)),
        ("differ", ~a["lk_missing"] & (a["lk"] >= 1)),
    ]:
        for age in [0, 1, 3, 5, 7]:
            ix = idx & ok & ((age == 0) | (a["age"] == age))
            if ix.any():
                counts.append(
                    dict(
                        route=n,
                        klt=label,
                        age=age,
                        n=ix.sum(),
                        errors=(a["epi"][ix] > 2).sum(),
                        risk=np.mean(a["epi"][ix] > 2),
                    )
                )
    # Does the correction still predict a bad next link among small post-fit residuals?
    z = np.load("predictions/" + n + ".npz")
    np.testing.assert_array_equal(z["pid"], a["pid"][ok])
    np.testing.assert_array_equal(z["t"], a["t"][ok])
    for step in [False, True]:
        ix = (a["post"][ok] < 1) & ((a["step"][ok] >= 0.25) == step)
        if ix.any():
            cal.append(
                dict(
                    route=n,
                    large_step=step,
                    n=ix.sum(),
                    actual=z["y"][ix].mean(),
                    pred_axes=z["axes"][ix].mean(),
                    pred_depth=z["depth"][ix].mean(),
                    pred_simple=z["simple"][ix].mean(),
                )
            )
    return out, counts, cal


if __name__ == "__main__":
    save("within", sum((within(n) for n in NAMES), []))
    result = [depth(n) for n in NAMES]
    for name, rows in zip(["lidar", "klt", "small_post"], zip(*result)):
        save(name, sum(rows, []))
