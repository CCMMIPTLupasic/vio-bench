"""Exploratory controls: matched total of nominal precisions over ages 1,3,5,7."""

from evaluate import save
from innovation import NAMES, np, predict


def experiment(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    raw = dict(np.load(f"features/{n}_robust.npz"))
    ref = raw["refdisp"]
    sel = (raw["age"] == 7) & np.isfinite(ref)
    ids = raw["pid"][sel]
    reference = ref[sel]
    rows = []
    for rule in ["base", "taper", "constant", "reverse"]:
        q = predict(a, rule=rule)
        lookup = np.full(len(a["source"]), -1)
        for k in range(4):
            age = 2 * k + 1
            lookup.fill(-1)
            use = q["age"] == age
            lookup[q["pid"][use]] = np.flatnonzero(use)
            ix = lookup[ids]
            assert min(ix) >= 0
            d = q["after"][ix]
            if rule == "base" and k == 3:
                np.testing.assert_allclose(d, raw["after"][sel])
            e = 100 * abs(reference / d - 1)
            rows.append(
                dict(
                    route=n,
                    model=rule,
                    age=age,
                    n=len(e),
                    median=np.median(e),
                    mean=e.mean(),
                    p90=np.percentile(e, 90),
                    bias=np.median(d - reference),
                    mad=np.median(abs(d - reference)),
                    wins=np.mean(e < 100 * abs(reference / raw["after"][sel] - 1)),
                )
            )
    return rows


if __name__ == "__main__":
    rows = sum([experiment(n) for n in NAMES], [])
    save("temper", rows)
    for names in [NAMES[:4], NAMES[4:]]:
        for model in ["base", "taper", "constant", "reverse"]:
            rr = [
                r
                for r in rows
                if r["age"] == 7 and r["route"] in names and r["model"] == model
            ]
            print(
                names[0],
                model,
                np.round([r["median"] for r in rr], 2),
                np.round(
                    [
                        np.mean([r[k] for r in rr])
                        for k in ("median", "mean", "p90", "wins")
                    ],
                    3,
                ),
            )
