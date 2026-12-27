from stats import read, num, NAMES, save, np


def describe(rows):
    x = [r for r in rows if np.isfinite(float(r["truth"]))]
    t = num(x, "truth")
    best = np.fmin(abs(num(x, "step0") - t), abs(num(x, "step1") - t))
    ok = np.isfinite(num(x, "estimate"))
    e = abs(num(x, "estimate") - t)
    a = dict(
        N=len(x),
        two=sum(num(x, "groups") == 2),
        accepted=ok.sum(),
        one_mae=np.mean(abs(num(x, "one") - t)),
        majority_mae=np.mean(abs(num(x, "majority") - t)),
        estimate_mae=np.mean(e[ok]),
        one_same=np.mean(abs(num(x, "one") - t)[ok]),
        majority_same=np.mean(abs(num(x, "majority") - t)[ok]),
    )
    for tag, lim in [
        ("main", np.maximum(0.05, 0.3 * t)),
        ("strict", np.maximum(0.025, 0.15 * t)),
    ]:
        bad = best > lim
        a.update(
            {
                tag + "_" + key: v
                for key, v in dict(
                    no_candidate=bad.sum(),
                    caught=(bad & ~ok).sum(),
                    false_reject=(~bad & ~ok).sum(),
                    wrong_choose=(~bad & ok & (e > lim)).sum(),
                    wrong_accept=(ok & (e > lim)).sum(),
                    majority_bad=(abs(num(x, "majority") - t) > lim).sum(),
                    one_bad=(abs(num(x, "one") - t) > lim).sum(),
                ).items()
            }
        )
    return a


if __name__ == "__main__":
    data = read("audit")
    tab = []
    for seed in ["17", "3", "41"]:
        for n in NAMES:
            for rule in ("both", "individual"):
                rows = [
                    r
                    for r in data
                    if r["route"] == n and r["seed"] == seed and r["rule"] == rule
                ]
                a = describe(rows)
                print(
                    seed,
                    n,
                    rule,
                    *(
                        int(a[k])
                        for k in [
                            "N",
                            "accepted",
                            "main_no_candidate",
                            "main_caught",
                            "main_false_reject",
                            "main_wrong_accept",
                            "main_majority_bad",
                        ]
                    ),
                    round(float(a["majority_mae"]), 4),
                )
                tab.append(dict(route=n, seed=seed, rule=rule, **a))
    save("accuracy", tab)
    cases = read("pairs")
    parts = []
    for name in ["769", "805", "shadow", "other", "all"]:
        rows = [
            r
            for r in cases
            if r["packet"] == name
            or name == "all"
            or (
                name in ("shadow", "other")
                and (name == "shadow") == (r["packet"] in ["769", "805"])
            )
        ]
        for method in (
            "single",
            "one",
            "majority",
            "short",
            "closest",
            "estimate",
            "klt",
        ):
            e = abs(num(rows, method) - num(rows, "truth"))
            parts.append(
                dict(
                    subset=name,
                    model=method,
                    N=len(rows),
                    available=np.isfinite(e).sum(),
                    mean=np.nanmean(e),
                    median=np.nanmedian(e),
                    worst=np.nanmax(e),
                )
            )
    save("pairs_summary", parts)
    stress = read("stress")
    parts = []
    for name, f in sorted({(r["case"], r["fraction"]) for r in stress}):
        rows = [r for r in stress if r["case"] == name and r["fraction"] == f]
        e = abs(num(rows, "step") - num(rows, "truth"))
        parts.append(
            dict(
                case=name,
                fraction=f,
                N=len(rows),
                accepted=np.isfinite(e).sum(),
                correct=sum(e <= 0.05),
                wrong=sum(e > 0.05),
            )
        )
    save("stress_summary", parts)
