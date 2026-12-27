from experiment import NAMES, Graph, ProcessPoolExecutor, csv, load, np, score


def variant(a, rule):
    meta = a["meta"][a["rho"] > 0]
    age = meta["target"] - meta["source"]
    td = a["stereo"].copy()
    if rule == "early":
        scale = np.where(age <= 3, 2.0, 1.0)
    elif rule == "all":
        scale = np.full(len(age), 2.0)
    elif rule == "late":
        scale = np.where(age > 3, 2.0, 1.0)
    elif rule == "decay":
        scale = 1.0 / age
    else:
        raise ValueError(rule)
    td["precision"] = td["precision"] * scale
    return dict(a, stereo=td)


def task(n):
    a = load(n)
    results = []
    for rule in ["early", "all", "late", "decay"]:
        g = Graph(variant(a, rule))
        x, r = g.solve(0, 48)
        assert r["valid"] == sum(g.use)
        for limit in [2, 8, 24, 48]:
            z = g.checkpoints.get(limit, x)
            results.append(dict(route=n, rule=rule, limit=limit, **score(a, g, z), **r))
        print(n, rule, round(results[-1]["ape"], 6), r["iters"], r["alpha"], flush=True)
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(task, NAMES), [])
    with open("comparison.csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
