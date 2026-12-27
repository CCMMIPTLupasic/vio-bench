from experiment import NAMES, Graph, ProcessPoolExecutor, csv, load, np, score


def task(n):
    a = load(n)
    results = []
    for rule in ["early_half", "source_half", "near_half"]:
        g = Graph(a)
        if rule != "source_half":
            g.stereo = dict(
                g.stereo,
                precision=g.stereo["precision"] * np.where(g.age <= 3, 0.5, 1.0),
            )
        if rule != "early_half":
            g.sd *= np.sqrt(2)
        x, r = g.solve(0, 96)
        assert r["valid"] == sum(g.use)
        for limit in [2, 8, 24, 96]:
            z = g.checkpoints.get(limit, x)
            results.append(dict(route=n, rule=rule, limit=limit, **score(a, g, z), **r))
        print(n, rule, round(results[-1]["ape"], 6), r["iters"], r["alpha"], flush=True)
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(task, NAMES), [])
    with open("adjacent.csv", "w") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
