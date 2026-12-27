from rolling import NAMES, ProcessPoolExecutor, SimpleNamespace, np, save, score, solve


def task(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    results = []
    for mode in ("uniform", "source_only", "repeats_only"):
        p, failed, total = solve(n, a, mode, 2)
        r = score(
            a, SimpleNamespace(time=a["time"], unpack=lambda x: (x, None, None)), p
        )
        print(n, mode, round(r["ape"], 6), failed, flush=True)
        results.append(
            dict(route=n, mode=mode, steps=2, failed=failed, observations=total, **r)
        )
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("controls", sum(pool.map(task, NAMES), []))
