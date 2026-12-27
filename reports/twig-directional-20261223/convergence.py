from clips import Graph, score, save, np, NAMES, ProcessPoolExecutor


def check(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    g = Graph(a)
    rows = []
    for mode in ("base", "protect_cross", "split"):
        x, r = g.solve(mode, 256)
        assert r["valid"] == sum(g.use)
        rows.append(
            dict(
                route=n,
                mode=mode,
                gate=100,
                steps=256,
                age=9,
                total=len(g.i),
                **score(a, g, x),
                **r,
            )
        )
    print(n, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("convergence", sum(pool.map(check, NAMES[::-1]), []))
