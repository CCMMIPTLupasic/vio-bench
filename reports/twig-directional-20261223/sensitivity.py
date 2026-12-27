from clips import Graph, score, save, np, NAMES, ProcessPoolExecutor


def check(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    rows = []
    for gate, steps in [(100, 48), (60, 24), (100, 96)]:
        g = Graph(a, gate=gate)
        for mode in ("base", "protect_cross", "protect_along"):
            x, r = g.solve(mode, steps)
            assert r["valid"] == sum(g.use)
            rows.append(
                dict(
                    route=n,
                    mode=mode,
                    gate=gate,
                    steps=steps,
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
        save("sensitivity", sum(pool.map(check, NAMES), []))
