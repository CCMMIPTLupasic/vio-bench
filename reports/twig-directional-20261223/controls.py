from clips import *


def check(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    rows = []
    for gate, steps, age in [(100, 24, 9), (60, 48, 9), (100, 24, 4)]:
        g = Graph(a, max_age=age, gate=gate)
        for mode in ["base", "split", "only5"] if age == 9 else ["base"]:
            x, r = g.solve(mode, steps)
            rows.append(
                dict(
                    route=n,
                    mode=mode,
                    gate=gate,
                    steps=steps,
                    age=age,
                    total=len(g.i),
                    **score(a, g, x),
                    **r,
                )
            )
    print(n, flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("controls", sum(pool.map(check, NAMES), []))
