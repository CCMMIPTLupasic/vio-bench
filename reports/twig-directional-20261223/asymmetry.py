from clips import *


def measure(n):
    a = dict(np.load("inputs/" + n + ".npz"))
    out = []
    for gate, steps in [(100, 24), (60, 48)]:
        g = Graph(a, gate=gate)
        for mode in ("protect_cross", "protect_along"):
            x, r = g.solve(mode, steps)
            out.append(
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
            np.save(f"paths/{n}_{gate}_{steps}_{mode}", x)
    print(n, flush=True)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("asymmetry", sum(pool.map(measure, NAMES), []))
