from pipeline import *
from check import *


def run(args):
    n, seed = args
    a = load(n)
    out = []
    for rule in [False, True]:
        winner = np.full((len(a["dt"]), 3), np.nan)
        for i in range(len(winner)):
            o = pair(a, i)
            g = fit(o, a["K"], a["R"][i], fb(n), seed, keep_supported=rule)
            if g is None:
                continue
            h = prior(a, winner, i)
            _, r = decide(a, i, n, o, h, already=g)
            winner[i] = g.t[g.support.argmax()] + a["R"][i] @ a["lever"] - a["lever"]
            out.append(
                dict(
                    route=n,
                    seed=seed,
                    rule="individual" if rule else "both",
                    i=i,
                    **{
                        k: r[k]
                        for k in [
                            "groups",
                            "step0",
                            "step1",
                            "one",
                            "majority",
                            "status",
                            "estimate",
                        ]
                    },
                )
            )
        if rule and seed == 17:
            np.save("velocity/" + n + "_individual", winner)
    gt = np.load("inputs/" + n + "_truth.npy")
    for r in out:
        r["truth"] = gt[r["i"]]
    save(f"velocity/{n}_{seed}", out)
    print(n, seed, flush=True)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save(
            "audit",
            sum(pool.map(run, [(n, seed) for seed in [17, 3, 41] for n in NAMES]), []),
        )
