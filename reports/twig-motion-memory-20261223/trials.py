from evaluate import *
from anchor import forecast
from concurrent.futures import ProcessPoolExecutor


def trial(n):
    a = load_modes(n)
    a["h0"] = forecast(a)
    gt = np.load("inputs/" + n + "_truth.npy")
    rows = []
    for beta in [0.25, 0.5, 1.0]:
        for fb in [None, 4.0]:
            for share, tag, kw in [
                (1, "H0", {}),
                (0.5, "one", dict(greedy=True)),
                (0.5, "multi", {}),
                (0.5, "lag1", dict(lag=1)),
                (0.5, "lag3", dict(lag=3)),
                (0, "chain", dict(lag=3)),
            ]:
                r = run(a, beta=beta, share=share, fallback=fb, **kw)
                for pick in ["map", "mean"]:
                    rows.append(
                        dict(
                            scene=n,
                            beta=beta,
                            fallback=fb,
                            method=tag,
                            pick=pick,
                            **metrics(a, gt, r[pick]),
                        )
                    )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        save("trials", sum(p.map(trial, NAMES), []))
