from evaluate import *
from anchor import forecast
from continuous import refine
from concurrent.futures import ProcessPoolExecutor


def control(n):
    a = load_modes(n)
    h0 = a["h0"] = forecast(a)
    gt = np.load("inputs/" + n + "_truth.npy")
    rows = []

    def add(tag, v, **kw):
        rows.append(dict(scene=n, method=tag, **kw, **metrics(a, gt, v)))

    add("forecast", h0, beta=0, fb=None, pick="raw")
    for beta in [1.0, 0.25]:
        for fb in [None, 2.0, 4.0, 6.0, 8.0]:
            for tag, kw in [
                ("H0", dict(share=1.0)),
                ("one", dict(greedy=True, share=0.5)),
                ("multi", dict(share=0.5)),
                ("lag1", dict(lag=1, share=0.5)),
                ("lag3", dict(lag=3, share=0.5)),
                ("chain", dict(lag=1)),
            ]:
                r = run(a, beta=beta, fallback=fb, **kw)
                add(tag, r["mean"], beta=beta, fb=fb, pick="mean")
        for s in [0.25, 0.10]:
            b = refine(a, h0, beta, s)
            for tag, kw in [("H0", dict(share=1.0)), ("lag1", dict(lag=1, share=0.5))]:
                r = run(b, beta=beta, fallback=4.0, sigma=s, **kw)
                add(tag + "_refine_" + str(s), r["mean"], beta=beta, fb=4, pick="mean")
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as p:
        save("controls", sum(p.map(control, NAMES), []))
