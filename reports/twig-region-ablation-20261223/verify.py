"""Convergence and diagnosis on the frames with large errors, post hoc."""

from experiment import *
from pipeline import save
from proposals import norm


def verify(n):
    a = load(n)
    aux, h, C, props = data(n)
    gt = norm(np.diff(np.load("inputs/" + n + "_truth.npy"), axis=0))
    v = dict(np.load("cache/" + n + "_results.npz"))
    dt = a["dt"]
    bad = abs(norm(v["regional"]) * dt - gt) > 0.05
    rows = []
    for i in np.flatnonzero(bad):
        old = norm(v["regional"][i])
        one = norm(v["regional_startH"][i])
        upd = solve(
            pair(a, i), a, n, i, C[i + 1], h[i], props[i], iters=60, extra=False
        )
        new = norm(upd["regional"])
        r = dict(
            scene=n,
            i=i,
            gt_mps=gt[i] / dt[i],
            speed=old,
            single=one,
            speed60=new,
            still_bad=abs(new * dt[i] - gt[i]) > 0.05,
            slow=old < 0.5 and gt[i] > dt[i],
        )
        rows.append(r)
    print(
        n,
        len(rows),
        sum(int(r["still_bad"]) for r in rows),
        sum(int(r["slow"]) for r in rows),
    )
    return rows


if __name__ == "__main__":
    save("failures", sum([verify(n) for n in NAMES], []))
