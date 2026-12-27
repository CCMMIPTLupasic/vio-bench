"""Audit whether the second motion was overlooked by sampling, or lacks held-out support."""

from pipeline import *
from mixture import design, refine, membership
import csv


def evaluate(n):
    a = load(n)
    history = np.load("velocity/" + n + "_winner.npy")
    with open("velocity/" + n + ".csv") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r["newstatus"] == "ok":
            continue
        i = int(r["i"])
        o = pair(a, i)
        h = prior(a, history, i)
        if h is None:
            continue
        R = a["R"][i]
        L = a["lever"]
        g = fit(o, a["K"], R, fb(n))
        A, b = design(o, a["K"], R, fb(n))
        train = g.train
        t, mass = refine(A[train], b[train], np.array([np.zeros(3), h]) + L - R @ L)
        labels, ll = membership(A[~train], b[~train], t, mass)
        _, l0 = membership(A[~train], b[~train], g.t, np.r_[g.mass, 1.0 - g.mass.sum()])
        gain = sum(ll - l0)
        count = np.bincount(labels[labels >= 0], minlength=2)
        penalty = 2 * np.log(len(ll)) if len(g.t) == 1 else 0
        displacements = t + R @ L - L
        dist = norm(displacements - h)
        plausible = dist <= max(0.04, 0.35 * norm(h))
        accepted = gain > penalty and count.min() >= 5 and plausible.sum() == 1
        out.append(
            dict(
                route=n,
                i=i,
                accepted=int(accepted),
                proposed=norm(displacements[dist.argmin()]),
                gain=gain,
                baseline_count=len(g.t),
                count0=count[0],
                count1=count[1],
                step0=norm(displacements[0]),
                step1=norm(displacements[1]),
            )
        )
    return out


if __name__ == "__main__":
    save("proposal", sum(map(evaluate, NAMES), []))
