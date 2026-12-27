"""Ask whether an unselected velocity has independent held-out visual support."""

from pipeline import *
from mixture import design, refine, membership, density, loss
from concurrent.futures import ProcessPoolExecutor
import csv


def probe(a, n, i, o, h, train):
    if h is None or len(o) < 30:
        return None
    K, R, L = a["K"], a["R"][i], a["lever"]
    initial = h - R @ L + L
    A, b = design(o, K, R, fb(n))
    t, mass = refine(A[train], b[train], initial[None, :])
    # Motion hypothesis at the velocity prior fixed as start only. No temporal penalty.
    value = t[0] + R @ L - L
    labels, ll = membership(A, b, t, mass)
    voted = labels == 0
    cells = (o[:, :2] // [80, 80]).astype(int) @ [1, 8]
    validation = int(np.sum(voted & ~train))
    spread = len(np.unique(cells[voted]))
    strong = bool(voted.sum() >= 12 and validation >= 5 and spread >= 3)
    close = bool(norm(value - h) <= max(0.04, 0.35 * norm(h)))
    return dict(
        prior_step=norm(h),
        step=norm(value),
        votes=voted.sum(),
        validation=validation,
        cells=spread,
        close=int(close),
        support=int(strong),
        confirmed=int(strong and close),
    )


def run(n):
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
        g = fit(o, a["K"], a["R"][i], fb(n))
        cand = probe(a, n, i, o, h, g.train)
        for coeff in [1.0, 0.0, 0.5, 1.5, -1.0]:
            trial = cand if coeff == 1.0 else probe(a, n, i, o, coeff * h, g.train)
            out.append(dict(route=n, i=i, status=r["newstatus"], factor=coeff, **trial))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        save("probe", sum(pool.map(run, NAMES), []))
