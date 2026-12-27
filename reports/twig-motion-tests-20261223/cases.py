from pipeline import *
from previous import POLYGONS
import cv2


def margin(pkt, o):
    poly = np.asarray(POLYGONS[pkt], np.int32)
    return np.array([cv2.pointPolygonTest(poly, tuple(x), True) for x in o[:, 2:4]])


def scene(a, n, f, base, seed=17, keep=False):
    z = np.load(f)
    i = int(z["i"])
    ct = z["ct"]
    lk = pair(a, i)
    h = prior(a, base, i)
    old = prior(a, np.load("velocity/" + n + ".npy"), i)
    pkt, k = map(int, f.stem.split("_")[1:])
    g, r = decide(a, i, n, ct, h, seed, lk, keep=keep)
    single_fit = steps(a, i, single(ct, a["K"], a["R"][i])) if len(ct) >= 12 else np.nan
    _, original = decide(a, i, n, ct, old, seed, lk, already=g)
    _, no_short = decide(a, i, n, ct, h, seed, None, already=g)
    record = dict(
        old=original["estimate"],
        oldstatus=original["status"],
        no_short=no_short["estimate"],
        route=n,
        packet=pkt,
        k=k,
        i=i,
        seed=seed,
        single=single_fit,
        klt=norm(base[i]),
        **r,
    )
    record["truth"] = np.load("inputs/" + n + "_truth.npy")[i]
    return record, g, ct, lk, h


def score(record, g, ct):
    d = margin(record["packet"], ct)
    # Label near-zero solution by magnitude only for polygon comparison.
    slow = int(record["step1"] < record["step0"])
    rows = []
    for region, m in [("inside", d > 12), ("edge", abs(d) <= 12), ("outside", d < -12)]:
        for fold, part in [("all", np.ones(len(ct), bool)), ("validation", ~g.train)]:
            use = m & part
            rows.append(
                dict(
                    packet=record["packet"],
                    region=region,
                    fold=fold,
                    N=use.sum(),
                    slow=sum(use & (g.label == slow)),
                    fast=sum(use & (g.label == 1 - slow)),
                    undecided=sum(use & (g.label < 0)),
                )
            )
    return rows


def stress(a, r, ct, lk, h, keep=False):
    i = r["i"]
    pkt = r["packet"]
    n = r["route"]
    rng = np.random.default_rng(20261223 + pkt)

    def scramble(o):
        x = o.copy()
        x[:, 2:4] = rng.permutation(x[:, 2:4])
        return x

    def stand(o):
        x = o.copy()
        q = (
            np.c_[(o[:, :2] - a["K"][:2, 2]) / np.diag(a["K"])[:2], np.ones(len(o))]
            @ a["R"][i].T
        )
        q += o[:, 4, None] * (a["lever"] - a["R"][i] @ a["lever"])
        x[:, 2:4] = (
            q[:, :2] / q[:, 2:] * np.diag(a["K"])[:2]
            + a["K"][:2, 2]
            + rng.normal(0, 0.35, (len(x), 2))
        )
        return x

    out = []

    def case(name, main, short, history, seed, fraction):
        g, rec = decide(a, i, n, main, history, seed, short, keep=keep)
        out.append(
            dict(
                pkt=pkt,
                case=name,
                seed=seed,
                fraction=fraction,
                main=len(main),
                klt_n=len(short),
                modes=len(g.t) if g else 0,
                status=rec["status"] if rec else "too_few",
                step=rec["estimate"] if rec else np.nan,
                history=norm(history) if history is not None else np.nan,
                truth=r["truth"] if not name.startswith("stop") else 0.0,
            )
        )

    # Manual labels are exclusive to this destructive control on copies.
    m = margin(pkt, ct) >= -12
    w = margin(pkt, lk) >= -12
    for seed in range(30):
        case("shadow_ct", ct[m], lk, h, seed, 0.0)
        case("shadow_both", ct[m], lk[w], h, seed, 0.0)
        case("shadow_no_history", ct[m], lk[w], None, seed, 0.0)
        case("shadow_stale", ct[m], lk[w], np.zeros(3), seed, 0.0)
        case("scramble", scramble(ct), scramble(lk), h, seed, 0.0)
        u, v = stand(ct), stand(lk)
        case("stop", u, v, np.zeros(3), seed, 1.0)
        case("stop_abrupt", u, v, h, seed, 1.0)
        ids = rng.permutation(np.flatnonzero(~m))
        for fraction in [0.1, 0.25, 0.5, 1.0]:
            sub = np.r_[np.flatnonzero(m), ids[: round(fraction * len(ids))]]
            case("restore", ct[sub], lk, h, seed, fraction)
    return out


if __name__ == "__main__":
    rows = []
    polys = []
    tests = []
    splits = []
    for n in ("winter", "summer"):
        a = load(n)
        base = np.load("velocity/" + n + "_winner.npy")
        for f in sorted(Path("inputs").glob(n + "_*.npz")):
            r, g, ct, lk, h = scene(a, n, f, base)
            rows.append(r)
            if r["packet"] in POLYGONS and r["k"] == 10:
                polys += score(r, g, ct)
                np.savez_compressed(
                    f"labels{r['packet']}", label=g.label, train=g.train, t=g.t
                )
                tests += stress(a, r, ct, lk, h)
            for seed in range(30):
                splits.append(scene(a, n, f, base, seed)[0])
    save("pairs", rows)
    save("polygons", polys)
    save("stress", tests)
    save("splits", splits)
