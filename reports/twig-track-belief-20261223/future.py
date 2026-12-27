"""Transfer a useful-track forecast between two clips of one sequence."""

from tree import predict, evaluate, auc
from pipeline import save
from scipy.special import expit
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import numpy as np


def locals_at_birth(features, d, dest):
    pts = d["points"]
    byid = {r["id"]: r for r in features}
    for b in np.unique(pts[:, 0]):
        ids = np.flatnonzero((pts[:, 0] == b) & (pts[:, 4] == 0))
        if not len(ids):
            continue
        tree = cKDTree(pts[ids, 1:3])
        for r in features:
            if r["frame"] != b or not r["main"]:
                continue
            u = r["id"]
            dist, ix = tree.query(pts[u, 1:3], k=12, distance_upper_bound=60)
            js = ids[ix[(dist >= 8) & (dist < 60)]]
            present = [byid[v] for v in js if v in byid]
            r["off_x"] = abs(r["x"] - 320)
            r["off_y"] = abs(r["y"] - 200)
            r["density"] = len(js)
            r["valid_depth"] = (1 + (pts[js, 3] > 0).sum()) / (2 + len(js))
            r["tracked"] = (1 + np.isfinite(dest[js, 1, 0]).sum()) / (2 + len(js))
            r["support"] = (1 + sum(v["residual"] < 1 for v in present)) / (
                2 + len(present)
            )
            r["mederr"] = (
                np.median([v["residual"] for v in present]) if present else 1.0
            )
            r["coherent"] = (
                1
                + sum(
                    abs(1 / v["depth"] - 1 / r["depth"]) * d["fxB"] <= 1.0
                    for v in present
                )
            ) / (2 + len(present))
    return [r for r in features if r["main"] and "density" in r]


def logistic(x, y, test):
    mu = x.mean(0)
    sd = np.maximum(x.std(0), 1e-5)
    X = np.c_[np.ones(len(x)), (x - mu) / sd]
    Z = np.c_[np.ones(len(test)), (test - mu) / sd]

    def cost(w):
        s = np.einsum("ij,j->i", X, w)
        return np.sum(np.logaddexp(0, s) - s * y) + 0.5 * w @ w, np.einsum(
            "ij,i->j", X, expit(s) - y
        ) + w

    opt = minimize(cost, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True)
    assert opt.success
    return expit(np.einsum("ij,j->i", Z, opt.x))


def predict_cross(rows, keys, shuffled=False):
    col = lambda k: np.array([r[k] for r in rows])
    x = np.log1p(np.stack([col(k) for k in keys], axis=1))
    ok = col("survived").astype(bool)
    use = col("useful")
    out = np.zeros((len(x), 2))
    rng = np.random.default_rng(42)
    for clip in ["straight", "bend"]:
        test = col("clip") == clip
        train = ~test
        if shuffled:
            for mask in [train, test]:
                x[mask, -6:] = rng.permutation(x[mask, -6:])
        out[test, 0] = logistic(x[train], ok[train], x[test])
        out[test, 1] = logistic(x[train & ok], use[train & ok], x[test])
    return out.prod(1), out


def test(rows, age, bridge):
    own = ["residual", "cross", "along", "depth", "shift", "x", "y"]
    area = own + ["density", "valid_depth", "tracked", "support", "mederr", "coherent"]
    methods = [
        ("residual", ["residual"]),
        ("location", ["x", "y", "off_x", "off_y"]),
        ("geometry", own[:-2]),
        ("geometry_local", own[:-2] + area[-6:]),
        ("own", own),
        ("local", area),
        ("shuffled", area),
    ]

    def col(k):
        return np.array([r[k] for r in rows])

    scores = {}
    for m, keys in methods:
        v, parts = predict_cross(rows, keys, m == "shuffled")
        scores[m] = v
        for r, p, components in zip(rows, v, parts):
            r[m + "_score"] = p
            if m == "local":
                r["p_stay"], r["p_pixel"] = components
    metrics = []
    for clip in ["both", "straight", "bend"]:
        mask = (col("clip") == clip) if clip != "both" else np.ones(len(rows), bool)
        y = col("useful")[mask]
        frames = np.array([r["frame"] + 100 * (r["clip"] == "bend") for r in rows])[
            mask
        ]
        for m, v in scores.items():
            p = v[mask]
            ids = []
            for b in np.unique(frames):
                f = np.flatnonzero(frames == b)
                ids.extend(f[np.argsort(-p[f], kind="stable")[: max(1, len(f) // 4)]])
            metrics.append(
                dict(
                    bridge=bridge,
                    clip=clip,
                    age=age,
                    model=m,
                    N=len(p),
                    useful=y.sum(),
                    auc=auc(p, y),
                    brier=np.mean((p - y) ** 2),
                    topN=len(ids),
                    topgood=y[ids].sum(),
                    precision=y[ids].mean(),
                )
            )
    return metrics


if __name__ == "__main__":
    data = []
    for n in ("straight", "bend"):
        features, d, dest = predict(n)
        data.append((locals_at_birth(features, d, dest), d, dest))
    out = []
    stats = []
    for bridge in [True, False]:
        for age in (3, 5):
            rows = [
                r for args in data for r in evaluate(*args, bridge) if r["age"] == age
            ]
            stats += test(rows, age, bridge)
            if bridge:
                out += rows
    save("future", out)
    save("transfer", stats)
