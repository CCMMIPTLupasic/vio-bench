from pipeline import load, pair, save
from belief import infer, modes, norm
from reference import camera
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import numpy as np


def predict(clip):
    d = np.load("inputs/" + clip + ".npz")
    assert d["offset"] == 1.5
    a = load("m3ed")
    k = dict(np.load("bank/m3ed.npz"))
    pick = np.load("bank/m3ed_pick.npy")
    ts = np.load("inputs/m3ed_imu.npz")["ts"]
    idx = abs(ts[:, None] - d["time"]).argmin(0)
    np.testing.assert_allclose(ts[idx], d["time"], rtol=0, atol=1e-8)
    assert (np.diff(idx) == 1).all()
    np.testing.assert_allclose(d["K"], a["K"])
    pts = d["points"]
    obs = d["obs"]
    start = pts[:, 0].astype(int)
    dest = np.full((len(pts), 31, 2), np.nan)
    z, j = obs[:, :2].astype(int).T
    dest[z, j - start[z]] = obs[:, 2:4]
    x, y = pts[:, 1:3].T
    side = (x < 185) | (x > 470)
    labels = np.select(
        [
            (y >= 245) & (abs(x - 330) < 0.38 * (y - 195)),
            side & (y >= 50) & (y < 200),
            side & (y >= 245),
        ],
        ["road", "trees", "low"],
        default="other",
    )
    K = a["K"]
    pp = K[:2, 2]
    f = np.diag(K)[:2]
    features = []
    for b, i in enumerate(idx[:-1]):
        t = modes(a, k, i, pick[i])
        if t is None:
            continue
        ix = np.flatnonzero((start == b) & (pts[:, 3] > 0) & np.isfinite(dest[:, 1, 0]))
        if len(ix) == 0:
            continue
        o = np.c_[pts[ix, 1:3], dest[ix, 1], pts[ix, 3]]
        m = infer("m3ed", a, i, t, o)
        # Decompose the first residual parallel and perpendicular to the epipolar line.
        q = np.c_[(o[:, :2] - pp) / f, np.ones(len(o))] @ a["R"][i].T
        ray = q + o[:, 4, None] * t[0]
        e = ray[:, :2] / ray[:, 2:] * f + pp - o[:, 2:4]
        line = np.cross(q, t[0])[:, :2] / f
        normal = line / np.maximum(norm(line)[:, None], 1e-8)
        cross = abs((e * normal).sum(1))
        along = abs(e[:, 0] * normal[:, 1] - e[:, 1] * normal[:, 0])
        short = pair(a, i)
        dist, ids = cKDTree(short[:, :2]).query(o[:, :2], k=12, distance_upper_bound=40)
        v = short[np.minimum(ids, len(short) - 1), 4]
        w = np.where(dist >= 8, np.exp(-0.5 * (dist / 20) ** 2), 0)
        agree = abs(v - o[:, 4, None]) * d["fxB"] <= 1 + 0.1 * o[:, 4, None] * d["fxB"]
        same = (1 + (w * agree).sum(1)) / (2 + w.sum(1))
        for j, u in enumerate(ix):
            features.append(
                dict(
                    clip=clip,
                    id=u,
                    frame=b,
                    zone=labels[u],
                    main=int(pts[u, 4]),
                    depth=1 / o[j, 4],
                    x=o[j, 0],
                    y=o[j, 1],
                    shift=norm(o[j, 2:4] - o[j, :2]),
                    now=m["now"][j, 0],
                    area=m["area"][j, 0],
                    exact=m["exact"][j, 0],
                    neighbors=m["neighbors"][j],
                    same=same[j],
                    cross=cross[j],
                    along=along[j],
                    residual=norm(e[j]),
                )
            )
    return features, d, dest


def evaluate(features, d, dest, bridge):
    R, p = camera(d, bridge)
    pts = d["points"]
    s = pts[:, 0].astype(int)
    K = d["K"]
    pp = K[:2, 2]
    f = np.diag(K)[:2]
    rays = np.c_[(pts[:, 1:3] - pp) / f, np.ones(len(pts))]
    rows = []
    for age in [3, 5]:
        end = np.minimum(s + age, len(p) - 1)
        q = (R[end].inv() * R[s]).apply(rays)
        h = R[end].inv().apply(p[s] - p[end])
        r = q + h * pts[:, 3, None]
        pred = r[:, :2] / np.maximum(0.001, r[:, 2:]) * f + pp
        visible = (
            (s + age < len(p))
            & (r[:, 2] > 0.1)
            & (pred > 9).all(1)
            & (pred < [631, 391]).all(1)
        )
        v = dest[:, age]
        e = norm(pred - v)
        line = np.cross(q, h)
        normal = line[:, :2] / f
        cross = abs(((v - pp) * normal).sum(1) + line[:, 2]) / np.maximum(
            1e-10, norm(normal)
        )
        for a in features:
            u = a["id"]
            if s[u] + age < len(p):
                rows.append(
                    dict(
                        **a,
                        view=int(visible[u]),
                        age=age,
                        survived=int(np.isfinite(e[u])),
                        error=e[u],
                        lateral=cross[u],
                        useful=int(e[u] <= 2),
                    )
                )
    return rows


def auc(x, y):
    y = y.astype(bool)
    n = y.sum()
    if n == 0 or n == len(y):
        return np.nan
    return (rankdata(x)[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def summarize(rows, bridge):
    stats = []
    curves = []
    for clip in ["both", "straight", "bend"]:
        for age in [3, 5]:
            for zone in ["all", "road", "trees", "low", "other"]:
                use = [
                    r
                    for r in rows
                    if (clip == "both" or r["clip"] == clip)
                    and r["age"] == age
                    and (zone == "all" or r["zone"] == zone)
                ]
                if not use:
                    continue

                def col(k):
                    return np.array([r[k] for r in use])

                ok = col("survived").astype(bool)
                good = col("useful")
                for label, mask in [
                    ("all", ok | ~ok),
                    ("now80", col("now") >= 0.8),
                    ("area80", col("area") >= 0.8),
                    ("exact80", col("exact") >= 0.8),
                    ("area_low", col("area") < 0.8),
                ]:
                    if not mask.sum():
                        continue
                    seen = mask & ok
                    stats.append(
                        dict(
                            bridge=bridge,
                            clip=clip,
                            age=age,
                            zone=zone,
                            rule=label,
                            N=mask.sum(),
                            survive=seen.sum(),
                            valid=good[mask].sum(),
                            retained=good[mask].sum() / max(1, good.sum()),
                            rate=good[mask].mean(),
                            cross_bad=sum(col("lateral")[seen] > 2),
                            along_only=sum(
                                (col("error")[seen] > 2) & (col("lateral")[seen] <= 2)
                            ),
                        )
                    )
                for key in [
                    "now",
                    "area",
                    "exact",
                    "same",
                    "neighbors",
                    "cross",
                    "along",
                    "residual",
                    "depth",
                ]:
                    score = col(key) * (
                        -1 if key in ["cross", "along", "residual", "depth"] else 1
                    )
                    curves.append(
                        dict(
                            bridge=bridge,
                            clip=clip,
                            age=age,
                            zone=zone,
                            key=key,
                            N=len(ok),
                            survival=auc(score, ok),
                            good=auc(score, good),
                            geometry=auc(score[ok], good[ok]),
                            lateral=auc(score[ok], col("lateral")[ok] <= 2),
                        )
                    )
    return stats, curves


if __name__ == "__main__":
    data = [predict(n) for n in ("straight", "bend")]
    tables = []
    perf = []
    for bridge in [True, False]:
        out = sum([evaluate(*args, bridge) for args in data], [])
        if bridge:
            save("tree_tracks", out)
        stats, curves = summarize([r for r in out if r["view"]], bridge)
        tables += stats
        perf += curves
    save("tree_summary", tables)
    save("tree_ranking", perf)
