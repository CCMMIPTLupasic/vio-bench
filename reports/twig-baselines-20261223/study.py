from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
from model import (
    motion,
    setup,
    estimates,
    norm,
    project,
    triangulate,
    transport,
    mean_valid,
)
from reference import camera
import csv


def save(path, rows):
    with open(path + ".csv", "w") as fp:
        w = csv.DictWriter(fp, rows[0])
        w.writeheader()
        w.writerows(rows)


def scores(q, h, y, d, f, anchors):
    fit = triangulate(q, h, y, f)
    err = norm(y - project(q, h, fit, f))
    s = {"shape": -np.sqrt((err**2).mean(1))}
    for name, value in anchors.items():
        s[name] = np.abs(value - d) - np.abs(value - fit)
    return s


def interventions(b, delta):
    q, h, d, y, f = [b[k] for k in ("q", "h", "d", "y", "f")]
    n = len(d)
    age = q.shape[1]
    t = np.arange(1, age + 1)[None, :, None] / age
    base = project(q, h, d, f)
    ok = (d > delta + 0.5) & (
        (q[:, :, 2] + h[:, :, 2] * (d[:, None] + delta)) > 0.15
    ).all(1)
    for sign in (-1, 1):
        diff = base - project(q, h, d + sign * delta, f)
        ok &= norm(diff[:, -1]) >= 1
    # Compare both signs on identical source IDs. The motion and all KLT support are frozen.
    anchors = dict(plane=b["plane"], short=b["short"], repeat=b["rep"], common=b["rep"])
    z = {}
    control = scores(q, h, y, d, f, anchors)
    for sign in (-1, 1):
        measured = d + sign * delta
        diff = base - project(q, h, measured, f)
        assert np.allclose((y - project(q, h, measured, f))[ok], (y + diff - base)[ok])
        biased = mean_valid(
            transport(
                np.where(b["D"] > 0, b["D"] + sign * delta, 0.0), q[:, :, 2], h[:, :, 2]
            )
        )
        end = diff[:, -1:]
        tests = {
            "depth": (y, measured),
            "parallel": (y + t * end, d),
            "exact": (y + diff, d),
            "late": (y + np.maximum(2 * t - 1, 0) * end, d),
            "cross": (y + t * end[:, :, [1, 0]] * [1, -1], d),
        }
        for name, (u, v) in tests.items():
            a = anchors if name != "depth" else dict(anchors, common=biased)
            allscores = scores(q, h, u, v, f, a)
            for k, value in allscores.items():
                z.setdefault((name, k), []).append(value)
    result = []
    restrict = (
        ok
        & np.isfinite(b["plane"] + b["short"] + b["rep"])
        & np.isfinite(np.stack(z["depth", "common"], 1)).all(1)
    )
    for group, mask in [("available", ok), ("matched", restrict)]:
        for k in sorted(anchors.keys() | {"shape"}):
            for name in ["parallel", "exact", "late", "cross"]:
                e = np.stack(z["depth", k], 1)
                w = np.stack(z[name, k], 1)
                valid = mask & np.isfinite(e + w).all(1)
                if valid.sum() < 1:
                    continue
                xx = e[valid].ravel()
                yy = w[valid].ravel()
                m = len(xx)
                rank = rankdata(np.r_[xx, yy])[:m]
                auc = (rank.sum() - m * (m + 1) / 2) / (m * m)
                result.append(
                    dict(
                        group=group,
                        method=k,
                        drift=name,
                        delta=delta,
                        eligible=ok.sum(),
                        N=valid.sum(),
                        auc=auc,
                        depth_ok=(xx > 0).mean() if k != "shape" else np.nan,
                        drift_ok=(yy < 0).mean() if k != "shape" else np.nan,
                        unmodified=(control[k][valid] > 0).mean()
                        if k != "shape"
                        else np.nan,
                    )
                )
    return result


def lidar(z, N):
    r = np.full(N, np.nan)
    if "patch" in z:
        D = z["patch"].astype(float)
        stable = ((D > 0).sum(1) >= 5) & (
            D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1)
        )
        r[z["ids"][stable]] = np.nanmedian(
            np.where(D[stable] > 0, D[stable], np.nan), 1
        )
    return np.where((r > 0.025) & (r < 1), r, np.nan)


def evaluate(a, b, pred, z, age):
    ids = b["ids"]
    p = a["points"]
    K = a["K"]
    f = K[0, 0]
    c = K[:2, 2]
    true = lidar(z, len(p))[ids] * float(a["fxB"])
    # Reference orientation and positions for evaluation only.
    R, P = camera(dict(a, gt=z["gt"]))
    s = p[ids, 0].astype(int)
    t = np.minimum(s + age + 2, len(P) - 1)
    q = (R[t].inv() * R[s]).apply(np.c_[(p[ids, 1:3] - c) / f, np.ones(len(ids))])
    h = R[t].inv().apply(P[s] - P[t]) / float(a["fxB"])
    i, j = a["obs"][:, :2].astype(int).T
    target = np.full((len(p), 2), np.nan)
    take = j - p[i, 0] == age + 2
    target[i[take]] = a["obs"][take, 2:4] - c
    y = target[ids]
    x = p[ids, 1]
    v = p[ids, 2]
    road = (v >= 245) & (np.abs(x - 330) < 0.38 * (v - 195))
    out = dict(
        id=ids,
        frame=s,
        road=road.astype(int),
        truth=true,
        plane=b["plane"],
        near=b["short"],
        again=b["rep"],
        nrep=np.isfinite(b["reps"]).sum(1),
        neighbors=b["count"],
    )
    for m, d in pred.items():
        out["d_" + m] = d
        out["e_" + m] = norm(project(q[:, None], h[:, None], d, f)[:, 0] - y)
    return out


def run(filename):
    n, r = filename.stem.split("-")
    a = dict(np.load(filename))
    rt = motion(a)
    out = []
    stress = []
    for age in [2, 4, 6]:
        b = setup(a, age, rt)
        ids = b["ids"]
        if not len(ids):
            continue
        pred = estimates(b)
        if age in (4, 6):
            for delta in [0.5, 1.0]:
                stress.extend(
                    dict(clip=n, part=r, age=age, **v) for v in interventions(b, delta)
                )
        with np.load("inputs/" + filename.stem + "_truth.npz") as z:
            ev = evaluate(a, b, pred, z, age)
        np.savez_compressed("calc/" + filename.stem + str(age), **ev)
        out.append(
            dict(
                clip=n,
                part=r,
                age=age,
                N=len(ids),
                plane=np.isfinite(b["plane"]).sum(),
                short=np.isfinite(b["short"]).sum(),
                repeat=np.isfinite(b["rep"]).sum(),
                lidar=np.isfinite(ev["truth"]).sum(),
                future=np.isfinite(ev["e_stereo"]).sum(),
                skip=(~np.isfinite(rt[1][:, 0])).sum(),
            )
        )
    print(filename.stem, flush=True)
    return out, stress


if __name__ == "__main__":
    Path("calc").mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        results = list(
            pool.map(
                run,
                sorted(
                    p for p in Path("inputs").glob("*.npz") if "_truth" not in p.stem
                ),
            )
        )
    save("inventory", sum([r for r, _ in results], []))
    save("injected", sum([r for _, r in results], []))
