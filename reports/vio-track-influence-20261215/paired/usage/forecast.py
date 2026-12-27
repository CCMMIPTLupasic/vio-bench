"""Can earlier pixel revisions of a track predict a new geometric outlier?"""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / "vio-track-influence"))
from tools.track_influence.compare_scores import fit_predict
from tools.track_influence.core import epipolar_error
from tools.track_influence.study import association, auc, reference, write_csv


def ground_truth(root):
    times = {}
    for path in sorted((root / "inputs/m3ed").glob("*.npz")):
        with np.load(path) as a:
            start = json.loads(a["metadata_json"].item())["seed_span_first"]
            for f, t in enumerate(a["timestamps_s"], start):
                assert abs(times.setdefault(f, float(t)) - t) < 1e-8
    cal, gt, _ = reference(root, "m3ed")
    K = np.array([[cal["fx"], 0, cal["cx"]], [0, cal["fy"], cal["cy"]], [0, 0, 1.0]])
    R = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))
    poses = {}
    for f, t in times.items():
        if gt[0, 0] <= t < gt[-1, 0]:
            body = np.eye(4)
            body[:3, :3] = R(t).as_matrix()
            body[:3, 3] = association(gt, [t], max_gap=0.3)[0]
            poses[f] = body @ np.array(cal["T_imu_rect"])
    return times, poses, np.linalg.inv(K)


def history(track, t, packet):
    # Only observations available by packet, target itself excluded.
    vals = []
    for f in sorted(k for k in track if k < t):
        available = [(p, xy) for p, xy in track[f] if p <= packet]
        if len(available) < 2 or available[-1][1] is None:
            continue
        obs = [xy for p, xy in available if xy is not None]
        if len(obs) >= 2:
            vals.append(np.var(obs, axis=0, ddof=1).mean())
    return len(vals), sum(v / (1 + v) for v in vals) / (1 + len(vals))


def update_vector(track, t):
    # Previous packet ended two frames ago. The current packet revises that pixel.
    entries = track.get(t - 2, [])
    if len(entries) < 2 or entries[-2][0] != t - 2 or entries[-1][0] != t:
        return None
    old, new = entries[-2][1], entries[-1][1]
    if old is None or new is None:
        return None
    return new - old


def evaluate_vector(q, x, F, delta):
    # GT only assesses the projected distribution, never estimates an update.
    if delta is None:
        return {}
    line = F @ np.r_[q, 1.0]
    line = line / np.linalg.norm(line[:2])
    return dict(
        signed=float(line @ np.r_[x, 1.0]),
        projection=float(line[:2] @ delta),
        square=float(delta @ delta),
    )


def collect():
    times, poses, inv = ground_truth(here.parents[2] / "vio-gpu-session-20261211")
    data = []
    cache = {}
    queries = {}
    with zipfile.ZipFile(here.parent / "m3ed.zip") as z:
        for path in sorted(z.namelist()):
            if "/frame_" not in path:
                continue
            t = int(Path(path).stem.split("_")[-1]) - 1
            if t not in poses:
                continue
            with np.load(io.BytesIO(z.read(path))) as a:
                q = a["queries"][0]
                x = a["tracks"][0].astype(float)
                vis = a["visibility"][0] > 0.5
                conf = a["confidence"][0]
            begin = t + 1 - len(x)
            if begin < 0:
                continue
            source = begin + q[:, 0].astype(int)
            for s in np.unique(source):
                if s not in poses or s >= t:
                    continue
                idx = np.where(source == s)[0]
                assert len(idx) == 100
                rel = np.linalg.inv(poses[t]) @ poses[s]
                a, b, c = rel[:3, 3]
                if np.linalg.norm([a, b, c]) < 0.02:
                    continue
                F = (
                    inv.T
                    @ np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])
                    @ rel[:3, :3]
                    @ inv
                )
                e = epipolar_error(q[idx, 1:], x[-1, idx], F)
                for k, i in enumerate(idx):
                    pid = int(s * 100 + k)
                    assert np.array_equal(queries.setdefault(pid, q[i, 1:]), q[i, 1:])
                    track = cache.setdefault(pid, {})
                    assert t not in track
                    for frame in range(s + 1, t):
                        track.setdefault(frame, []).append(
                            (t, x[frame - begin, i] if vis[frame - begin, i] else None)
                        )
                    if vis[-1, i] and np.isfinite(e[k]):
                        n, risk = history(track, t, t)
                        past_count, past_risk = history(track, t, t - 1)
                        metrics = dict(signed=np.nan, projection=np.nan, square=np.nan)
                        metrics.update(
                            evaluate_vector(
                                q[i, 1:], x[-1, i], F, update_vector(track, t)
                            )
                        )
                        data.append(
                            dict(
                                **metrics,
                                pid=pid,
                                t=t,
                                s=s,
                                source_s=times[s],
                                target_s=times[t],
                                age=t - s,
                                ct3=1 - float(conf[-1, i]),
                                n=n,
                                risk=risk,
                                prior_n=past_count,
                                prior_risk=past_risk,
                                error=e[k],
                            )
                        )
                    track[t] = [(t, x[-1, i] if vis[-1, i] else None)]
    return data


def evaluate(x, key, threshold):
    y = x["error"] > threshold
    t = x["source_s"]
    ages = np.unique(x["age"])
    base = np.column_stack(
        [x["age"] == a for a in ages[1:]] + [np.log1p(x["ct3"] * 1e5)]
    )
    F = {
        "age_ct3": base,
        "with_history": np.column_stack([base, np.log1p(x[key] * 1e3)]),
    }
    pred = {k: np.full(len(x), np.nan) for k in F}
    folds = []
    for times in np.array_split(np.unique(t), 4):
        test = np.isin(t, times)
        train = (t < times.min() - 1.5) | (t > times.max() + 1.5)
        assert not np.intersect1d(x["pid"][test], x["pid"][train]).size
        for k, f in F.items():
            pred[k][test] = fit_predict(train, test, f, y)
        folds.append({k: auc(p[test], y[test]) for k, p in pred.items()})
    assert all(np.isfinite(p).all() for p in pred.values())
    result = dict(
        n=len(x),
        tracks=len(np.unique(x["pid"])),
        bad=int(y.sum()),
        auc_history=auc(x[key], y),
        auc_ct3=auc(x["ct3"], y),
        by_age={
            int(a): dict(
                n=int((x["age"] == a).sum()),
                bad=int(y[x["age"] == a].sum()),
                auc_history=auc(x[key][x["age"] == a], y[x["age"] == a]),
                auc_ct3=auc(x["ct3"][x["age"] == a], y[x["age"] == a]),
            )
            for a in ages
        },
        folds=folds,
        auc={k: auc(p, y) for k, p in pred.items()},
        brier={k: float(np.mean((p - y) ** 2)) for k, p in pred.items()},
    )
    block = np.floor(t / 2).astype(int)
    sets = [np.flatnonzero(block == i) for i in np.unique(block)]
    rng = np.random.default_rng(20261215)
    changes = []
    for _ in range(500):
        idx = np.concatenate([sets[i] for i in rng.integers(len(sets), size=len(sets))])
        if np.unique(y[idx]).size == 2:
            changes.append(
                auc(pred["with_history"][idx], y[idx])
                - auc(pred["age_ct3"][idx], y[idx])
            )
    result["ci_delta_fixed_predictions"] = np.percentile(changes, [2.5, 97.5]).tolist()
    return result


if __name__ == "__main__":
    rows = collect()
    write_csv(here / "fresh.csv", rows)
    x = np.genfromtxt(here / "fresh.csv", names=True, delimiter=",")
    out = dict(total=len(x))
    for k, n in [("risk", "n"), ("prior_risk", "prior_n")]:
        for th in [3, 1, 5]:
            a = evaluate(x[x[n] > 0], k, th)
            print(
                k,
                th,
                a["n"],
                a["auc_history"],
                a["auc_ct3"],
                a["auc"],
                a["ci_delta_fixed_predictions"],
                flush=True,
            )
            out[k + "_" + str(th)] = a
    (here / "fresh.json").write_text(json.dumps(out, indent=2, allow_nan=False))
