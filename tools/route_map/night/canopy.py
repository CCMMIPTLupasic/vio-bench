"""Structural yaw updates at transitions between rows. No geographic heading required."""

import json

import numpy as np
from scipy.spatial.transform import Rotation
from tools.route_map.night.scoring import Scores
from tools.route_map.night.transfer import NAMES, P, body, load


def wrap(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


def correct(
    tr, ids, features, mode="return", gain=1.0, support=2, tolerance=3.0, threshold=0.2
):
    # Right-handed camera frame. Only horizontal yaw is constrained.
    orient = Rotation.from_quat(tr[:, 4:8])
    rays = np.c_[np.sin(features[:, 0]), np.zeros(len(ids)), np.cos(features[:, 0])]
    sight = orient[ids].apply(rays)
    forward = orient[ids].apply([0, 0, 1])
    phi = np.arctan2(sight[:, 0], sight[:, 2])
    current = 0.0
    anchor = None
    pending = []
    hist = []
    updates = []
    travel = 0.0
    last = None
    axis = None
    sign = 1
    trace = np.zeros(len(tr))
    for j, (i, f) in enumerate(zip(ids, features)):
        if j:
            travel += np.linalg.norm(tr[i, 1:4] - tr[ids[j - 1], 1:4])
        ok = f[1] >= threshold and f[4] > 0.07 and 0.4 < f[2] < 0.9
        if ok and last is not None and tr[i, 0] - last > 4:
            pending = []
        if ok:
            last = tr[i, 0]
            if anchor is None:
                if hist and abs(wrap(phi[j] - hist[-1][0])) > np.radians(6.0):
                    hist = []
                hist.append((phi[j], travel, f[2]))
                if len(hist) >= 5 and travel - hist[0][1] > 3:
                    anchor = hist[0][0] + np.median(
                        wrap(np.array([h[0] for h in hist]) - hist[0][0])
                    )
                    spacing = np.median([h[2] for h in hist])
                    axis = np.array([np.sin(anchor), 0, np.cos(anchor)])
            elif abs(f[2] - spacing) < spacing * 0.15 and abs(forward[j] @ axis) > 0.8:
                s = 1 if forward[j] @ axis > 0 else -1
                delta = wrap(anchor - phi[j])
                if abs(wrap(delta - current)) < np.radians(23):
                    if pending and (
                        s != pending[-1][0]
                        or abs(wrap(delta - pending[-1][1])) > np.radians(tolerance)
                    ):
                        pending = []
                    pending.append((s, delta, i))
                    if len(pending) >= support and (mode == "all" or s != sign):
                        ref = np.median([q[1] for q in pending[-support:]])
                        current += gain * wrap(ref - current)
                        updates.append(i)
                        sign = s
        trace[i : ids[j + 1] if j + 1 < len(ids) else len(tr)] = current
    out = tr.copy()
    # Do not rotate previously emitted positions. Apply an updated yaw only to future increments.
    rot = Rotation.from_rotvec(trace[:, None] * np.array([0.0, 1.0, 0.0]))
    out[:, 4:8] = (rot * orient).as_quat()
    out[1:, 1:4] = tr[0, 1:4] + rot[:-1].apply(np.diff(tr[:, 1:4], axis=0)).cumsum(0)
    return out, trace, updates


def study(n):
    tr, ids, K, T, off = load(n)
    s = Scores(n)
    f = np.load(P / (n + "_canopy.npz"))
    results = dict(base=s(s.tr))
    for method in ("brightness", "height"):
        for mode in ("return", "all"):
            for support in (1, 2, 3):
                y, r, updates = correct(tr, ids, f[method], mode, support=support)
                out = body(y, T) if updates else s.tr
                key = f"{method}_{mode}_{support}"
                results[key] = dict(
                    **s(out),
                    n=len(updates),
                    yaw=float(np.degrees(r[-1])),
                    first=int(updates[0]) if updates else None,
                )
                if updates and n == "rosario":
                    print(
                        key,
                        round(results[key]["ape"], 3),
                        round(results[key]["common"], 3),
                        round(results[key]["last"], 2),
                        len(updates),
                        updates[:1],
                        round(np.degrees(r[-1]), 2),
                    )
                if key == "brightness_return_2":
                    np.savez(P / (n + "_relock.npz"), out=out, angle=r, events=updates)
    return results


if __name__ == "__main__":
    results = {n: study(n) for n in NAMES}
    for n, r in results.items():
        print(n, r["brightness_return_2"]["n"], r["brightness_return_2"]["ape"])
    (P / "relock.json").write_text(json.dumps(results, indent=2))
