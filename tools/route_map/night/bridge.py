"""Continuous camera-only extension for Park. This deliberately does not emulate TWIG."""

import json
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.evaluate import get_align, matched, rmse, sensor
from tools.route_map.fusion import qualified
from tools.route_map.mapper import camera_to_body, frames_to_camera, pose_estimate, rays
from tools.route_map.night.heading import Config, PoseFeedback
from tools.route_map.night.terra import P
from tools.route_map.track import follow


def frame(i, old, extra):
    f = old if str(i) + ".jpg" in old.NameToInfo else extra
    return tuple(
        cv2.imdecode(np.frombuffer(f.read(str(i) + ext), "B"), flag)
        for ext, flag in [(".jpg", 0), (".png", -1)]
    )


def move(source, target, K):
    a, d = source
    b, _ = target
    im = np.zeros_like(a)
    im[::3, ::3] = ((d > 400) & (d < 6666)).astype("B")
    pts = cv2.goodFeaturesToTrack(a, 900, 0.003, 8, mask=im, blockSize=5)
    if pts is None or len(pts) < 20:
        return None
    uv = pts[:, 0, :]
    dst, g = follow(a, b, uv)
    u = uv[g]
    v = dst[g]
    x, y = u.astype(int).T
    depth = 4000.0 / d[y // 3, x // 3]
    xyz = rays(u, K) * depth[:, None]
    sol = pose_estimate(xyz, v, K)
    if sol is None:
        return None
    r, c, ids, e = sol
    if len(ids) < 25 or len(ids) < 0.3 * len(u) or np.median(e) > 1.5:
        return None
    return r, c, len(ids), len(u), np.median(e)


def extract():
    z = np.load("park_cam.npz")
    tr = np.loadtxt("park_balancedpace.txt")[:, :8]
    r, p = frames_to_camera(tr[[3896]], z["T"])
    r = r[0]
    p = p[0]
    poses = []
    stats = []
    with ZipFile("park_images.zip") as old, ZipFile("tail_images.zip") as extra:
        prev = frame(3896, old, extra)
        for i, ns in np.loadtxt("park_tail.txt", dtype="int64"):
            cv2.setRNGSeed(int(i))
            cur = frame(i, old, extra)
            start = perf_counter()
            measurement = move(prev, cur, z["K"])
            if measurement is None:
                raise RuntimeError("No valid relative pose at " + str(i))
            R, x, *diag = measurement
            p = p + r @ x
            r = r @ R
            poses.append(np.r_[ns * 1.0e-9, camera_to_body(r, p, z["T"])])
            stats.append([*diag, np.linalg.norm(x), perf_counter() - start])
            prev = cur
    np.savez(P / "local.npz", poses=poses, stats=stats)
    print(np.percentile(stats, [0, 50, 95, 100], axis=0))


def correct(poses, rows, stride=3, latency=0.2, config=Config(gain=0.2)):
    sys = PoseFeedback(config)
    result = []
    diag = []
    j = 0
    for i, x in enumerate(poses):
        while j < len(rows) and rows[j, 2] + latency <= x[0]:
            sys.push(poses[j], rows[j], x[0])
            j += stride
        result.append(sys.advance(x))
        diag.append([sys.n, sys.nr])
    return np.array(result), np.array(diag)


def evaluate():
    tr, gt, l, R, b = get_align("park")
    z = np.load(P / "local.npz")
    x = z["poses"]
    rows = np.load("tail.npz")["out"]
    assert np.array_equal(x[:, 0], rows[:, 2])
    ids, truth = matched(gt[gt[:, 0] >= x[0, 0]], x[:, 0])
    data = {"ids": ids, "truth": truth}
    results = {}
    for s in [0, 1, 3, 5, 8, 10]:
        if s == 0:
            y = x
            d = np.zeros((len(y), 2))
        else:
            y, d = correct(x, rows, s)
        a = np.einsum("ij,jk->ik", sensor(y[:, 1:8], l), R) + b
        e = np.linalg.norm(a[ids] - truth, axis=1)
        k = str(s)
        results[k] = dict(
            poses=len(x),
            gt=len(e),
            rmse=rmse(e),
            p95=np.percentile(e, 95),
            max=e.max(),
            end=e[-1],
            updates=int(d[-1, 0]),
            valid=int(sum(map(qualified, rows[:: max(1, s)]))) if s else 0,
        )
        data["est" + k] = a
        data["err" + k] = e
        data["poses" + k] = y
        data["updates" + k] = d
        print(k, results[k])
    np.savez_compressed(P / "bridge.npz", **data)
    (P / "bridge.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    extract()
    evaluate()
