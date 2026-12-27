"""Recompute Rosario stereo directly, preserving the prepared calibration and timestamp order."""

import json
import sys
from time import monotonic, sleep, time
from zipfile import ZipFile

import cv2
import numpy as np
from tools.route_map.night.protocol import perturb
from tools.route_map.night.rays_rosario import RectifiedRays
from tools.route_map.night.scoring import Scores
from tools.route_map.night.steer import RowDirection
from tools.route_map.night.terra import P
from tools.route_map.night.transfer import body, load
from tools.route_map.night.weather import FINAL, feature


class Stereo:
    def __init__(self, K, spec, shape):
        opts = spec["sgbm"].copy()
        n = opts.pop("ndisp")
        self.min = opts.pop("min_valid_disparity")
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=n,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
            **opts,
        )
        self.fb = spec["fb"]
        self.rays = RectifiedRays(
            dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]), shape
        )

    def compute(self, left, right, legacy=False):
        disp = self.matcher.compute(left, right).astype("f") / 16.0
        depth = self.fb / np.maximum(disp, 0.1)
        zmax = 20.73201589241105
        ok = (disp > self.min) & (depth > 0.3) & (depth < zmax)
        kernel = np.ones((3, 3), "B")
        lo = cv2.erode(np.where(ok, depth, np.inf), kernel)
        hi = cv2.dilate(np.where(ok, depth, -np.inf), kernel)
        count = cv2.boxFilter(
            ok.astype("f"), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        ok &= (count >= 5) & (hi.astype("d") - lo <= 0.1 * lo.astype("d"))
        u = np.zeros_like(depth)
        u[ok] = 1.0 / depth[ok]
        if not legacy:
            rho, jac, front = self.rays.triangulate(u[ok].astype("d"), self.fb, ok)
            u[ok] = np.where(
                front & (jac > 0) & (rho > 1 / zmax) & (rho < 1 / 0.3), rho, 0
            )
        return np.round(u[::3, ::3] * 4000).astype("uint16")


def read_pair(f, i):
    a, b = (
        cv2.imdecode(np.frombuffer(f.read(k + str(i) + ".png"), "B"), 0)
        for k in ("l", "r")
    )
    assert a.shape == b.shape
    return a, b


def run(kind="brightness", pace=False, subset=False):
    tr, idx, K, T, off = load("rosario")
    s = Scores("rosario")
    clock = np.loadtxt("rosario_balancedpace.txt")[:, 9]
    obj = RowDirection(FINAL)
    out = tr.copy()
    diag = []
    times = []
    observations = []
    agreement = []
    with (
        ZipFile(P / "rosario_dense.zip") as pre,
        ZipFile(P / ("rosario_dense.zip" if subset else "rosario_pairs.zip")) as f,
    ):
        ids = (
            sorted(int(k[5:-4]) for k in pre.namelist() if k.startswith("left_"))
            if subset
            else np.arange(len(tr))
        )
        if not subset:
            stamps = np.loadtxt(f.open("ns.txt")) * 1.0e-9
            np.testing.assert_allclose(stamps, tr[:, 0], rtol=0, atol=2.0e-6)
        model = None
        t0 = monotonic()
        for i in ids:
            due = t0 + clock[i] - clock[0]
            if pace:
                sleep(max(0, due - monotonic()))
            t = monotonic()
            if subset:
                left, right = (
                    cv2.imdecode(np.frombuffer(f.read(k + str(i) + ".png"), "B"), 0)
                    for k in ("left_", "right_")
                )
            else:
                left, right = read_pair(f, i)
            if model is None:
                model = Stereo(K, json.loads(pre.read("metadata.json")), left.shape)
            if kind in ("blur", "exposure", "occluded"):
                left = perturb(left, kind, i)
                right = perturb(right, kind, i + 4000)
            if kind == "mismatch":
                right = np.clip(right * 0.7 + 12, 0, 255).astype("B")
            t1 = monotonic()
            d = model.compute(left, right, legacy=kind == "legacy")
            t2 = monotonic()
            obs = feature(
                left,
                d,
                K,
                i,
                kind
                if kind in ("height", "flat", "plane", "near", "far")
                else "brightness",
            )
            out[i] = obj.step(tr[i], obs)
            t3 = monotonic()
            if kind == "brightness":
                prev = cv2.imdecode(np.frombuffer(pre.read(str(i) + ".png"), "B"), -1)
                agree = (d > 0) & (prev > 0)
                agreement.append(
                    [
                        np.mean(d == prev),
                        np.sum(agree) / max(1, np.sum((d > 0) | (prev > 0))),
                        np.median(abs(d[agree].astype(float) - prev[agree]))
                        if agree.any()
                        else -1,
                    ]
                )
            times.append([i, t1 - t, t2 - t1, t3 - t2, t3 - due])
            observations.append(obs)
            diag.append([obj.angle, obj.target, obj.updates, obj.direction is not None])
    if subset:
        print("subset", np.median(agreement, axis=0), np.min(agreement, axis=0))
        return
    est = body(out, T) if obj.updates else s.tr.copy()
    tag = "raw_" + kind + ("_live" if pace else "")
    tt = np.array(times)
    data = s(est)
    data.update(
        n=obj.updates,
        yaw=float(np.degrees(obj.angle)),
        duration=monotonic() - t0,
        ms=np.percentile(tt[:, 1:4] * 1000, [50, 95, 100], axis=0).tolist(),
        lag=np.percentile(tt[:, -1] * 1000, [50, 95, 100]).tolist() if pace else None,
        agreement=np.median(agreement, axis=0).tolist() if agreement else None,
    )
    print(
        tag,
        "APE",
        data["ape"],
        "p95",
        data["p95"],
        "updates",
        data["n"],
        "yaw",
        data["yaw"],
        flush=True,
    )
    np.savez_compressed(
        P / (tag + ".npz"),
        out=est,
        times=tt,
        features=observations,
        diag=diag,
        agreement=agreement,
    )
    (P / (tag + ".json")).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    if sys.argv[1] == "subset":
        run(subset=True)
    elif sys.argv[1] == "study":
        for k in (
            "brightness",
            "height",
            "flat",
            "plane",
            "legacy",
            "exposure",
            "blur",
            "occluded",
            "mismatch",
            "near",
            "far",
        ):
            if time() + 240 > int(sys.argv[2]):
                break
            if (P / ("raw_" + k + "_live.json")).exists():
                continue
            run(k, True)
    else:
        run(sys.argv[1])
