#!/usr/bin/env python3
"""Metric monocular depth (Metric3D v2) on the rectified T265 cam0 frames, on DBA-Fusion's 1/8 feature grid.

Same output format as d435_depth_to_t265.py (so run_dbafusion.py --depth_npz takes either), but the depth comes from
the T265 image itself: no second sensor. Metric3D v2 (Hu et al., TPAMI 2024; DINOv2 ViT encoder + iterative
depth/normal refinement decoder) predicts depth in a canonical camera (f = 1000 px) and is rescaled with the real focal
length, so the known rectified intrinsics (fx = 268.5 px, 100 deg hFOV) enter the metric scale explicitly.

Per frame: rectified 640x480 gray (as given to DBA-Fusion, before CLAHE) -> 3 channels -> Metric3D input 616x1064
(keep aspect, pad) -> depth at 640x480 in metres -> per-cell median over the 1/8 grid of the 512x384 network image
(= 10x10 px cells at 640x480) -> 0 outside [--min-depth, --max-depth] (= no prior).

  python tools/rover/mono_depth_to_t265.py data/rover/<seq> --undist /tmp/undist/<seq> [--model metric3d_vit_large]
      [--until-s 30] [--compare data/rover/<seq>/d435i_on_t265.npz]

--compare: agreement with the projected D435i depth on cells valid in both: median ratio, abs-rel, and the inverse-depth
affine fit 1/d435 ~ a/d_net + b (a = 1, b = 0 means the network is metric). Written to <out>.json.
Output npz: t (s, T265 stamps), depth (N, 48, 64) float16 metres, grid_hw, image_hw, note.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def mmcv_stub():
    """Metric3D's hub code hard-imports mmcv.utils.collect_env (env logging only); everything else falls back to
    mmengine. mmcv 1.x has no wheels for current torch/python, so provide that one function."""
    try:
        import mmcv.utils  # noqa: F401
        return
    except ImportError:
        pass
    import sys
    import tempfile
    d = tempfile.mkdtemp(prefix="mmcv_stub_")
    os.makedirs(os.path.join(d, "mmcv"))
    open(os.path.join(d, "mmcv", "__init__.py"), "w").write("")
    open(os.path.join(d, "mmcv", "utils.py"), "w").write("def collect_env():\n    return {}\n")
    sys.path.insert(0, d)


class Metric3D:
    def __init__(self, name, fp16):
        import torch
        self.torch = torch
        mmcv_stub()
        self.model = torch.hub.load("yvanyin/metric3d", name, pretrain=True, trust_repo=True).cuda().eval()
        self.input_hw = (616, 1064)                       # ViT models (README)
        self.fp16 = fp16

    def __call__(self, gray, fx):
        torch = self.torch
        h, w = gray.shape
        s = min(self.input_hw[0] / h, self.input_hw[1] / w)
        rgb = cv2.resize(np.repeat(gray[..., None], 3, 2), (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR)
        ph, pw = self.input_hw[0] - rgb.shape[0], self.input_hw[1] - rgb.shape[1]
        pad = [ph // 2, ph - ph // 2, pw // 2, pw - pw // 2]
        rgb = cv2.copyMakeBorder(rgb, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT, value=MEAN.tolist())
        x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1)).float()[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            d, conf, _ = self.model.inference({"input": x})
        d = d[0, 0].float()[pad[0]:d.shape[2] - pad[1], pad[2]:d.shape[3] - pad[3]]
        d = torch.nn.functional.interpolate(d[None, None], (h, w), mode="bilinear")[0, 0]
        return (d * (fx * s) / 1000.0).clamp(0, 300).cpu().numpy()   # canonical f=1000 -> real focal (input scale)


def to_grid(d, gh, gw, lo, hi):
    h, w = d.shape
    cells = d.reshape(gh, h // gh, gw, w // gw).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    g = np.median(cells, -1)
    return np.where((g >= lo) & (g <= hi), g, 0.0)


def compare(net, ref, t_net, t_ref):
    k = np.searchsorted(t_ref, t_net).clip(0, len(t_ref) - 1)
    ok_t = np.abs(t_ref[k] - t_net) < 1e-3
    A, B = net[ok_t].astype(np.float32).ravel(), ref[k[ok_t]].astype(np.float32).ravel()
    m = (A > 0) & (B > 0)
    A, B = A[m], B[m]
    if len(A) < 100:
        return {"n_cells": int(len(A))}
    X = np.stack([1 / A, np.ones_like(A)], 1)
    (a, b), *_ = np.linalg.lstsq(X, 1 / B, rcond=None)
    r = A / B
    return {"n_cells": int(len(A)), "n_frames": int(ok_t.sum()), "median_ratio_net_over_d435": float(np.median(r)),
            "abs_rel": float(np.median(np.abs(A - B) / B)), "inv_affine_a": float(a), "inv_affine_b_per_m": float(b),
            "ratio_p10_p90": [float(np.percentile(r, 10)), float(np.percentile(r, 90))]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seqdir")
    ap.add_argument("--undist", required=True, help="rectified ASL dir (undistort_asl.py output) with mav0/cam0")
    ap.add_argument("--config", default=os.path.join(ROOT, "methods", "dbafusion", "configs", "rover_t265.yaml"))
    ap.add_argument("--model", default="metric3d_vit_large")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--stride", type=int, default=None, help="T265 frame stride (default: config stride)")
    ap.add_argument("--until-s", type=float, default=None, help="only frames up to N s after the first one")
    ap.add_argument("--min-depth", type=float, default=0.25)
    ap.add_argument("--max-depth", type=float, default=10.0)
    ap.add_argument("--compare", default=None, help="d435i_on_t265.npz to check the metric scale against")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    c = cfg["camera"]
    W0, H0, fx = int(c["width"]), int(c["height"]), float(c["fx"])
    assert (W0, H0) == (640, 480), "grid mapping assumes 640x480 rectified -> 512x384 network image"
    gh, gw = 48, 64
    stride = a.stride or cfg["stride"]
    rows = np.loadtxt(os.path.join(a.undist, "mav0", "cam0", "data.csv"), delimiter=",", dtype=str, comments="#", ndmin=2)
    t_cam = rows[:, 0].astype(np.int64) * 1e-9
    names = [r.strip() for r in rows[:, 1]]
    sel = np.arange(0, len(t_cam), stride)
    if a.until_s is not None:
        sel = sel[t_cam[sel] - t_cam[0] <= a.until_s]
    dst = a.out or os.path.join(a.seqdir, "mono_on_t265.npz")

    model = Metric3D(a.model, not a.no_fp16)
    out = np.zeros((len(sel), gh, gw), np.float16)
    t0 = time.time()
    for k, i in enumerate(sel):
        gray = cv2.imread(os.path.join(a.undist, "mav0", "cam0", "data", names[i]), cv2.IMREAD_GRAYSCALE)
        out[k] = to_grid(model(gray, fx), gh, gw, a.min_depth, a.max_depth)
        if k % 250 == 0:
            g = out[k][out[k] > 0]
            print(f"  {k}/{len(sel)} frames, {(time.time() - t0) / (k + 1):.2f} s/frame, valid cells {(out[k] > 0).mean() * 100:.0f}%, "
                  f"median depth {np.median(g) if len(g) else 0:.2f} m", flush=True)
    np.savez_compressed(dst, t=t_cam[sel], depth=out, grid_hw=np.array([gh, gw]), image_hw=np.array([384, 512]),
                        note=f"{a.model} metric depth, metres; 0 = no prior")
    info = {"model": a.model, "fp16": not a.no_fp16, "frames": int(len(sel)), "s_per_frame": (time.time() - t0) / max(len(sel), 1),
            "valid_cells": float((out > 0).mean())}
    if a.compare and os.path.exists(a.compare):
        z = np.load(a.compare)
        info["vs_d435i"] = compare(out, z["depth"], t_cam[sel], z["t"])
    json.dump(info, open(dst.replace(".npz", ".json"), "w"), indent=1)
    print(f"wrote {dst}: {json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
