"""One E0+E1 job = ROVER sequence x camera: fetch selected frames from the HF ZIP mirror, flow cache (E0), rules (E1),
both logged to ClearML (project far-landmarks/E0 and far-landmarks/E1, task <ds>/<seq>/<cam>/<variant>).

  python -m landmarks.job --seq park_2023-07-31 --cam d435 --out /kaggle/working/fl [--t-max 60] [--tag smoke]
Outputs in <out>/<seq>/<cam>/: cells.npz, gyro_check.json, e1_metrics.json, e1_labels.npz, thumbs.zip, overlay_*.jpg
"""
import argparse
import json
import os
import platform
import subprocess
import time
import zipfile

import cv2
import numpy as np

from landmarks import flowcache as fc, rules
from landmarks.cams import CAMS, Camera
from landmarks.rover_src import LocalRover, RoverZip

SCALE = {"d435": 1.0, "picam": 1.0, "t265": 0.5}
KS = (1, 5, 10, 20)
E1_BASE = dict(K=10, W_s=10.0)
E1_ABL = [dict(K=k, W_s=10.0) for k in (1, 5, 20)] + [dict(K=10, W_s=w) for w in (3.0, 30.0)]
LAUNCHER = "fl-e0e1-v1"


def git_rev():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "snapshot"
    except Exception:
        return "snapshot"


def clearml_task(project, name, params, tags):
    from clearml import Task
    task = Task.init(project_name=project, task_name=name, reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_streams=False, auto_resource_monitoring=False)
    task.add_tags(tags)
    task.connect(params, name="setup")
    return task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--cam", required=True, choices=list(CAMS))
    ap.add_argument("--out", required=True); ap.add_argument("--t-max", type=float, default=None)
    ap.add_argument("--procs", type=int, default=os.cpu_count()); ap.add_argument("--tag", default="")
    ap.add_argument("--local", default=None, help="local seq dir (dev, t265 only)")
    ap.add_argument("--no-clearml", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.out, a.seq, a.cam); os.makedirs(out, exist_ok=True)
    tags = ["kaggle" if os.path.exists("/kaggle") else "local", LAUNCHER, a.cam] + ([a.tag] if a.tag else [])
    T0 = time.time()
    cam = Camera(a.cam, SCALE[a.cam])
    params = dict(seq=a.seq, cam=a.cam, scale=SCALE[a.cam], size=f"{cam.W}x{cam.H}", rate_hz=10.0, Ks=list(KS),
                  t_max=a.t_max, flow="OpenCV DIS MEDIUM", fb_px=fc.FB_PX, cell_deg=fc.CELL_DEG, stride=fc.STRIDE,
                  gyro="VN-100 (bias = mean of first 2 s)", gt="ROVER prism (position only)", fwd="calib R_cB @ x_B",
                  source="HF iis-esslingen/ROVER (HTTP Range)" if not a.local else a.local, code=git_rev(),
                  cpu=platform.processor() or platform.machine(), procs=a.procs, cv2=cv2.__version__, launcher=LAUNCHER)
    task = None if a.no_clearml else clearml_task("far-landmarks/E0", f"rover/{a.seq}/{a.cam}/dis", params, tags)
    try:   # fetch inside the task: a failed fetch is logged too
        src = LocalRover(a.local) if a.local else RoverZip(a.seq)
        t, imgs = src.frames(CAMS[a.cam][3], rate_hz=10.0, scale=SCALE[a.cam], t_max=a.t_max)
        assert imgs[0].shape == (cam.H, cam.W), (imgs[0].shape, cam.H, cam.W)
        gyro_t, gyro_w = src.vn100(); gt_t, gt_xyz = src.gt()
        depth = None
        if a.cam == "d435" and not a.local:
            td, dims = src.frames("realsense_D435i/depth", rate_hz=10.0, t_max=a.t_max)
            depth = (td, dims)
        t_fetch = time.time() - T0
        print(f"fetched {len(imgs)} frames ({t[-1] - t[0]:.0f} s) in {t_fetch:.0f} s", flush=True)
        z, chk = fc.run(cam, t, imgs, gyro_t, gyro_w, gt_t, gt_xyz, Ks=KS, procs=a.procs, depth=depth)
    except Exception as e:
        if task:
            task.add_tags(["failed"]); task.mark_failed(status_reason=repr(e)[:200])
        raise
    np.savez_compressed(f"{out}/cells.npz", **z)
    json.dump(chk, open(f"{out}/gyro_check.json", "w"), indent=1)
    with zipfile.ZipFile(f"{out}/thumbs.zip", "w") as zf:          # 1 Hz frames for labeling and figures
        for i in range(0, len(imgs), 10):
            zf.writestr(f"{t[i]:.3f}.jpg", cv2.imencode(".jpg", imgs[i], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    stats = dict(frames=len(imgs), duration_s=float(t[-1] - t[0]), fetch_s=t_fetch, e0_wall_s=z["wall_s"],
                 cells=int(len(z["cell_az"])), lag_ms=chk["lag_s"] * 1e3, gyro_axes_err_deg=chk["rot_axes_deg_err"],
                 gyro_resid_deg=chk["resid_deg_median"] or float("nan"), valid_frac_K10=float(np.nanmedian(z["vfrac"][:, 2])),
                 perp_med_mrad_K10=float(np.nanmedian(z["gperp"][:, 2]) * 1e3), d_med_K10=float(np.nanmedian(z["d"][:, 2])))
    json.dump(stats, open(f"{out}/e0_stats.json", "w"), indent=1)
    print("E0", json.dumps(stats), flush=True)
    if task:
        lg = task.get_logger()
        for k, v in stats.items():
            lg.report_single_value(k, float(v))
        for i, c in enumerate(chk["cost_curve"]):
            lg.report_scalar("gyro_check", "median |w_flow - w_gyro| deg", c, iteration=int(round(chk["lags"][i] * 1e3)))
        for f in ("cells.npz", "gyro_check.json", "thumbs.zip", "e0_stats.json"):
            task.upload_artifact(f, artifact_object=f"{out}/{f}")
        task.flush(wait_for_uploads=True); task.close()

    # ---------------- E1
    allm = {}
    for cfg in [E1_BASE] + E1_ABL:
        A = rules.analyze(z, **cfg)
        m = rules.metrics(z, A)
        key = f"K{cfg['K']}_W{int(cfg['W_s'])}"
        allm[key] = m
        if cfg is E1_BASE:
            base = A
            np.savez_compressed(f"{out}/e1_labels.npz", **{k: v for k, v in A.items()})
    json.dump(allm, open(f"{out}/e1_metrics.json", "w"), indent=1)
    ov = []
    for w in np.linspace(0, len(base["ends"]) - 1, 8).astype(int)[1:-1]:
        p = f"{out}/overlay_{int(base['t_end'][w] - t[0]):04d}s.jpg"
        cv2.imwrite(p, rules.overlay(cam, z, base, imgs[base["ends"][w] - 1], w)); ov.append(p)
    print("E1", json.dumps(allm[f"K10_W10"]), flush=True)
    if not a.no_clearml:
        p1 = dict(params, **E1_BASE, z_far=rules.Z_FAR, rho_max=rules.RHO_MAX, gate_frac=rules.GATE_FRAC,
                  tau_px=rules.TAU_PX, tex_min=rules.TEX_MIN, min_d=rules.MIN_D, e0_task=task.id if task else "")
        t1 = clearml_task("far-landmarks/E1", f"rover/{a.seq}/{a.cam}/K10-W10", p1, tags)
        lg = t1.get_logger()
        for key, m in allm.items():
            for k, v in m.items():
                if key == "K10_W10":
                    lg.report_single_value(k, float(v))
                lg.report_scalar(k.split("/")[-1], f"{k.split('/')[0]} {key}", float(v), iteration=0)
        for p in ov:
            lg.report_image("overlay", os.path.basename(p)[:-4], iteration=0, local_path=p)
            t1.upload_artifact(os.path.basename(p), artifact_object=p)
        for f in ("e1_metrics.json", "e1_labels.npz"):
            t1.upload_artifact(f, artifact_object=f"{out}/{f}")
        t1.flush(wait_for_uploads=True); t1.close()
    print(f"DONE {a.seq}/{a.cam} in {time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
