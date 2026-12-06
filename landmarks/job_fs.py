"""FieldSAFE E0+E1 job (exp/fl-fs-*): stream one bag, flow cache with photometric residual (E0), rules + the
anti-grass upgrades U0-U3 evaluated against Multisense stereo depth (E1), both logged to ClearML
(far-landmarks/E0, far-landmarks/E1; task fieldsafe/<bag>/multisense/<variant>).

  python -m landmarks.job_fs --bag 2016-10-25-11-09-42 --out /kaggle/working/fl [--t-max 120] [--tag smoke]
"""
import argparse
import json
import os
import platform
import time
import zipfile

import cv2
import numpy as np

from landmarks import flowcache as fc, rules
from landmarks.cams import Camera
from landmarks.fieldsafe import FieldSafe, P, SIZE
from landmarks.job import clearml_task, git_rev

KS = (1, 3, 7, 13)                 # frames at ~6.5 Hz: 0.15 / 0.46 / 1.1 / 2.0 s
E1_BASE = dict(K=7, W_s=10.0)
VARIANTS = {"base": (), "U0": ("tau_auto",), "U1": ("multik",), "U2": ("horizon",), "U3": ("pho",),
            "all": rules.UPGRADES}
EXTRA = {"all_K3": dict(K=3, up=rules.UPGRADES), "all_K13": dict(K=13, up=rules.UPGRADES),
         "all_pho0.5": dict(up=rules.UPGRADES, pho_px=0.5), "all_pho2": dict(up=rules.UPGRADES, pho_px=2.0)}
LAUNCHER = "fl-fs-v1"


def camera_height(z):
    """median h = Z tan(-el_g) over ground-looking cells (el_g < -8 deg) with dense stereo depth < 20 m."""
    elg = np.degrees(np.arcsin(np.clip(z["up"] @ z["cell_ray"].T, -1, 1)))
    m = (elg < -8) & (z["depth_valid"] > 0.5) & (z["depth_med"] < 20)
    return float(np.median(z["depth_med"][m] * np.tan(np.radians(-elg[m])))) if m.any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--t-max", type=float, default=None); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--streams", type=int, default=8); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--tag", default=""); ap.add_argument("--no-clearml", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.out, a.bag, "multisense"); os.makedirs(out, exist_ok=True)
    tags = ["kaggle" if os.path.exists("/kaggle") else "local", LAUNCHER, "fieldsafe", "multisense"] + ([a.tag] if a.tag else [])
    T0 = time.time()
    cam = Camera.pinhole("multisense", *SIZE, **P, scale=a.scale)
    params = dict(ds="FieldSAFE", bag=a.bag, cam="Multisense S21 left image_rect_color (pinhole, HFOV 82 deg)", scale=a.scale,
                  size=f"{cam.W}x{cam.H}", rate_hz="native ~6.5", Ks=list(KS), t_max=a.t_max, flow="OpenCV DIS MEDIUM",
                  fb_px=fc.FB_PX, cell_deg=fc.CELL_DEG, stride=fc.STRIDE, gyro="VN-100 /VectorNav_IMU/imu (no bias removal)",
                  extrinsics="R_cB fitted: Kabsch flow vs gyro rotations, lag grid +-0.4 s", gt="RTK GGA (fix 4) -> local ENU",
                  eval_depth="/Multisense/depth stereo, near < 15 m, far > 30 m", source="share.theailab.dk FieldSAFE bag (HTTP stream)",
                  code=git_rev(), cpu=platform.processor() or platform.machine(), procs=a.procs, streams=a.streams,
                  cv2=cv2.__version__, launcher=LAUNCHER)
    task = None if a.no_clearml else clearml_task("far-landmarks/E0", f"fieldsafe/{a.bag}/multisense/dis", params, tags)
    try:
        src = FieldSafe(a.bag, t_max=a.t_max, streams=a.streams, scale=a.scale)
        o = src.load(fc.Cells(cam))
        t, imgs = o["t"], o["imgs"]
        ti, w, acc, q = o["imu"]; tg, enu, fix = o["gps"]
        ok = fix == 4
        print(f"fetched {len(imgs)} frames ({t[-1] - t[0]:.0f} s), {o['bytes'] / 1e9:.1f} GB in {o['seconds']:.0f} s "
              f"({o['bytes'] / 1e6 / o['seconds']:.0f} MB/s); imu {len(ti)}, gga {len(tg)} (RTK fixed {ok.mean():.2f}), "
              f"hdt {len(o['hdt'])}, nmea {o['nmea']}", flush=True)
        np.savez_compressed(f"{out}/nav.npz", imu_t=ti, gyro=w, acc=acc, quat=q, gps_t=tg, enu=enu, fix=fix, hdt=o["hdt"])
        z, chk = fc.run(cam, t, imgs, ti, w, tg[ok], enu[ok], Ks=KS, procs=a.procs, depth=o["depth"], acc=(ti, acc),
                        still_s=0, lags=np.arange(-0.4, 0.4001, 0.01))
    except Exception as e:
        if task:
            task.add_tags(["failed"]); task.mark_failed(status_reason=repr(e)[:200])
        raise
    h_cam = camera_height(z)
    np.savez_compressed(f"{out}/cells.npz", **z)
    json.dump(chk, open(f"{out}/gyro_check.json", "w"), indent=1)
    with zipfile.ZipFile(f"{out}/thumbs.zip", "w") as zf:
        for i in range(0, len(imgs), 6):
            zf.writestr(f"{t[i]:.3f}.jpg", cv2.imencode(".jpg", imgs[i], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    dt = float(np.median(np.diff(t)))
    stats = dict(frames=len(imgs), duration_s=float(t[-1] - t[0]), fetch_s=o["seconds"], fetch_GB=o["bytes"] / 1e9,
                 fetch_MBps=o["bytes"] / 1e6 / o["seconds"], e0_wall_s=z["wall_s"], cells=int(len(z["cell_az"])), dt_frame=dt,
                 lag_ms=chk["lag_s"] * 1e3, gyro_resid_deg=chk["resid_deg_median"] or float("nan"),
                 rtk_fixed_share=float(ok.mean()), valid_frac_K7=float(np.nanmedian(z["vfrac"][:, 2])),
                 perp_med_mrad_K7=float(np.nanmedian(z["gperp"][:, 2]) * 1e3), d_med_K7=float(np.nanmedian(z["d"][:, 2])),
                 cam_height_m=h_cam, depth_far_share=float(np.nanmean((z["depth_valid"] > 0.3) & (z["depth_med"] > 30))))
    json.dump(stats, open(f"{out}/e0_stats.json", "w"), indent=1)
    print("E0", json.dumps(stats), flush=True)
    if task:
        lg = task.get_logger()
        for k, v in stats.items():
            lg.report_single_value(k, float(v))
        for i, c in enumerate(chk["cost_curve"]):
            lg.report_scalar("gyro_check", "median |w_flow - w_gyro| deg", c, iteration=int(round(chk["lags"][i] * 1e3)))
        for f in ("cells.npz", "gyro_check.json", "thumbs.zip", "e0_stats.json", "nav.npz"):
            task.upload_artifact(f, artifact_object=f"{out}/{f}")
        task.flush(wait_for_uploads=True); task.close()

    # ---------------- E1: rules x upgrades, scored against stereo depth
    if np.isfinite(h_cam):
        rules.H_CAM = h_cam
    allm, labs = {}, {}
    for name, up in VARIANTS.items():
        A = rules.analyze(z, **E1_BASE, up=up); allm[name] = rules.metrics(z, A); labs[name] = A
    for name, cfg in EXTRA.items():
        cfg = dict(cfg); K = cfg.pop("K", E1_BASE["K"])
        allm[name] = rules.metrics(z, rules.analyze(z, K=K, W_s=E1_BASE["W_s"], **cfg))
    json.dump(allm, open(f"{out}/e1_metrics.json", "w"), indent=1)
    np.savez_compressed(f"{out}/e1_labels.npz", **{f"{v}_{k}": labs[v][k] for v in ("base", "all") for k in ("naive", "window", "gate", "veto", "iz", "frac")},
                        ends=labs["base"]["ends"], t_end=labs["base"]["t_end"])
    B, U = labs["base"], labs["all"]
    ov = []
    for wi in (np.linspace(0, len(B["ends"]) - 1, 8).astype(int)[1:-1] if len(B["ends"]) else []):
        i = B["ends"][wi] - 1
        img = rules.overlay_panels(cam, z, [("naive", B["naive"][wi]), ("gate", B["gate"][wi]), ("gate + U0-U3", U["gate"][wi])],
                                   imgs[i], zrow=z["depth_med"][i], ztitle="stereo depth (log 1..1000 m)")
        p = f"{out}/overlay_{int(B['t_end'][wi] - t[0]):04d}s.jpg"; cv2.imwrite(p, img); ov.append(p)
    print("E1", json.dumps({k: {m: round(v, 4) for m, v in allm[k].items() if "gate/" in m or "window/" in m} for k in ("base", "all")}), flush=True)
    if not a.no_clearml:
        p1 = dict(params, **E1_BASE, z_far=rules.Z_FAR, rho_max=rules.RHO_MAX, gate_frac=rules.GATE_FRAC, tau_px=rules.TAU_PX,
                  tau_c=rules.TAU_C, z_near=rules.Z_NEAR, multik_frac=rules.MULTIK_FRAC, h_cam=rules.H_CAM,
                  hor_margin_deg=rules.HOR_MARGIN_DEG, pho_px=rules.PHO_PX, variants=json.dumps({**VARIANTS, **{k: str(v) for k, v in EXTRA.items()}}),
                  e0_task=task.id if task else "")
        t1 = clearml_task("far-landmarks/E1", f"fieldsafe/{a.bag}/multisense/K7-W10", p1, tags)
        lg = t1.get_logger()
        for name, m in allm.items():
            for k, v in m.items():
                if name in ("base", "all"):
                    lg.report_single_value(f"{name}:{k}", float(v))
                lg.report_scalar(k.split("/")[-1], f"{k.split('/')[0]} {name}", float(v), iteration=0)
        for p in ov:
            lg.report_image("overlay", os.path.basename(p)[:-4], iteration=0, local_path=p)
            t1.upload_artifact(os.path.basename(p), artifact_object=p)
        for f in ("e1_metrics.json", "e1_labels.npz"):
            t1.upload_artifact(f, artifact_object=f"{out}/{f}")
        t1.flush(wait_for_uploads=True); t1.close()
    print(f"DONE {a.bag} in {time.time() - T0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
