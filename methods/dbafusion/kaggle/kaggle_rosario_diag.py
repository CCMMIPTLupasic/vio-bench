"""Kaggle GPU kernel: why are both methods bad on Rosario sequence03? DBA-Fusion "2 камеры" variants that each remove one
suspect, plus a camera-IMU time-offset estimate.

  stereo        as rosario-dbaf-v1 (repeat: run-to-run spread)
  stereo_vo     no IMU at all (dbaf.visual_only=1): if this is better, the IMU side (noise, sync, bias) is the problem
  stereo_imu10  IMU noise x10 (the LSM6DS0 noise is borrowed from the T265 BMI055)
  stereo_toff   IMU stamps shifted by the offset found below (only if |offset| > 10 ms)
Time offset: rotation angle between consecutive rectified left frames (ORB + essential matrix) vs the gyro rotation over
the same interval, cross-correlated over -300..+300 ms. If none of the variants helps, the frames themselves (ZED rolling
shutter) are the main suspect.

push:  KN=vio-bench-rosario-diag CODE=methods/dbafusion/kaggle/kaggle_rosario_diag.py \
       EXTRA_DATASETS='"andreoostanin/vio-bench-dbaf-cache"' KAGGLE_KERNEL_SOURCES='["andreoostanin/vio-bench-rosario-dbaf"]' \
       bash methods/dbafusion/kaggle/push_kaggle.sh
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

SEQ, DSID = "sequence03", "922bddffbf2b4367931547d7145e1d0f"
LAUNCHER = "rosario-diag-v3"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
OUT = "/kaggle/working"


def unpack_code():
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/kaggle_common.py", recursive=True)]
    os.makedirs(REPO, exist_ok=True)
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        with tarfile.open(sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))[0]) as t:
            t.extractall(REPO)
    for p in ("scripts", "tools/rover", "tools/m3ed", "methods/dbafusion/kaggle", "methods/dbafusion/scripts"):
        sys.path.insert(0, f"{REPO}/{p}")


def time_offset(P):
    """Camera-IMU offset (s, add to IMU stamps) maximising the correlation of visual and gyro rotation rates."""
    import cv2
    import numpy as np
    info = __import__("yaml").safe_load(open(f"{P}/intrinsics.yaml"))
    K = np.array([[info["fx"], 0, info["cx"]], [0, info["fy"], info["cy"]], [0, 0, 1]])
    R_ic = np.array(info["T_imu_rect"])[:3, :3]
    rows = [l.strip().split(",") for l in open(f"{P}/mav0/cam0/data.csv") if l.strip() and not l.startswith("#")]
    imu = np.loadtxt(f"{P}/mav0/imu0/data.csv", delimiter=",", comments="#")
    ti, w = imu[:, 0] * 1e-9, imu[:, 1:4]
    orb = cv2.ORB_create(1500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    tv, rv = [], []
    prev = None
    for ns, fn in rows:
        img = cv2.imread(f"{P}/mav0/cam0/data/{fn}", 0)
        kp, de = orb.detectAndCompute(img, None)
        if prev is not None and de is not None and prev[2] is not None:
            m = bf.match(prev[2], de)
            if len(m) > 40:
                a = np.float32([prev[1][x.queryIdx].pt for x in m])
                b = np.float32([kp[x.trainIdx].pt for x in m])
                E, mask = cv2.findEssentialMat(a, b, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3):
                    _, R, _, _ = cv2.recoverPose(E, a, b, K, mask=mask)
                    rotvec = cv2.Rodrigues(R)[0].ravel()
                    dt = int(ns) * 1e-9 - prev[0]
                    tv.append((int(ns) * 1e-9 + prev[0]) / 2)
                    rv.append(R_ic @ rotvec / dt)               # visual angular velocity in the IMU frame (rad/s)
        prev = (int(ns) * 1e-9, kp, de)
    tv, rv = np.array(tv), np.array(rv)
    nv = np.linalg.norm(rv, axis=1)
    best = (None, -2)
    curve = []
    for off in np.arange(-0.3, 0.3001, 0.005):
        g = np.stack([np.interp(tv, ti + off, w[:, i]) for i in range(3)], 1)
        c = float(np.corrcoef(nv, np.linalg.norm(g, axis=1))[0, 1])
        curve.append((float(off), c))
        if c > best[1]:
            best = (float(off), c)
    return dict(offset_s=best[0], corr=best[1], n_pairs=len(tv), curve=curve)


def main():
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    import kaggle_stereo as KS
    import stereo_rect
    import yaml
    os.makedirs(KS.CACHE, exist_ok=True)
    K.status("start")
    K.clearml_creds()
    from clearml import Dataset
    src = Dataset.get(dataset_id=DSID).get_local_copy()
    baseline = stereo_rect.rect_geometry(yaml.safe_load(open(f"{src}/calib.yaml")), 1.0)["baseline"]
    weights = KS.build(K, baseline)
    P = f"{TMP}/prep/{SEQ}"
    K.sh(f"{sys.executable} {REPO}/tools/m3ed/stereo_rect.py {src} --out {P} --stride 2 --scale 1.0 "
         f"--defaults {REPO}/methods/dbafusion/configs/rover_t265.yaml")
    off = time_offset(P)
    print("time offset", {k: v for k, v in off.items() if k != "curve"}, flush=True)
    os.makedirs(f"{OUT}/results", exist_ok=True)
    json.dump(off, open(f"{OUT}/results/time_offset.json", "w"), indent=1)
    cfg = yaml.safe_load(open(f"{P}/dbafusion_rect.yaml"))
    noise10 = [10 * x for x in cfg["imu"]["dbaf_noise"]]
    # v1 (01.11): stereo 33% speed error, imu10 14%, vo crashed at frame ~400 (upstream visual-only bug: __rollup when the
    # keyframe buffer fills, video.cur_ii is None), time-offset curve flat (corr -0.15 everywhere) -> no offset variant.
    # v2: vo with a buffer large enough never to roll; IMU noise x30 / x100 to see where the IMU stops hurting.
    # v2: imu30 13.6% / imu100 13.9% (same as imu10), vo crashed again at the same frame: the roll-up is hardcoded at 65
    # keyframes, not tied to the buffer. v3: vo only, with the roll-up fixed in patch_build.py (patch_rollup).
    variants = {"stereo_vo": (P, ["--set", "dbaf.visual_only=1"])}
    if False:                                          # offset estimate was flat in v1
        Q = f"{TMP}/prep/{SEQ}_toff"
        shutil.copytree(P, Q, symlinks=True, ignore=shutil.ignore_patterns("imu0"))
        os.makedirs(f"{Q}/mav0/imu0", exist_ok=True)
        with open(f"{P}/mav0/imu0/data.csv") as fi, open(f"{Q}/mav0/imu0/data.csv", "w") as fo:
            for l in fi:
                if l.startswith("#"):
                    fo.write(l)
                    continue
                a = l.split(",", 1)
                fo.write(f"{int(a[0]) + int(round(off['offset_s'] * 1e9))},{a[1]}")
        variants["stereo_toff"] = (Q, [])
    gpus = max(1, int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1))
    SCRIPTS = f"{REPO}/methods/dbafusion/scripts"
    jobs = []
    for v, (asl, extra) in variants.items():
        res = f"{OUT}/results/{SEQ}/{v}"
        os.makedirs(res, exist_ok=True)
        jobs.append((v, res, [sys.executable, "-u", f"{SCRIPTS}/run_dbafusion.py", "--dbaf_root", KS.DBAF, "--asl_dir", asl,
                              "--config", f"{P}/dbafusion_rect.yaml", "--weights", weights, "--out", f"{res}/raw_result.txt",
                              "--stats", f"{res}/run_stats.json", "--stereo", "--fix_scale"] + extra))
    done = []
    for k in range(0, len(jobs), gpus):
        batch = [(v, res, cmd, K.start(cmd, f"{res}/log.txt", env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(j)), cwd=KS.DBAF))
                 for j, (v, res, cmd) in enumerate(jobs[k:k + gpus])]
        K.status("running", jobs=[b[0] for b in batch])
        done += [(v, res, cmd, K.wait(p, [f"{res}/log.txt"])) for v, res, cmd, p in batch]
    import numpy as np
    import to_tum
    summary = {"time_offset": {k: v for k, v in off.items() if k != "curve"}}
    for v, res, cmd, rc in done:
        traj = f"{res}/traj_tum.txt"
        if os.path.exists(f"{res}/raw_result.txt") and os.path.getsize(f"{res}/raw_result.txt"):
            to_tum.convert(f"{res}/raw_result.txt", traj)
            os.remove(f"{res}/raw_result.txt")
        vals = K.evaluate(res, v, traj, f"{src}/gt_tum.txt", lever=f"{src}/lever.yaml", dataset="rosario")
        if os.path.exists(traj) and os.path.getsize(traj):
            e = np.loadtxt(traj, ndmin=2)
            vals["est_z_range_m"] = float(np.ptp(e[:, 3]))
            vals["est_raw_path_m"] = float(np.linalg.norm(np.diff(e[:, 1:4], axis=0), axis=1).sum())
        if v == "stereo_toff":
            vals["time_offset_s"] = off["offset_s"]
        K.gzip_log(f"{res}/log.txt")
        ok = rc == 0 and os.path.exists(traj) and os.path.getsize(traj) > 0
        summary[v] = dict(ok=ok, **{k: vals.get(k) for k in ("ape_rmse", "speed3s_rel_med", "speed3s_ratio_med", "est_z_range_m",
                                                             "est_raw_path_m", "gt_path_length_m")})
        print(f"== {v}: exit {rc}: {json.dumps(summary[v])}", flush=True)
        K.report_clearml(f"dbafusion/rosario/{SEQ}/{v}", res, dict(cmd=" ".join(cmd), seq=SEQ, variant=v, launcher=LAUNCHER),
                         vals, [LAUNCHER, "rosario", SEQ, v, "stereo"], ok, rc)
    json.dump(summary, open(f"{OUT}/results/summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary, indent=1), flush=True)
    K.status("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        try:
            import kaggle_common as K
            K.status("FAILED", error=repr(e)[:500])
        except ImportError:
            pass
        raise
