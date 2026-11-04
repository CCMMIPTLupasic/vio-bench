"""Kaggle CPU kernel: DynaVINS (robust BA against dynamic features) and VINS-Fusion (the same estimator without it) in
stereo-inertial mode on ROVER garden/campus/park and M3ED tree_tunnel, one run each.

Both are built ROS-free by methods/dynavins/build.sh (pinned commits, Ubuntu 22.04 or 24.04; Ceres 2.1 is built when apt has 2.2) and fed
offline by src/asl_main.cpp: every frame, synchronous (multiple_thread 0), no loop closure. Images: the stereo pair
rectified into one pinhole (ROVER: undistort_asl.py --stereo 640x480 hfov 100, as dbaf-stereo-v1; M3ED: stereo_rect.py
640x400). IMU noise: ROVER the DynaVINS D455 values (same BMI055 chip as the T265), M3ED the DynaVINS VIODE default; with
Kalibr x 2 DynaVINS diverges on ROVER (see make_config.py).

push:  GPU=0 KN=vio-bench-dynavins CODE=methods/dynavins/kaggle_dynavins.py bash methods/dbafusion/kaggle/push_kaggle.sh
Every (seq, system) -> ClearML vio-bench / dynavins/<rover|m3ed>/<seq>/<system>, tags kaggle, LAUNCHER.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

LAUNCHER = "dynavins-v2"
OUT, TMP = "/kaggle/working", "/tmp/vb"
REPO = f"{TMP}/vio-bench"
W = f"{TMP}/vins"
SYSTEMS = ["dynavins", "vinsfusion"]
ROVER = ["park_2023-07-31", "campus_small_2024-02-19", "garden_small_2024-05-29_1"]
M3ED = {"tree_tunnel": "236dc26449b84aefb42a55d77bb52c4c"}       # ClearML vio-bench/datasets m3ed/<seq>


def unpack_code():
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/kaggle_common.py", recursive=True)]
    os.makedirs(REPO, exist_ok=True)
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))
        assert tars, "code snapshot not found in /kaggle/input"
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    for p in ("scripts", "tools/rover", "tools/m3ed"):
        sys.path.insert(0, f"{REPO}/{p}")


def prep_rover(K, seq):
    D = K.fetch_asl(seq, stereo=True)
    P = f"{TMP}/prep/{seq}"
    K.sh(f"cd {REPO} && {sys.executable} tools/rover/undistort_asl.py {D} --stereo --size 640 480 --hfov 100.0 --out {P} --force", every=100)
    shutil.copy(f"{D}/gt_tum.txt", P)
    shutil.rmtree(f"{D}/asl", ignore_errors=True)
    return P, f"{P}/gt_tum.txt", ["rover", K.CALIB, "--rect", f"{P}/intrinsics.yaml", "--noise", "d455"], K.CALIB


def prep_m3ed(K, seq, ds):
    from clearml import Dataset
    src = Dataset.get(dataset_id=ds).get_local_copy()
    P = f"{TMP}/prep/{seq}"
    K.sh(f"{sys.executable} {REPO}/tools/m3ed/stereo_rect.py {src} --out {P}", every=100)
    return P, f"{src}/gt_tum.txt", ["m3ed", src, "--rect", f"{P}/intrinsics.yaml", "--noise", "viode"], None


def main():
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    K.STALL_S = 60 * 60                                 # long silent stretches while a sequence loads
    K.status("start")
    print(subprocess.run("nproc; free -g; df -h /tmp; cat /etc/os-release | head -2", shell=True, capture_output=True, text=True).stdout, flush=True)
    K.clearml_creds()
    K.sh(f"{sys.executable} -m pip -q install evo==1.37.1 pyyaml scipy 2>&1 | tail -2")
    K.sh(f"JOBS=4 bash {REPO}/methods/dynavins/build.sh {W}", every=5)
    K.status("build done")
    seqs = [(s, "rover", lambda s=s: prep_rover(K, s)) for s in ROVER] + [(s, "m3ed", lambda s=s, d=d: prep_m3ed(K, s, d)) for s, d in M3ED.items()]
    summary = {}
    for seq, ds, prep in seqs:
        K.status("prep", seq=seq)
        P, gt, cfg_args, lever = prep()
        jobs = []
        for sysname in SYSTEMS:                         # the two systems in parallel, 2 vCPU each
            res = f"{OUT}/results/{ds}/{seq}/{sysname}"
            os.makedirs(res, exist_ok=True)
            K.sh(f"{sys.executable} {REPO}/methods/dynavins/make_config.py {' '.join(cfg_args[:2])} {res} {' '.join(cfg_args[2:])}")
            cmd = [f"{W}/bin/{sysname}_asl", f"{res}/config.yaml", f"{P}/mav0"]
            jobs.append((sysname, res, cmd, K.start(cmd, f"{res}/log.txt")))
        K.status("running", seq=seq)
        for sysname, res, cmd, p in jobs:
            rc = K.wait(p, [f"{res}/log.txt"])
            traj = f"{res}/traj_tum.txt"
            if os.path.exists(f"{res}/vio.csv"):
                shutil.copy(f"{res}/vio.csv", traj)
            vals = K.evaluate(res, sysname, traj, gt, lever=lever, dataset=ds)
            tail = open(f"{res}/log.txt", errors="replace").read().splitlines()
            done = [l for l in tail if l.startswith("done:")]
            vals["n_poses"] = float(sum(1 for _ in open(traj))) if os.path.exists(traj) else 0.0
            ok = rc == 0 and vals["n_poses"] > 0
            summary[f"{seq}/{sysname}"] = dict(ok=ok, rc=rc, done=done[-1] if done else None,
                                               **{k: vals.get(k) for k in ("ape_rmse", "speed1s_rel_med", "speed3s_rel_med", "speed3s_ratio_med",
                                                                          "gt_path_length_m", "est_path_length_m")})
            print(f"== {seq}/{sysname}: {json.dumps(summary[f'{seq}/{sysname}'])}", flush=True)
            K.gzip_log(f"{res}/log.txt")
            K.report_clearml(f"dynavins/{ds}/{seq}/{sysname}", res,
                             dict(cmd=" ".join(cmd), system=sysname, seq=seq, dataset=ds, launcher=LAUNCHER,
                                  config=" ".join(cfg_args), images="stereo rectified pinhole, all frames"),
                             vals, [LAUNCHER, ds, seq, sysname], ok, rc)
        json.dump(summary, open(f"{OUT}/results/summary.json", "w"), indent=1)
        shutil.rmtree(P, ignore_errors=True)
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
