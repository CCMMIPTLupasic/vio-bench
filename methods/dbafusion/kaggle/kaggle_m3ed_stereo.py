"""Kaggle GPU kernel: DBA-Fusion mono / stereo / stereo_imus on M3ED car_forest_tree_tunnel (car, ~8 m/s, straight road
under trees), where mono DBA-Fusion lost the scale (exp/dbaf-m3ed, 19.10).

Reuses kaggle_stereo.build (droid_backends rebuilt with the OVC stereo baseline instead of DROID's 0.1 m). Data: the
converted sequence from ClearML Dataset m3ed/tree_tunnel (asl cam0+cam1, VN-100T 400 Hz, 6DoF GT of the IMU/body frame,
calib.yaml, dbafusion.yaml); tools/m3ed/stereo_rect.py rectifies both cameras into one 640x400 pinhole, every 3rd
frame (25 -> 8.3 Hz, as the 19.10 mono run). All three variants run on the same rectified images; mono uses the left.

push:  KN=vio-bench-dbaf-m3ed CODE=methods/dbafusion/kaggle/kaggle_m3ed_stereo.py \
       EXTRA_DATASETS='"andreoostanin/vio-bench-dbaf-cache"' KAGGLE_KERNEL_SOURCES='["andreoostanin/vio-bench-dbaf-stereo"]' \
       bash methods/dbafusion/kaggle/push_kaggle.sh
Every job -> ClearML vio-bench / dbafusion/m3ed/<seq>/<variant>, tags kaggle, LAUNCHER.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

# v1-v3 (31.10): tree_tunnel only -> stereo scale x1.21 (ORB-SLAM3 the same). v4: same-day forest + other-day urban car
# sequences to tell a calibration problem of that day from a tunnel-specific one. ClearML vio-bench/datasets m3ed/<name>.
SEQS = {"car_forest_sand_1": "a4aad9baf8ed47a1a0309127ddffde20",
        "car_urban_day_penno_small_loop": "6b6913235b0e4c30851de7d1b26b7769",
        "car_urban_day_horse": "d64d152ebe5e40119cfd526183cc9739"}
VARIANTS = {"mono": [], "stereo": ["--stereo", "--fix_scale"], "stereo_imus": ["--stereo"]}
STRIDE = 3
LAUNCHER = "dbaf-m3ed-stereo-v2"
OUT, TMP = "/kaggle/working", "/tmp/vb"
REPO = f"{TMP}/vio-bench"


def unpack_code():
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/kaggle_common.py", recursive=True)]
    os.makedirs(REPO, exist_ok=True)
    if src:                                            # Kaggle may mount the snapshot already extracted
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))
        assert tars, "code snapshot not found in /kaggle/input"
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    for p in ("scripts", "tools/rover", "tools/m3ed", "methods/dbafusion/kaggle", "methods/dbafusion/scripts"):
        sys.path.insert(0, f"{REPO}/{p}")


def main(seqs=None, dataset="m3ed", stride=STRIDE, rect_scale=0.5, lever=None, launcher=LAUNCHER, cam="OVC stereo rectified 640x400", fps=25):
    """seqs: {name: ClearML dataset id}; lever: None (GT = body/camera) or a file name inside the dataset (e.g. lever.yaml)."""
    seqs = seqs or SEQS
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    import kaggle_stereo as KS
    import stereo_rect
    import yaml
    os.makedirs(KS.CACHE, exist_ok=True)
    K.status("start")
    print(subprocess.run("nvidia-smi; nproc; free -g; df -h /tmp", shell=True, capture_output=True, text=True).stdout, flush=True)
    K.clearml_creds()
    from clearml import Dataset
    summary, built = {}, None
    for SEQ, DATASET_ID in seqs.items():
        src = Dataset.get(dataset_id=DATASET_ID).get_local_copy()
        print("dataset:", src, os.listdir(src), flush=True)
        cal = yaml.safe_load(open(f"{src}/calib.yaml"))
        print("calib cam0:", {k: cal["cam0"][k] for k in ("model", "distortion_model", "intrinsics", "resolution")}, flush=True)
        baseline = stereo_rect.rect_geometry(cal)["baseline"]
        if built is None or abs(built - baseline) > 5e-7:       # droid_backends carries the baseline: rebuild per rig
            weights = KS.build(K, baseline)
            built = baseline
            K.status("build done", baseline=baseline)

        P = f"{TMP}/prep/{SEQ}"
        K.sh(f"{sys.executable} {REPO}/tools/m3ed/stereo_rect.py {src} --out {P} --stride {stride} --scale {rect_scale} "
             f"--defaults {REPO}/methods/dbafusion/configs/rover_t265.yaml")
        rect = K.rect_check(P)
        print("rectification check", rect, flush=True)
        gt = f"{src}/gt_tum.txt"
        gpus = max(1, int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1))
        SCRIPTS = f"{REPO}/methods/dbafusion/scripts"
        jobs = []
        for i, (v, extra) in enumerate(VARIANTS.items()):
            res = f"{OUT}/results/{SEQ}/{v}"
            os.makedirs(res, exist_ok=True)
            cmd = [sys.executable, "-u", f"{SCRIPTS}/run_dbafusion.py", "--dbaf_root", KS.DBAF, "--asl_dir", P,
                   "--config", f"{P}/dbafusion_rect.yaml", "--weights", weights, "--out", f"{res}/raw_result.txt",
                   "--stats", f"{res}/run_stats.json"] + extra
            jobs.append((v, res, cmd))
        done = []
        for k in range(0, len(jobs), gpus):
            batch = [(v, res, cmd, K.start(cmd, f"{res}/log.txt", env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(j)), cwd=KS.DBAF))
                     for j, (v, res, cmd) in enumerate(jobs[k:k + gpus])]
            K.status("running", jobs=[b[0] for b in batch])
            done += [(v, res, cmd, K.wait(p, [f"{res}/log.txt"])) for v, res, cmd, p in batch]
        import to_tum
        from run_depth_exp_colab import init_info
        for v, res, cmd, rc in done:
            traj = f"{res}/traj_tum.txt"
            if os.path.exists(f"{res}/raw_result.txt") and os.path.getsize(f"{res}/raw_result.txt"):
                to_tum.convert(f"{res}/raw_result.txt", traj)
                os.remove(f"{res}/raw_result.txt")
            vals = dict(rect)
            vals.update(K.evaluate(res, v, traj, gt, lever=f"{src}/{lever}" if lever else None, dataset=dataset))
            st = json.load(open(f"{res}/run_stats.json")) if os.path.exists(f"{res}/run_stats.json") else {}
            vals.update({k: x for k, x in st.items() if isinstance(x, (int, float))})
            info = init_info(f"{res}/log.txt") if os.path.exists(f"{res}/log.txt") else {}
            if info.get("alignment_s"):
                vals["alignment_s_last"] = info["alignment_s"][-1]
            json.dump(dict(vals, init=info), open(f"{res}/metrics_flat.json", "w"), indent=1, default=str)
            K.gzip_log(f"{res}/log.txt")
            ok = rc == 0 and os.path.exists(traj) and os.path.getsize(traj) > 0
            summary.setdefault(SEQ, {})[v] = dict(ok=ok, **{k: vals.get(k) for k in ("ape_rmse", "speed1s_rel_med", "speed3s_rel_med", "speed3s_ratio_med",
                                                                 "alignment_s_last")})
            print(f"== {SEQ}/{v}: exit {rc}: {json.dumps(summary[SEQ][v])}", flush=True)
            K.report_clearml(f"dbafusion/{dataset}/{SEQ}/{v}", res,
                             dict(cmd=" ".join(cmd), method="dbafusion", commit=KS.DBAF_COMMIT, seq=SEQ, variant=v, launcher=launcher,
                                  dataset_id=DATASET_ID, cam=cam, rate=f"{fps}/{stride} Hz", baseline_m=baseline),
                             vals, [launcher, dataset, SEQ, v, "stereo" if "stereo" in v else "mono"], ok, rc)
        shutil.rmtree(P, ignore_errors=True)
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
