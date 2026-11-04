"""Kaggle CPU script kernel: ORB-SLAM3 stereo-inertial (and mono-inertial as the paired baseline) on ROVER, 3 runs each.

Same build as methods/orbslam3/Dockerfile (ORB-SLAM3 4452a3c + patches/, Pangolin v0.8, headless), same run script
(run.sh, /workspace -> the code snapshot) and settings (config/rover_t265_{stereo,mono}_inertial.yaml: raw T265 fisheye,
KannalaBrandt8, all frames 30 Hz, loop closing off). The 29.10 stereo run was local, one run per sequence and speed only;
this one gives 3 runs (stereo IMU init sometimes segfaults), APE + speed, and ClearML.

push:  GPU=0 KN=vio-bench-orbslam3 CODE=methods/orbslam3/kaggle_orbslam3.py bash methods/dbafusion/kaggle/push_kaggle.sh
outputs /kaggle/working/results/orbslam3_<mode>/<seq>/  traj_tum_run<k>.txt, log.txt.gz, eval_run<k>/, speed_run<k>.json
        /kaggle/working/cache/orbslam3-build.tar.gz   built tree for a later version (input it via kernel_sources)
Every (seq, mode) -> ClearML vio-bench / orbslam3/rover/<seq>/<mode> with per-run and median values.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

SEQS = ["park_2023-07-31", "campus_small_2024-02-19", "garden_small_2024-05-29_1"]
MODES = [("stereo_inertial", "rover_t265_stereo_inertial.yaml"), ("mono_inertial", "rover_t265_mono_inertial.yaml")]
RUNS = 3
LAUNCHER = "orbslam3-kaggle-v1"
ORBSLAM3_COMMIT = "4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4"
PANGOLIN_TAG = "v0.8"

OUT = "/kaggle/working"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
ORB = "/opt/ORB_SLAM3"


def unpack_code():
    tars = sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))
    src = [os.path.dirname(os.path.dirname(os.path.dirname(p)))
           for p in glob.glob("/kaggle/input/**/methods/orbslam3/run.sh", recursive=True)]
    os.makedirs(REPO, exist_ok=True)
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        assert tars, "code snapshot not found in /kaggle/input"
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    sys.path.insert(0, f"{REPO}/scripts")


def build(K):
    exe = f"{ORB}/Examples/Stereo-Inertial/stereo_inertial_euroc"
    cached = K.find_inputs("orbslam3-build.tar.gz")
    if cached and not os.path.exists(exe):
        K.sh(f"tar -xzf {cached[0]} -C / && ldconfig")
    K.sh("apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends "
         "build-essential cmake git pkg-config libeigen3-dev libopencv-dev libboost-serialization-dev libssl-dev "
         "libgl1-mesa-dev libglew-dev libepoxy-dev libegl1-mesa-dev libwayland-dev libxkbcommon-dev wayland-protocols "
         "libpng-dev libjpeg-dev gawk >/dev/null && cmake --version | head -1")
    if os.path.exists(exe) and subprocess.run(f"ldd {exe} | grep -q 'not found'", shell=True).returncode != 0:
        print("ORB-SLAM3 from cache", flush=True)
        return
    K.status("building Pangolin")
    j = os.cpu_count() or 4                           # Kaggle image has GCC 13: Pangolin v0.8 / ORB-SLAM3 miss <cstdint>
    K.sh(f"rm -rf /opt/Pangolin && git clone -q --depth 1 --branch {PANGOLIN_TAG} https://github.com/stevenlovegrove/Pangolin.git /opt/Pangolin "
         f"&& cmake -S /opt/Pangolin -B /opt/Pangolin/build -DCMAKE_BUILD_TYPE=Release -DBUILD_TOOLS=OFF -DBUILD_EXAMPLES=OFF "
         f"-DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_CXX_FLAGS='-include cstdint' "
         f"&& cmake --build /opt/Pangolin/build -j{j} && cmake --install /opt/Pangolin/build && ldconfig", every=100)
    K.status("building ORB-SLAM3")
    K.sh(f"rm -rf {ORB} && git clone -q https://github.com/UZ-SLAMLab/ORB_SLAM3.git {ORB} && git -C {ORB} checkout -q {ORBSLAM3_COMMIT} "
         f"&& cd {ORB} && for p in {REPO}/methods/orbslam3/patches/*.patch; do echo apply $p; git apply $p; done")
    K.sh(f"cd {ORB} && cmake -S Thirdparty/DBoW2 -B Thirdparty/DBoW2/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-include cstdint' && cmake --build Thirdparty/DBoW2/build -j{j} "
         f"&& cmake -S Thirdparty/g2o -B Thirdparty/g2o/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-include cstdint' && cmake --build Thirdparty/g2o/build -j{j} "
         f"&& tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary", every=100)
    K.sh(f"cd {ORB} && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS='-include cstdint' && cmake --build build -j{j}", every=100)
    assert os.path.exists(exe) and os.path.exists(f"{ORB}/Examples/Monocular-Inertial/mono_inertial_euroc")
    os.makedirs(f"{OUT}/cache", exist_ok=True)
    K.sh(f"tar -czf {OUT}/cache/orbslam3-build.tar.gz -C / opt/ORB_SLAM3/lib opt/ORB_SLAM3/Thirdparty/DBoW2/lib "
         f"opt/ORB_SLAM3/Thirdparty/g2o/lib opt/ORB_SLAM3/Examples opt/ORB_SLAM3/Vocabulary/ORBvoc.txt usr/local/lib/libpango* "
         f"usr/local/lib/libtinyobj* 2>/dev/null || true")


def run_one(K, seq, D, mode, settings, dataset="rover", lever="rover", launcher=LAUNCHER):
    """3 runs of one (seq, mode) through run.sh, evaluation per run, one ClearML task orbslam3/<dataset>/<seq>/<mode>.
    settings: file name in methods/orbslam3/config or an absolute path; lever: "rover" = T265 prism arm, None = GT is the body pose."""
    import numpy as np
    lever = K.CALIB if lever == "rover" else lever
    settings = settings if os.path.isabs(settings) else f"{REPO}/methods/orbslam3/config/{settings}"
    res = f"{OUT}/results/orbslam3_{mode}/{seq}"
    os.makedirs(res, exist_ok=True)
    cmd = ["bash", f"{REPO}/methods/orbslam3/run.sh", dataset, seq, mode, settings, "--runs", str(RUNS)]
    K.status("running", seq=seq, mode=mode)
    p = K.start(cmd, f"{res}/runner.log", env=dict(os.environ, ORB_SLAM3_ROOT=ORB))
    rc = K.wait(p, [f"{res}/runner.log"])
    wd = f"/workspace/results/orbslam3_{mode}/{dataset}/{seq}"           # run.sh output dir
    for f in glob.glob(f"{wd}/*"):
        shutil.copy(f, res)
    vals, per_run = {}, {}
    for k in range(1, RUNS + 1):
        traj = f"{res}/traj_tum_run{k}.txt"
        r = K.evaluate(res, f"run{k}", traj, f"{D}/gt_tum.txt", lever=lever, dataset=dataset)
        per_run[k] = r
        for key, x in r.items():
            vals[f"run{k}_{key}"] = x
    ok_runs = [r for r in per_run.values() if "ape_rmse" in r]
    for key in ("ape_rmse", "ape_max", "speed1s_rel_med", "speed3s_rel_med", "speed3s_ratio_med", "speed1s_ratio_med"):
        xs = [r[key] for r in ok_runs if key in r]
        if xs:
            vals[f"{key}_median"] = float(np.median(xs))
    vals["runs_ok"] = len(ok_runs)
    log = open(f"{res}/log.txt", errors="replace").read() if os.path.exists(f"{res}/log.txt") else ""
    vals["map_resets"] = log.count("Reseting active map") + log.count("Resetting active map")
    vals["segfaults"] = log.count("exit=139")
    for k in range(1, RUNS + 1):
        n = f"{res}/traj_tum_run{k}.txt"
        vals[f"run{k}_poses"] = sum(1 for _ in open(n)) if os.path.exists(n) else 0
    json.dump(dict(vals, per_run=per_run), open(f"{res}/metrics_flat.json", "w"), indent=1)
    K.gzip_log(f"{res}/log.txt")
    ok = len(ok_runs) > 0
    print(f"== {seq}/{mode}: exit {rc}, runs ok {len(ok_runs)}/{RUNS}: "
          + json.dumps({k: vals.get(k) for k in ("ape_rmse_median", "speed3s_rel_med_median", "speed1s_rel_med_median")}), flush=True)
    K.report_clearml(f"orbslam3/{dataset}/{seq}/{mode}", res,
                     dict(cmd=" ".join(cmd), method="orbslam3", commit=ORBSLAM3_COMMIT, seq=seq, mode=mode, runs=RUNS, launcher=launcher,
                          settings=open(settings).read()[:20000],
                          cpu=subprocess.run("nproc; lscpu | grep 'Model name'", shell=True, capture_output=True, text=True).stdout.strip()),
                     vals, [launcher, "orbslam3", dataset, seq, mode, "stereo" if mode.startswith("stereo") else "mono"], ok, rc)
    return dict(ok=ok, **{k: vals.get(k) for k in ("ape_rmse_median", "speed1s_rel_med_median", "speed3s_rel_med_median", "runs_ok")})


def main():
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    K.STALL_S = 60 * 60                     # ORB-SLAM3 can be silent for long stretches; a run is ~real time
    K.status("start")
    print(subprocess.run("nproc; free -g; df -h /tmp /kaggle/working", shell=True, capture_output=True, text=True).stdout, flush=True)
    K.clearml_creds()
    K.sh(f"{sys.executable} -m pip -q install evo==1.37.1 pyyaml scipy 2>&1 | tail -2")
    if os.path.islink("/workspace") or not os.path.exists("/workspace"):
        if os.path.islink("/workspace"):
            os.remove("/workspace")
        os.symlink(REPO, "/workspace")              # run.sh reads /workspace/data/..., writes /workspace/results/...
    build(K)
    K.status("build done")
    summary = {}
    for seq in SEQS:
        try:
            D = K.fetch_asl(seq, stereo=True)
        except Exception as e:
            summary[seq] = {"fetch_failed": repr(e)[:300]}
            print(f"!! fetch {seq}: {e!r}"[:400], flush=True)
            continue
        summary[seq] = {m: run_one(K, seq, D, m, s) for m, s in MODES}
        shutil.rmtree(D, ignore_errors=True)
        json.dump(summary, open(f"{OUT}/results/summary.json", "w"), indent=1)
        if not summary[seq]["stereo_inertial"]["ok"] and not summary[seq]["mono_inertial"]["ok"]:
            raise RuntimeError(f"ORB-SLAM3 produced nothing on {seq}: {summary[seq]}")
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
