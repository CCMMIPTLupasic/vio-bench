"""Kaggle script kernel: stereo-inertial DBA-Fusion on ROVER (T265 left+right + BMI055), next to the mono runs (v3/v8).

DBA-Fusion inherits DROID-SLAM's stereo path (i==i edges between left and right feature maps, depth-only Jacobians),
but DROID hardcodes the stereo baseline as 0.1 m; the T265 has 6.35 cm, so droid_backends is rebuilt with
patch_build.py --stereo_baseline (and geom/projective_ops.py patched the same way). Images: cam0+cam1 rectified into one
pinhole frame (undistort_asl.py --stereo, 640x480, hfov 100 as mono), T_imu_cam = T_imu_rect.

push:  KN=vio-bench-dbaf-stereo CODE=methods/dbafusion/kaggle/kaggle_stereo.py \
       EXTRA_DATASETS='"andreoostanin/vio-bench-dbaf-cache"' bash methods/dbafusion/kaggle/push_kaggle.sh
inputs  code snapshot (vio-bench-code), clearml-creds, vio-bench-dbaf-cache (gtsam tarball, lietorch wheel, droid.pth)
outputs /kaggle/working/cache/   stereo droid_backends wheel (+ gtsam/lietorch if rebuilt) for the next version
        /kaggle/working/results/<seq>/<variant>/  traj_tum.txt, run_stats.json, eval_*, speed_*.json, log.txt.gz
Every job -> ClearML vio-bench / dbafusion/rover/<seq>/<variant>, tags kaggle, LAUNCHER, stereo.
Both T4s are used: the two variants of a sequence run side by side.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading

# ------------------------------------------------------------------ experiment
SEQS = ["park_2023-07-31", "campus_small_2024-02-19", "garden_small_2024-05-29_1"]   # park first: mono fails there
VARIANTS = {"stereo": ["--fix_scale"],          # scale from the stereo baseline, VI init keeps s = 1
            "stereo_imus": []}                  # VI init re-estimates s from the IMU (should come out ~1)
LAUNCHER = "dbaf-stereo-v1"
# ------------------------------------------------------------------ pins (= kaggle_run.py)
DBAF_REPO = "https://github.com/GREAT-WHU/DBA-Fusion.git"
DBAF_COMMIT = "2c658a3be747247ed0b17af4aef42831ed5e7310"
GTSAM_REPO = "https://github.com/yuxuanzhou97/gtsam.git"
GTSAM_COMMIT = "c93ea5ba01dec1bf909ba9392fbe84975cb75a82"
WEIGHTS_GDRIVE_ID = "1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh"

OUT = "/kaggle/working"
CACHE = f"{OUT}/cache"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
DBAF = f"{TMP}/DBA-Fusion"
PREP = f"{TMP}/prep"


def unpack_code():
    src = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p))))
           for p in glob.glob("/kaggle/input/**/methods/dbafusion/scripts/run_dbafusion.py", recursive=True)]
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))
        assert tars, "code snapshot not found in /kaggle/input"
        os.makedirs(REPO, exist_ok=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    sys.path.insert(0, f"{REPO}/scripts")
    sys.path.insert(0, f"{REPO}/tools/rover")


def py_ok(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    print((r.stdout.strip() or r.stderr.strip()[-600:])[:800], flush=True)
    return r.returncode == 0


def build(K, baseline):
    """gtsam fork (cached tarball or build), lietorch (cached wheel or build), droid_backends with the T265 baseline."""
    sh, find_inputs, status = K.sh, K.find_inputs, K.status
    import torch
    CAP = "%d.%d" % torch.cuda.get_device_capability(0)
    PYV = "%d.%d" % sys.version_info[:2]
    KEY = f"py{PYV}_torch{torch.__version__.replace('+', '_')}_sm{CAP.replace('.', '')}"
    print(f"GPU {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()} sm_{CAP} | python {PYV} | torch {torch.__version__} | key {KEY}", flush=True)
    SCRIPTS = f"{REPO}/methods/dbafusion/scripts"
    sh("apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential cmake ninja-build "
       "libboost-all-dev libeigen3-dev unzip wget curl rsync >/dev/null && cmake --version | head -1")
    sh(f"{sys.executable} -m pip -q install evo==1.37.1 gdown pyyaml pyparsing setuptools wheel 'pybind11>=2.13,<3' scipy 2>&1 | tail -3")
    status("deps ready")
    if not os.path.isdir(f"{DBAF}/.git"):
        sh(f"git clone -q {DBAF_REPO} {DBAF}")
    sh(f"cd {DBAF} && git checkout -q {DBAF_COMMIT} && git rev-parse HEAD")
    for i in range(4):
        try:
            sh(f"cd {DBAF} && git submodule update --init --recursive -q")
            break
        except RuntimeError as e:
            print(f"submodules attempt {i + 1} failed: {e}", flush=True)
            __import__("time").sleep(60)

    # --- gtsam fork
    gtsam_check = "import gtsam; assert all(hasattr(gtsam, n) for n in ('BA2GTSAM','VelFactor','marginalizeOut')); print('gtsam custom OK')"
    gtar_name = f"gtsam-{GTSAM_COMMIT[:8]}-py{PYV}.tar.gz"
    if not py_ok(gtsam_check):
        for t in find_inputs(gtar_name + "*"):
            sh(f"{sys.executable} {SCRIPTS}/gtsam_cache.py unpack {t} && ldconfig")
            break
    if not py_ok(gtsam_check):
        status("building gtsam")
        g = f"{TMP}/gtsam"
        sh(f"git clone -q {GTSAM_REPO} {g} && cd {g} && git checkout -q {GTSAM_COMMIT}")
        sh(f"sed -i 's/namespace serialization {{ struct U; }}/namespace serialization {{ struct U{{}}; }}/' {g}/gtsam/base/std_optional_serialization.h")
        pb = subprocess.run([sys.executable, "-m", "pybind11", "--cmakedir"], capture_output=True, text=True).stdout.strip()
        flags = (f"-DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_PYTHON=ON -DGTSAM_PYTHON_VERSION={PYV} -DPYTHON_EXECUTABLE={sys.executable} "
                 "-DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_TIMING_ALWAYS=OFF "
                 "-DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_UNSTABLE_BUILD_PYTHON=OFF -DGTSAM_WITH_TBB=OFF "
                 "-DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_INSTALL_PREFIX=/usr/local")
        for use_sys_pb in (True, False):
            try:
                sh(f"rm -rf {g}/build && mkdir {g}/build && cd {g}/build && cmake .. {flags}" + (f" -Dpybind11_DIR={pb}" if use_sys_pb else ""), every=10)
                sh(f"cd {g}/build && make -j$(nproc) && make install && ldconfig && make python-install", every=60)
                break
            except RuntimeError as e:
                if not use_sys_pb:
                    raise
                print("gtsam with system pybind11 failed, retrying with bundled pybind11:", e, flush=True)
        assert py_ok(gtsam_check), "gtsam built but custom API missing"
        sh(f"{sys.executable} {SCRIPTS}/gtsam_cache.py pack {CACHE}/{gtar_name}")
    status("gtsam ready")

    # --- extensions: patch the checkout first (projective_ops.py is read at runtime, the .cu at build time)
    b = f"{baseline:.6f}"
    tag = f"stereo{b[2:]}"
    env = dict(os.environ, MAX_JOBS=str(min(4, os.cpu_count() or 2)), TORCH_CUDA_ARCH_LIST=CAP,
               CUDA_HOME=os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    wheels = f"{CACHE}/wheels/{KEY}"
    os.makedirs(wheels, exist_ok=True)

    def fixname(w):                                    # Kaggle datasets drop the '+' of the local version
        fixed = f"{TMP}/{os.path.basename(w).replace('0dbafusion', '0+dbafusion').replace('2dbafusion', '2+dbafusion')}"
        shutil.copy(w, fixed)
        return fixed

    lt_check = ("import torch, lietorch; from lietorch import SE3; x=SE3.Random(8,device='cuda'); "
                "e=(x*x.inv()).log().abs().max().item(); assert e<1e-4, e; print('lietorch OK', e)")
    db_check = ("import torch, importlib.metadata as m, droid_backends; v=m.version('droid_backends'); "
                f"assert '{tag}' in v, v; print('droid_backends', v)")
    eigen = ""
    for attempt in ("", "--eigen_dir /usr/include/eigen3"):
        try:
            sh(f"{sys.executable} {SCRIPTS}/patch_build.py --root {DBAF} --arch {CAP} --stereo_baseline {baseline} {attempt}")
            eigen = attempt
            break
        except RuntimeError:
            if attempt:
                raise
    cached_lt = [fixname(w) for w in find_inputs("lietorch-*dbafusion*.whl")]
    if cached_lt:
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {cached_lt[0]}")
    if not py_ok(lt_check):
        status("building lietorch")
        for e in dict.fromkeys([eigen, "--eigen_dir /usr/include/eigen3"]):
            try:
                sh(f"{sys.executable} {SCRIPTS}/patch_build.py --root {DBAF} --arch {CAP} --stereo_baseline {baseline} {e}")
                sh(f"cd {DBAF} && rm -rf build && {sys.executable} setup_lietorch.py bdist_wheel -d {wheels}", env=env, every=20)
                break
            except RuntimeError as err:
                if e:
                    raise
                print("lietorch build failed, retrying with system Eigen:", err, flush=True)
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {wheels}/lietorch*.whl")
        assert py_ok(lt_check)
    cached_db = [fixname(w) for w in find_inputs(f"droid_backends-*{tag}*.whl")]
    if cached_db:
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {cached_db[0]}")
    if not py_ok(db_check):
        status("building droid_backends", baseline=b)
        for e in dict.fromkeys([eigen, "--eigen_dir /usr/include/eigen3"]):
            try:
                sh(f"{sys.executable} {SCRIPTS}/patch_build.py --root {DBAF} --arch {CAP} --stereo_baseline {baseline} {e}")
                sh(f"cd {DBAF} && rm -rf build && {sys.executable} setup_droid_backends.py bdist_wheel -d {wheels}", env=env, every=20)
                break
            except RuntimeError as err:
                if e:
                    raise
                print("droid_backends build failed, retrying with system Eigen:", err, flush=True)
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {wheels}/droid_backends*{tag}*.whl")
        assert py_ok(db_check)
    assert f"[-{b}, 0.0, 0.0" in open(f"{DBAF}/dbaf/geom/projective_ops.py").read()
    status("extensions ready", baseline=b)

    weights = f"{CACHE}/droid.pth"
    if not os.path.exists(weights):
        cached = find_inputs("droid.pth")
        if cached:
            shutil.copy(cached[0], weights)
        else:
            sh(f"{sys.executable} -m gdown --id {WEIGHTS_GDRIVE_ID} -O {weights}.part && mv {weights}.part {weights}")
    return weights


def prep(K, seq):
    """Stereo ASL -> rectified pair (every 4th frame = 7.5 Hz, as mono stride 4) + GT; raw frames deleted afterwards."""
    P = f"{PREP}/{seq}"
    if os.path.exists(f"{P}/READY"):
        return P
    D = K.fetch_asl(seq, stereo=True)
    K.sh(f"cd {REPO} && {sys.executable} {REPO}/tools/rover/undistort_asl.py {D} --stereo --size 640 480 --hfov 100.0 --stride 4 "
         f"--out {P}/undist --force", every=50)
    shutil.copy(f"{D}/gt_tum.txt", P)
    rc = K.rect_check(f"{P}/undist")
    print(f"prep {seq}: rectification check {rc}", flush=True)
    json.dump(rc, open(f"{P}/rect_check.json", "w"))
    shutil.rmtree(D, ignore_errors=True)
    open(f"{P}/READY", "w").write(seq)
    return P


def run_seq(K, seq, P, weights):
    """Both variants of one sequence, one per GPU, then evaluation + one ClearML task each."""
    import numpy as np
    gpus = max(1, int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1))
    SCRIPTS = f"{REPO}/methods/dbafusion/scripts"
    cfg = f"{REPO}/methods/dbafusion/configs/rover_t265.yaml"
    jobs = []
    for i, (v, extra) in enumerate(VARIANTS.items()):
        res = f"{OUT}/results/{seq}/{v}"
        os.makedirs(res, exist_ok=True)
        cmd = [sys.executable, "-u", f"{SCRIPTS}/run_dbafusion.py", "--dbaf_root", DBAF, "--asl_dir", f"{P}/undist", "--config", cfg,
               "--weights", weights, "--out", f"{res}/raw_result.txt", "--stats", f"{res}/run_stats.json", "--stereo",
               "--set", "stride=1"] + extra
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % gpus))
        jobs.append((v, res, cmd, env))
    procs = []
    for k in range(0, len(jobs), gpus):                         # at most one job per GPU
        batch = [(v, res, cmd, K.start(cmd, f"{res}/log.txt", env=env, cwd=DBAF)) for v, res, cmd, env in jobs[k:k + gpus]]
        K.status("running", seq=seq, jobs=[b[0] for b in batch])
        for v, res, cmd, p in batch:
            procs.append((v, res, cmd, K.wait(p, [f"{res}/log.txt"])))
    sys.path.insert(0, SCRIPTS)
    import to_tum
    from run_depth_exp_colab import init_info
    rect = json.load(open(f"{P}/rect_check.json"))
    out = {}
    for v, res, cmd, rc in procs:
        traj = f"{res}/traj_tum.txt"
        if os.path.exists(f"{res}/raw_result.txt") and os.path.getsize(f"{res}/raw_result.txt"):
            to_tum.convert(f"{res}/raw_result.txt", traj)
            os.remove(f"{res}/raw_result.txt")
        vals = dict(rect)
        vals.update(K.evaluate(res, v, traj, f"{P}/gt_tum.txt"))
        st = json.load(open(f"{res}/run_stats.json")) if os.path.exists(f"{res}/run_stats.json") else {}
        vals.update({k: x for k, x in st.items() if isinstance(x, (int, float))})
        info = init_info(f"{res}/log.txt") if os.path.exists(f"{res}/log.txt") else {}
        if info.get("alignment_s"):
            vals["alignment_s_last"] = info["alignment_s"][-1]
        json.dump(dict(vals, init=info), open(f"{res}/metrics_flat.json", "w"), indent=1, default=str)
        series = {}
        if os.path.exists(traj) and os.path.getsize(traj):           # estimated speed vs time (diagnostics)
            d = np.loadtxt(traj, ndmin=2)
            if len(d) > 2:
                sp = np.linalg.norm(np.diff(d[:, 1:4], axis=0), axis=1) / np.maximum(np.diff(d[:, 0]), 1e-3)
                series["speed"] = {"|v| est": [(int((d[i, 0] - d[0, 0]) * 10), sp[i]) for i in range(0, len(sp), max(1, len(sp) // 2000))]}
        K.gzip_log(f"{res}/log.txt")
        ok = rc == 0 and os.path.exists(traj) and os.path.getsize(traj) > 0
        print(f"== {seq}/{v}: exit {rc}, ok {ok}: " + json.dumps({k: vals.get(k) for k in ("ape_rmse", "speed3s_rel_med", "speed1s_rel_med",
                                                                                              "speed3s_ratio_med", "alignment_s_last")}), flush=True)
        K.report_clearml(f"dbafusion/rover/{seq}/{v}", res,
                         dict(cmd=" ".join(cmd), method="dbafusion", commit=DBAF_COMMIT, gtsam=GTSAM_COMMIT, seq=seq, variant=v,
                              launcher=LAUNCHER, cam="T265 stereo rectified 640x480 hfov100", rate="7.5 Hz (every 4th frame)",
                              gpu=subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader -i 0", shell=True,
                                                 capture_output=True, text=True).stdout.strip()),
                         vals, [LAUNCHER, "stereo", "dbafusion", "rover", seq, v], ok, rc, series)
        out[v] = dict(ok=ok, **{k: vals.get(k) for k in ("ape_rmse", "speed1s_rel_med", "speed3s_rel_med", "speed3s_ratio_med")})
    return out


def main():
    for d in (CACHE, TMP, PREP):
        os.makedirs(d, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    import rovercalib
    K.status("start")
    print(subprocess.run("nvidia-smi; nproc; free -g; df -h /tmp /kaggle/working", shell=True, capture_output=True, text=True).stdout, flush=True)
    import torch
    assert torch.cuda.is_available(), "no GPU: enable_gpu in kernel-metadata.json"
    K.clearml_creds()
    baseline = rovercalib.stereo_rectified(rovercalib.load(f"{REPO}/tools/rover/calib/calib_t265.yaml"))["baseline"]

    preps, errs = {}, {}

    def prep_all():                                    # data in the background while the extensions compile
        for s in SEQS:
            try:
                preps[s] = prep(K, s)
            except Exception as e:
                errs[s] = repr(e)
                print(f"!! prep {s}: {e!r}"[:400], flush=True)
    th = threading.Thread(target=prep_all, daemon=True)
    th.start()
    weights = build(K, baseline)
    K.status("build done")
    summary = {}
    for s in SEQS:
        while s not in preps and s not in errs:
            th.join(timeout=30)
        if s in errs:
            summary[s] = {"prep_failed": errs[s]}
            continue
        summary[s] = run_seq(K, s, preps[s], weights)
        shutil.rmtree(preps[s], ignore_errors=True)
        json.dump(summary, open(f"{OUT}/results/summary.json", "w"), indent=1)
        if not any(r.get("ok") for r in summary[s].values()):     # fail fast: nothing works on this sequence
            raise RuntimeError(f"all variants failed on {s}: {summary[s]}")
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
