"""Kaggle script kernel: build MASt3R-Fusion and VIGS-SLAM and run both on ROVER (park / campus / garden), each with
and without D435i depth, to compare with DBA-Fusion (methods/dbafusion, results 23.10).

Same pattern as methods/dbafusion/kaggle/kaggle_run.py
(push: KN=vio-bench-ffvio CODE=methods/ff_vio_kaggle/kaggle_ffvio.py bash methods/dbafusion/kaggle/push_kaggle.sh):
  inputs  /kaggle/input/<code dataset>/  vio-bench code snapshot
          /kaggle/input/<cache>/          optional: vio-bench-dbaf-cache (lietorch wheel) and/or an earlier output of this
                                          kernel (cache/{gtsam-*,wheels,m3f_ckpt,vigs_ckpt}, prep/<seq>.tar)
  outputs /kaggle/working/cache/          gtsam (with gtsam_unstable) tarball, wheels, MASt3R + Omnidata checkpoints
          /kaggle/working/prep/<seq>.tar  prepared sequence (undist/ 640x480 every 4th frame, d435i_on_t265.npz, gt_tum.txt)
          /kaggle/working/results/<tag>/<seq>/<method>_<variant>/  traj_tum.txt, run_stats.json, log.txt.gz, ...
          /kaggle/working/STATUS.json
Both T4s are used: a queue of (sequence, method, variant) jobs, one job per GPU at a time.
"""
import glob
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time

# ------------------------------------------------------------------ experiment
SEQS = ["park_2023-07-31", "campus_small_2024-02-19", "garden_small_2024-05-29_1"]   # park first: DBA-Fusion fails there
# (method, variant, extra args[, only these seqs]); v6 (25.10) ran m3f vi / vi_d435 on all three: diverged after ~60 s
JOBS = [("vigs", "vi", []),                                       # VIGS-SLAM: mono camera + IMU (+ Omnidata depth prior)
        ("vigs", "vi_d435", ["--depth_npz", "{npz}"]),             # D435i metric prior instead of Omnidata, s = 1
        ("m3f", "vi_lowrw", ["--config", "{repo}/methods/mast3r_fusion/configs/base_rover_lowrw.yaml"],
         ("park_2023-07-31", "garden_small_2024-05-29_1"))]      # MASt3R-Fusion with EuRoC-like bias random walk
SMOKE = None                                                      # user: full runs only                   # None to skip
# ------------------------------------------------------------------ pins
M3F_REPO = "https://github.com/GREAT-WHU/MASt3R-Fusion.git"
M3F_COMMIT = "f4469ea8e05a9b556611033871b94c3da3cb5164"
GTSAM_REPO = "https://github.com/yuxuanzhou97/gtsam.git"
GTSAM_COMMIT = "a618b15277dba5dc08504729f18f969b9433044e"            # "add MASt3R-Fusion support" (DBA-Fusion: c93ea5b)
CKPT_URL = "https://download.europe.naverlabs.com/ComputerVision/MASt3R/"
VIGS_REPO = "https://github.com/cvg/VIGS-SLAM.git"
VIGS_COMMIT = "22ffe24c6df81d0bf63bd20057565c00c51d2996"
VIGS_CKPT_URL = "https://zenodo.org/records/10447888/files/"
VIGS_CKPTS = ["omnidata_dpt_depth_v2.ckpt", "omnidata_dpt_normal_v2.ckpt"]
CKPTS = ["MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
         "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth",
         "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl"]

OUT = "/kaggle/working"
CACHE = f"{OUT}/cache"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
M3F = f"{TMP}/MASt3R-Fusion"
VIGS = f"{TMP}/VIGS-SLAM"
PREP = f"{TMP}/prep"
T0 = time.time()


def status(stage, **kw):
    json.dump(dict(stage=stage, elapsed_min=round((time.time() - T0) / 60, 1), **kw), open(f"{OUT}/STATUS.json", "w"), indent=1)
    print(f"##### [{(time.time() - T0) / 60:6.1f} min] {stage} {kw if kw else ''}", flush=True)


def sh(cmd, env=None, every=25):
    print("$", cmd[:300], flush=True)
    p = subprocess.Popen(["/bin/bash", "-c", "set -o pipefail; " + cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    tail = []
    for i, line in enumerate(p.stdout):
        tail = (tail + [line])[-60:]
        if i % every == 0 or "rror" in line:
            print(line, end="", flush=True)
    p.wait()
    if p.returncode:
        print("".join(tail), flush=True)
        raise RuntimeError(f"failed (exit {p.returncode}): {cmd[:200]}")


def py_ok(code, cwd=None):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=cwd)
    print(r.stdout.strip()[-1000:] + ("\n" + r.stderr.strip()[-2500:] if r.returncode else ""), flush=True)
    return r.returncode == 0


def find_inputs(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def retry(cmd, n=4, wait=60):
    for i in range(n):
        try:
            return sh(cmd)
        except RuntimeError as e:
            if i == n - 1:
                raise
            print(f"attempt {i + 1} failed: {e}", flush=True)
            time.sleep(wait)


def build(PYV, CAP, KEY):
    wheels = f"{CACHE}/wheels/{KEY}"
    os.makedirs(wheels, exist_ok=True)
    env = dict(os.environ, MAX_JOBS=str(min(4, os.cpu_count() or 2)), TORCH_CUDA_ARCH_LIST=CAP,
               CUDA_HOME=os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    sh("apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential cmake ninja-build "
       "libboost-all-dev libeigen3-dev unzip wget curl rsync >/dev/null && cmake --version | head -1")
    sh(f"{sys.executable} -m pip -q install evo==1.37.1 clearml gdown pyyaml pyparsing setuptools wheel 'pybind11>=2.13,<3' scipy einops natsort "
       "pykdtree plyfile h5py roma scikit-learn trimesh 'huggingface-hub>=0.22' faiss-cpu cython "
       "munch torchmetrics timm rich imageio pyopengl pyglm imgviz glfw 2>&1 | tail -3")
    try:                                                    # VIGS imu.py: binary wheel if there is one, else build
        sh(f"{sys.executable} -m pip -q install sophuspy")
    except RuntimeError:
        sh(f"{sys.executable} -m pip -q install --no-deps --no-binary=sophuspy --no-build-isolation sophuspy", every=20)
    status("deps ready")

    # --- gtsam fork with gtsam_unstable (ExPoseConstraintFactor) and the MASt3R-Fusion factors
    check = ("import gtsam, gtsam_unstable; assert hasattr(gtsam, 'Align2GTSAM_factors') and hasattr(gtsam, 'marginalizeOut'); "
             "assert hasattr(gtsam_unstable, 'ExPoseConstraintFactor'); print('gtsam custom OK')")
    gtar = f"gtsam-{GTSAM_COMMIT[:8]}-unstable-py{PYV}.tar.gz"
    if not py_ok(check):
        for t in find_inputs(gtar + "*"):
            sh(f"{sys.executable} {REPO}/methods/dbafusion/scripts/gtsam_cache.py unpack {t} && ldconfig")
            break
    if not py_ok(check):
        status("building gtsam")
        g = f"{TMP}/gtsam"
        sh(f"rm -rf {g} && git clone -q {GTSAM_REPO} {g} && cd {g} && git checkout -q {GTSAM_COMMIT}")
        sh(f"sed -i 's/namespace serialization {{ struct U; }}/namespace serialization {{ struct U{{}}; }}/' {g}/gtsam/base/std_optional_serialization.h")
        pb = subprocess.run([sys.executable, "-m", "pybind11", "--cmakedir"], capture_output=True, text=True).stdout.strip()
        flags = (f"-DCMAKE_BUILD_TYPE=Release -DGTSAM_BUILD_PYTHON=ON -DGTSAM_PYTHON_VERSION={PYV} -DPYTHON_EXECUTABLE={sys.executable} "
                 "-DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_TIMING_ALWAYS=OFF "
                 "-DGTSAM_BUILD_UNSTABLE=ON -DGTSAM_UNSTABLE_BUILD_PYTHON=ON -DGTSAM_WITH_TBB=OFF "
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
        assert py_ok(check), "gtsam built but custom API missing"
        sh(f"{sys.executable} {REPO}/methods/dbafusion/scripts/gtsam_cache.py pack {CACHE}/{gtar}")
    status("gtsam ready")

    # --- lietorch: the wheel built for DBA-Fusion (same library, patched for this torch) from vio-bench-dbaf-cache
    lt_check = ("import torch, lietorch; x = lietorch.Sim3.Random(8, device='cuda'); e = (x * x.inv()).log().abs().max().item(); "
                "assert e < 1e-4, e; print('lietorch Sim3 OK', e)")
    if not py_ok(lt_check):
        for w in find_inputs("lietorch-*.whl"):
            fixed = f"{TMP}/{os.path.basename(w).replace('0dbafusion', '0+dbafusion').replace('2dbafusion', '2+dbafusion')}"
            shutil.copy(w, fixed)
            sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {fixed}")
            if py_ok(lt_check):
                break
    if not py_ok(lt_check):
        status("building lietorch")
        retry(f"{sys.executable} -m pip -q install --no-build-isolation 'git+https://github.com/princeton-vl/lietorch.git'")
        assert py_ok(lt_check)
    status("lietorch ready")

    # --- MASt3R-Fusion checkout (+ eigen submodule only; the viewer's pyimgui is not needed)
    if not os.path.isdir(f"{M3F}/.git"):
        retry(f"git clone -q {M3F_REPO} {M3F}")
    sh(f"cd {M3F} && git checkout -q {M3F_COMMIT} && git rev-parse HEAD")
    retry(f"cd {M3F} && git submodule update --init -q thirdparty/eigen")
    sh(f"cd {M3F} && sed -i 's/np\\.unicode_/np.str_/g' mast3r_fusion/dataloader.py"                     # numpy 2
       f" && sed -i -E '/-gencode=arch=compute_[0-9]+,code=sm_[0-9]+/{{/compute_{CAP.replace('.', '')},/!d}}' setup.py"   # this GPU only
       " && sed -i -E 's/(AT_DISPATCH_[A-Z_]+\\()(\\w+)\\.type\\(\\)/\\1\\2.scalar_type()/' mast3r_fusion/backend/src/*.cu"   # torch>=2.9
       " && sed -i 's/torch::linalg::linalg_norm(dx, std::optional<c10::Scalar>(), {}, false, {})/dx.norm()/' mast3r_fusion/backend/src/gn_kernels.cu"  # removed C++ API; ord=None on 2-D = Frobenius = dx.norm()
       " && grep -n gencode setup.py && grep -n 'AT_DISPATCH\\|delta_norm = ' mast3r_fusion/backend/src/*.cu")
    be_check = "import torch, mast3r_fusion_backends; print('mast3r_fusion_backends OK')"
    if not py_ok(be_check):
        cached = glob.glob(f"{wheels}/mast3r_fusion*.whl") or find_inputs("mast3r_fusion*.whl")
        if cached:
            sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {cached[0]}")
    if not py_ok(be_check):
        status("building mast3r_fusion_backends")
        sh(f"cd {M3F} && {sys.executable} setup.py bdist_wheel -d {wheels}", env=env, every=20)   # (pip wheel hid the compiler output)
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {wheels}/mast3r_fusion*.whl")
        assert py_ok(be_check)
    sh(f"cd {M3F} && {sys.executable} -m pip -q install --no-deps -e thirdparty/mast3r "
       f"&& {sys.executable} -m pip -q install --no-deps --no-build-isolation thirdparty/mast3r/asmk")
    try:                                                    # optional: CUDA RoPE (faster ViT); falls back to PyTorch RoPE
        sh(f"cd {M3F} && {sys.executable} -m pip -q install --no-deps --no-build-isolation thirdparty/mast3r/dust3r/croco/models/curope", env=env)
    except RuntimeError as e:
        print("curope build failed (slow RoPE fallback):", e, flush=True)

    # --- checkpoints (2.7 GB; kept in the output cache)
    ck = f"{CACHE}/m3f_ckpt"
    os.makedirs(ck, exist_ok=True)
    for name in CKPTS:
        if not os.path.exists(f"{ck}/{name}"):
            src = find_inputs(name)
            if src:
                shutil.copy(src[0], f"{ck}/{name}")
            else:
                retry(f"wget -q {CKPT_URL}{name} -O {ck}/{name}.part && mv {ck}/{name}.part {ck}/{name}")
    if os.path.islink(f"{M3F}/checkpoints") or os.path.isdir(f"{M3F}/checkpoints"):
        shutil.rmtree(f"{M3F}/checkpoints", ignore_errors=True)
    os.symlink(ck, f"{M3F}/checkpoints")
    imp = (f"import sys; sys.path.insert(0, '{REPO}/methods/mast3r_fusion/scripts'); import rover_patch; "
           "import mast3r_fusion.global_opt, mast3r_fusion.tracker, mast3r_fusion.mast3r_utils, mast3r_fusion.evaluate; print('imports OK')")
    assert py_ok(imp, cwd=M3F), "MASt3R-Fusion imports failed"
    status("m3f built")
    build_vigs(CAP, wheels, env)
    status("build done")


def build_vigs(CAP, wheels, env):
    if not os.path.isdir(f"{VIGS}/.git"):
        retry(f"git clone -q {VIGS_REPO} {VIGS}")
    sh(f"cd {VIGS} && git checkout -q {VIGS_COMMIT} && git rev-parse HEAD")
    for sm in ("thirdparty/eigen", "thirdparty/simple-knn", "thirdparty/Sophus", "thirdparty/diff-gaussian-rasterization/third_party/glm"):
        retry(f"cd {VIGS} && git submodule update --init -q {sm}")
    sm = CAP.replace(".", "")
    src = open(f"{VIGS}/setup.py").read()                 # first setup() only (the second builds a lietorch copy)
    src = src[:src.index("# lietorch_5090")]
    src = "\n".join(l for l in src.splitlines() if "-gencode=" not in l or f"compute_{sm}," in l)
    open(f"{VIGS}/setup_vigs_backends.py", "w").write(src)
    exts = [("vigs_backends", "import torch, vigs_backends", f"{sys.executable} setup_vigs_backends.py bdist_wheel -d {wheels}", "vigs_backends*.whl"),
            ("simple_knn", "import torch, simple_knn._C", f"cd thirdparty/simple-knn && {sys.executable} setup.py bdist_wheel -d {wheels}", "simple_knn*.whl"),
            ("diff_gaussian_rasterization", "import torch, diff_gaussian_rasterization._C",
             "grep -q '<cstdint>' thirdparty/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h || "    # newer GCC: uint32_t
             "sed -i 's/#include <iostream>/#include <iostream>\\n#include <cstdint>/' thirdparty/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h; "
             f"cd thirdparty/diff-gaussian-rasterization && {sys.executable} setup.py bdist_wheel -d {wheels}", "diff_gaussian_rasterization*.whl")]
    for name, check, build_cmd, pat in exts:
        if py_ok(check):
            continue
        cached = glob.glob(f"{wheels}/{pat}") or find_inputs(pat)        # vio-bench-ffvio-cache: flat
        if cached:
            sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {cached[0]}")
        if not py_ok(check):
            status(f"building {name}")
            sh(f"cd {VIGS} && {build_cmd}", env=env, every=20)
            sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {glob.glob(f'{wheels}/{pat}')[0]}")
            assert py_ok(check), name
    try:                                                    # optional C++ IMU preintegration (falls back to Python)
        sh(f"cd {VIGS}/vigs/imu_cpp && mkdir -p build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release "
           f"-DPython_EXECUTABLE={sys.executable} -DPYTHON_EXECUTABLE={sys.executable} >/dev/null && make -j$(nproc) 2>&1 | tail -3")
    except RuntimeError as e:
        print("imu_cpp build failed (Python IMU fallback):", e, flush=True)
    ck = f"{CACHE}/vigs_ckpt"
    os.makedirs(ck, exist_ok=True)
    for name in VIGS_CKPTS:
        if not os.path.exists(f"{ck}/{name}"):
            src = find_inputs(name)
            if src:
                shutil.copy(src[0], f"{ck}/{name}")
            else:
                retry(f"wget -q {VIGS_CKPT_URL}{name} -O {ck}/{name}.part && mv {ck}/{name}.part {ck}/{name}")
        if not os.path.exists(f"{VIGS}/pretrained_models/{name}"):
            os.symlink(f"{ck}/{name}", f"{VIGS}/pretrained_models/{name}")
    imp = (f"import sys; sys.path.insert(0, '{REPO}/methods/vigs_slam/scripts'); import vigs_rover_patch; sys.path.append('vigs'); "
           "from vigs import VIGS; import depth_video, motion_filter, track_frontend; print('VIGS imports OK')")
    if not py_ok(imp, cwd=VIGS):                           # report what is missing, then stop (fail fast)
        for mod in ("sophuspy", "glm", "OpenGL.GL", "imgviz", "munch", "torchmetrics", "timm", "rich", "plyfile", "imageio",
                    "simple_knn._C", "diff_gaussian_rasterization._C", "vigs_backends", "lietorch"):
            py_ok(f"import torch, {mod}; print('ok {mod}')", cwd=VIGS)
        raise RuntimeError("VIGS-SLAM imports failed")


def prep(seq):
    """Rectified frames + D435i grid for one sequence: from an earlier output (prep/<seq>.tar) or fetched."""
    P = f"{PREP}/{seq}"
    if os.path.exists(f"{P}/READY"):
        return P
    tars = find_inputs(f"prep/{seq}.tar")
    if tars:
        with tarfile.open(tars[0]) as t:
            t.extractall(PREP)
        assert os.path.exists(f"{P}/READY")
        print(f"prep {seq}: reused {tars[0]}", flush=True)
        return P
    tools, D = f"{REPO}/tools/rover", f"{REPO}/data/rover/{seq}"
    os.makedirs(f"{REPO}/data/rover", exist_ok=True)
    shutil.copyfile(f"{tools}/calib/calib_t265.yaml", f"{REPO}/data/rover/calib_t265.yaml")
    py = sys.executable
    sh(f"cd {REPO} && {py} {tools}/fetch_subset.py fetch {seq} --stereo no --max-gb 100 && {py} {tools}/convert_asl.py {seq}", every=50)
    sh(f"cd {REPO} && {py} {tools}/fetch_subset.py depth {seq} && {py} {tools}/d435_depth_to_t265.py {D} --check", every=50)
    sh(f"cd {REPO} && {py} {tools}/undistort_asl.py {D} --size 640 480 --hfov 100.0 --stride 4 --out {P}/undist --force --budget-gb 100", every=50)
    shutil.copy(f"{D}/d435i_on_t265.npz", P)
    shutil.copy(f"{D}/gt_tum.txt", P)
    open(f"{P}/READY", "w").write(seq)
    with tarfile.open(f"{OUT}/prep/{seq}.tar", "w") as t:   # reuse in later runs (kernel output as input)
        t.add(P, arcname=seq)
    shutil.rmtree(D, ignore_errors=True)
    return P


def run_jobs(seqs, tag, end_s=None):
    """All (seq, method, variant) jobs through a queue, one job per GPU."""
    gpus = max(1, int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1))
    queue = [(seq, m, v, extra) for seq in seqs for m, v, extra, *only in JOBS if not only or seq in only[0]]
    running = {}                                            # gpu -> (seq, name, res, Popen)
    while queue or running:
        for g in range(gpus):
            if g in running and running[g][3].poll() is None and (why := stuck(*running[g])):
                print(f"!! {running[g][0]}/{running[g][1]}: {why} -> killed", flush=True)
                kill(running[g][3])
            if g in running and running[g][3].poll() is not None:
                ok = finish(*running.pop(g))
                if not ok:                                  # fail fast: stop everything on the first failed job
                    for _, _, _, p in running.values():
                        kill(p)
                    raise RuntimeError(f"job failed: {running and list(running) or ''} see {OUT}/results/{tag}")
            if g not in running and queue:
                seq, m, v, extra = queue.pop(0)
                P = prep(seq)
                name = f"{m}_{v}"
                res = f"{OUT}/results/{tag}/{seq}/{name}"
                os.makedirs(res, exist_ok=True)
                script, root_arg = {"m3f": ("mast3r_fusion/scripts/run_m3f.py", ["--m3f_root", M3F]),
                                    "vigs": ("vigs_slam/scripts/run_vigs.py", ["--vigs_root", VIGS])}[m]
                cmd = ([sys.executable, "-u", f"{REPO}/methods/{script}"] + root_arg + ["--asl_dir", f"{P}/undist", "--out", res]
                       + [x.format(npz=f"{P}/d435i_on_t265.npz", repo=REPO) for x in extra] + (["--end_s", str(end_s)] if end_s else []))
                print(f"$ [GPU {g}] {' '.join(cmd)}", flush=True)
                status(tag, running=f"{seq}/{name}", queued=len(queue))
                running[g] = (seq, name, res, subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)),
                                                               stdout=open(f"{res}/runner.log", "w"), stderr=subprocess.STDOUT,
                                                               start_new_session=True))
        time.sleep(10)


LAUNCHER = "ffvio-v8"                                            # ClearML tag of this launcher version


def clearml_creds():
    """Fail fast without ClearML: every job is reported there (private dataset andreoostanin/clearml-creds)."""
    c = find_inputs("clearml.conf")
    assert c, "clearml.conf not found: add andreoostanin/clearml-creds to dataset_sources"
    shutil.copy(c[0], os.path.expanduser("~/clearml.conf"))
    sh(f"{sys.executable} -m pip -q install clearml 2>&1 | tail -2")
    from clearml import Task
    Task.get_tasks(project_name="vio-bench", task_name="^__probe__$")   # bad keys / no network -> raises here
    print("clearml: ok", flush=True)


def report_clearml(seq, name, res, tag, ok, rc, launcher=LAUNCHER, extra_tags=(), task_name=None):
    """One task per job: params, single values (APE/RPE, run stats), state time series, plots, artifacts.
    Warns instead of raising: the files stay in the kernel output and can be uploaded later (tag uploaded-later)."""
    try:
        import numpy as np
        from clearml import Task
        m, v = name.split("_", 1)
        task_name = task_name or f"{m}/rover/{seq}/{v}"
        task = Task.init(project_name="vio-bench", task_name=task_name, reuse_last_task_id=False,
                         auto_connect_frameworks=False, auto_connect_streams=False, auto_resource_monitoring=False)
        task.add_tags(["kaggle", launcher, tag, *extra_tags] + ([] if ok else ["failed"]))
        lg = task.get_logger()
        cmd = open(f"{res}/runner.log", errors="replace").readline().strip() if os.path.exists(f"{res}/runner.log") else ""
        task.connect({"cmd": cmd, "exit_code": rc, "method": m, "variant": v, "seq": seq, "launcher": launcher,
                      "gpu": subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader -i 0", shell=True,
                                            capture_output=True, text=True).stdout.strip()}, name="run")
        st = json.load(open(f"{res}/run_stats.json")) if os.path.exists(f"{res}/run_stats.json") else {}
        for k, x in st.items():
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                lg.report_single_value(k, float(x))
        mj = sorted(glob.glob(f"{res}/eval*/**/metrics.json", recursive=True))
        if mj:
            r = next(iter(json.load(open(mj[0]))["methods"].values()))
            for k, x in r.get("ape_trans_m", {}).items():
                if isinstance(x, (int, float)):
                    lg.report_single_value(f"ape_{k}", float(x))
            for k in ("n_matched", "duration_s", "gt_path_length_m", "est_path_length_m"):
                if isinstance(r.get(k), (int, float)):
                    lg.report_single_value(k, float(r[k]))
            for img in glob.glob(f"{os.path.dirname(mj[0])}/*.png"):
                lg.report_image("eval", os.path.basename(img)[:-4], iteration=0, local_path=img)
        if os.path.exists(f"{res}/states.txt"):                        # M3F: newest keyframe state per output row
            d = np.loadtxt(f"{res}/states.txt", ndmin=2)
            for i in range(0, len(d), max(1, len(d) // 2000)):
                t = d[i, 0] - d[0, 0]
                lg.report_scalar("speed", "|v|", float(np.linalg.norm(d[i, 4:7])), iteration=int(t * 10))
                lg.report_scalar("scale", "s", float(d[i, 7]), iteration=int(t * 10))
                lg.report_scalar("bias", "|ba|", float(np.linalg.norm(d[i, 8:11])), iteration=int(t * 10))
                lg.report_scalar("bias", "|bg|", float(np.linalg.norm(d[i, 11:14])), iteration=int(t * 10))
        if os.path.exists(f"{res}/kf_states.npz"):                     # VIGS: keyframe states after final BA
            z = np.load(f"{res}/kf_states.npz")
            for i in range(len(z["t"])):
                it = int((z["t"][i] - z["t"][0]) * 10)
                lg.report_scalar("speed", "|v|", float(np.linalg.norm(z["vel_w"][i])), iteration=it)
                lg.report_scalar("bias", "|bg|", float(np.linalg.norm(z["bias_g_a"][i][:3])), iteration=it)
                lg.report_scalar("bias", "|ba|", float(np.linalg.norm(z["bias_g_a"][i][3:6])), iteration=it)
        for f in sorted(glob.glob(f"{res}/*")):
            if os.path.isfile(f) and os.path.getsize(f) < 200e6:
                task.upload_artifact(os.path.basename(f), artifact_object=f)
        task.flush(wait_for_uploads=True)
        task.mark_failed(status_reason=f"exit {rc}") if not ok else task.close()
        print(f"clearml: {task_name} -> {task.id}", flush=True)
    except Exception as e:
        print(f"!! clearml report {seq}/{name} failed: {e!r}"[:300], flush=True)


STALL_S, TRACEBACK_GRACE_S = 20 * 60, 60


def stuck(seq, name, res, p):
    """A job that is alive but will never finish: VIGS keeps its process alive (GS thread / viewer process) after the
    main loop raised, which cost a whole 12 h kernel in v7. Dead = a Traceback in its log and no output since
    TRACEBACK_GRACE_S, or no output at all for STALL_S."""
    logs = [f for f in (f"{res}/log.txt", f"{res}/runner.log") if os.path.exists(f)]
    if not logs:
        return None
    idle = time.time() - max(os.path.getmtime(f) for f in logs)
    tb = any("Traceback (most recent call last)" in open(f, errors="replace").read() for f in logs)
    if tb and idle > TRACEBACK_GRACE_S:
        return f"Traceback and no output for {idle:.0f} s"
    if idle > STALL_S:
        return f"no output for {idle:.0f} s"
    return None


def kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)                    # the whole group: VIGS/M3F spawn worker processes
    except ProcessLookupError:
        pass
    p.wait()


def finish(seq, name, res, p):
    print(f"== {seq}/{name}: exit {p.returncode}\n" + "".join(open(f"{res}/runner.log", errors="replace").readlines()[-4:]), flush=True)
    P = f"{PREP}/{seq}"
    if os.path.exists(f"{res}/traj_tum.txt") and os.path.getsize(f"{res}/traj_tum.txt"):
        subprocess.run([sys.executable, f"{REPO}/eval/evaluate.py", "--gt", f"{P}/gt_tum.txt", "--est", f"{name}={res}/traj_tum.txt",
                        "--dataset", "rover", "--seq", seq, "--out-root", f"{res}/eval_se3", "--trans-only", "--interp-est",
                        "--lever-arm-calib", f"{REPO}/tools/rover/calib/calib_t265.yaml"],
                       stdout=open(f"{res}/eval_se3.log", "w"), stderr=subprocess.STDOUT, cwd=REPO)
    if os.path.exists(f"{res}/log.txt"):
        with open(f"{res}/log.txt", "rb") as f, gzip.open(f"{res}/log.txt.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        os.remove(f"{res}/log.txt")
    for big in glob.glob(f"{res}/*.ply") + glob.glob(f"{res}/traj"):  # VIGS map dumps / intermediate trajectories
        shutil.rmtree(big, ignore_errors=True) if os.path.isdir(big) else os.remove(big)
    traj = f"{res}/traj_tum.txt"
    ok = p.returncode == 0 and os.path.exists(traj) and os.path.getsize(traj) > 0
    if not ok:
        print(f"!! {seq}/{name} FAILED (exit {p.returncode}, traj {'ok' if os.path.exists(traj) else 'missing'})", flush=True)
    report_clearml(seq, name, res, os.path.basename(os.path.dirname(os.path.dirname(res))), ok, p.returncode)
    return ok


def main():
    for d in (CACHE, TMP, PREP, f"{OUT}/prep"):
        os.makedirs(d, exist_ok=True)
    status("start")
    print(subprocess.run("nvidia-smi; nproc; free -g; df -h /tmp /kaggle/working", shell=True, capture_output=True, text=True).stdout, flush=True)
    import torch
    assert torch.cuda.is_available(), "no GPU: enable_gpu in kernel-metadata.json"
    CAP = "%d.%d" % torch.cuda.get_device_capability(0)
    PYV = "%d.%d" % sys.version_info[:2]
    KEY = f"py{PYV}_torch{torch.__version__.replace('+', '_')}_sm{CAP.replace('.', '')}"
    print(f"GPU {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()} sm_{CAP} | python {PYV} | torch {torch.__version__} | key {KEY}", flush=True)

    src = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p))))
           for p in find_inputs("methods/mast3r_fusion/scripts/run_m3f.py")]
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = find_inputs("vio-bench-code.tar.gz")
        assert tars, "code snapshot not found in /kaggle/input"
        os.makedirs(REPO, exist_ok=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    assert os.path.isfile(f"{REPO}/methods/mast3r_fusion/scripts/run_m3f.py") and os.path.isfile(f"{REPO}/methods/vigs_slam/scripts/run_vigs.py")
    status("code ready")
    clearml_creds()

    build(PYV, CAP, KEY)
    if SMOKE:
        status("smoke", **SMOKE)
        run_jobs([SMOKE["seq"]], "smoke", SMOKE["end_s"])
    run_jobs(SEQS, "main")
    status("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        status("FAILED", error=repr(e)[:500])
        raise
