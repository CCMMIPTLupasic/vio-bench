"""Kaggle script kernel: build DBA-Fusion and run the depth-prior experiment (run_depth_exp_colab.py) on ROVER.

Same steps as methods/dbafusion/dbafusion_colab.ipynb (pins, patch_build.py, gtsam fork), but non-interactive:
  inputs  /kaggle/input/<code dataset>/  vio-bench code snapshot (dir or vio-bench-code.tar.gz; pushed by push_kaggle.sh)
          /kaggle/input/<cache>/          optional: output of an earlier run of this kernel (cache/{gtsam-*.tar.gz,wheels,droid.pth})
  outputs /kaggle/working/cache/          build products for the next run (gtsam tarball, lietorch/droid_backends wheels, weights)
          /kaggle/working/results/        results/dbafusion_exp/rover/<seq>/... (+ logs), summary.json
          /kaggle/working/STATUS.json     stage reached / failure
Data and the rectified images live in /tmp (not in the 20 GB persisted output).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

# ------------------------------------------------------------------ experiment
SEQS = ["garden_small_2024-05-29_1", "campus_small_2024-02-19", "park_2023-07-31"]
VARIANTS = "mono30,mono,mono_ab"     # v3 (23.10): base,depth_fix,depth30_fix; v5 (24.10): mono30_fix,mono_fix,mono_ab_fix
EXTRA_ARGS = ""   # v5: "--validate_mono" (Metric3D vs D435i, done)
SMOKE = None   # None to skip; e.g. {"seq": "park_2023-07-31", "variants": "depth_fix", "end_s": 40}: quick end-to-end check before the long runs
# ------------------------------------------------------------------ pins (= dbafusion_colab.ipynb)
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
os.makedirs(CACHE, exist_ok=True)
os.makedirs(TMP, exist_ok=True)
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


def py_ok(code):
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    print((r.stdout.strip() or r.stderr.strip()[-600:])[:800], flush=True)
    return r.returncode == 0


def find_inputs(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def main():
    status("start")
    print(subprocess.run("nvidia-smi; nproc; free -g; df -h /tmp /kaggle/working", shell=True, capture_output=True, text=True).stdout, flush=True)
    import torch
    assert torch.cuda.is_available(), "no GPU: enable_gpu in kernel-metadata.json"
    CAP = "%d.%d" % torch.cuda.get_device_capability(0)
    PYV = "%d.%d" % sys.version_info[:2]
    KEY = f"py{PYV}_torch{torch.__version__.replace('+', '_')}_sm{CAP.replace('.', '')}"
    print(f"GPU {torch.cuda.get_device_name(0)} sm_{CAP} | python {PYV} | torch {torch.__version__} (CUDA {torch.version.cuda}) | key {KEY}", flush=True)

    # --- code snapshot
    src = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p))))
           for p in find_inputs("methods/dbafusion/scripts/run_dbafusion.py")]
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = find_inputs("vio-bench-code.tar.gz")
        assert tars, "code snapshot not found in /kaggle/input"
        os.makedirs(REPO, exist_ok=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    SCRIPTS = f"{REPO}/methods/dbafusion/scripts"
    assert os.path.isfile(f"{SCRIPTS}/run_depth_exp_colab.py")
    status("code ready")

    # --- system + python deps (torch untouched)
    sh("apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y build-essential cmake ninja-build "
       "libboost-all-dev libeigen3-dev unzip wget curl rsync >/dev/null && cmake --version | head -1")
    sh(f"{sys.executable} -m pip -q install evo gdown pyyaml pyparsing setuptools wheel 'pybind11>=2.13,<3' scipy timm mmengine 2>&1 | tail -3")
    status("deps ready")

    # --- DBA-Fusion checkout
    if not os.path.isdir(f"{DBAF}/.git"):
        sh(f"git clone -q {DBAF_REPO} {DBAF}")
    sh(f"cd {DBAF} && git checkout -q {DBAF_COMMIT} && git rev-parse HEAD")
    for i in range(4):                                 # gitlab (eigen) is sometimes overloaded; only a rebuild needs it
        try:
            sh(f"cd {DBAF} && git submodule update --init --recursive -q")
            break
        except RuntimeError as e:
            print(f"submodules attempt {i + 1} failed: {e}", flush=True)
            time.sleep(60)

    # --- custom gtsam (cache tarball from an earlier run, else build)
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

    # --- lietorch + droid_backends wheels for this torch/GPU
    ext_check = ("import torch, lietorch, droid_backends; from lietorch import SE3; x=SE3.Random(8,device='cuda'); "
                 "e=(x*x.inv()).log().abs().max().item(); assert e<1e-4, e; print('lietorch+droid_backends OK', e)")
    wheels = f"{CACHE}/wheels/{KEY}"
    os.makedirs(wheels, exist_ok=True)
    cached = []                                        # cache dataset (flat; Kaggle drops the '+' of the local version)
    for w in find_inputs("*dbafusion-*.whl"):
        fixed = f"{TMP}/{os.path.basename(w).replace('0dbafusion', '0+dbafusion').replace('2dbafusion', '2+dbafusion')}"
        shutil.copy(w, fixed)
        cached.append(fixed)
    if not py_ok(ext_check) and cached:
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps " + " ".join(cached))
        if py_ok(ext_check):
            for w in cached:
                shutil.copy(w, wheels)
        else:
            print("cached wheels do not match this torch/GPU -> rebuilding", flush=True)
    if not py_ok(ext_check):
        if not glob.glob(f"{wheels}/droid_backends*.whl") or not glob.glob(f"{wheels}/lietorch*.whl"):
            status("building extensions")
            env = dict(os.environ, MAX_JOBS=str(min(4, os.cpu_count() or 2)), TORCH_CUDA_ARCH_LIST=CAP,
                       CUDA_HOME=os.environ.get("CUDA_HOME", "/usr/local/cuda"))
            for eigen in ("", "--eigen_dir /usr/include/eigen3"):
                try:
                    sh(f"{sys.executable} {SCRIPTS}/patch_build.py --root {DBAF} --arch {CAP} {eigen}")
                    for name in ("setup_lietorch.py", "setup_droid_backends.py"):
                        sh(f"cd {DBAF} && {sys.executable} {name} bdist_wheel -d {wheels}", env=env, every=20)
                    break
                except RuntimeError as e:
                    if eigen:
                        raise
                    print("default Eigen build failed, retrying with system Eigen:", e, flush=True)
        sh(f"{sys.executable} -m pip -q install --force-reinstall --no-deps {wheels}/*.whl")
        assert py_ok(ext_check)
    status("extensions ready")

    # --- weights
    weights = f"{CACHE}/droid.pth"
    if not os.path.exists(weights):
        cached = find_inputs("droid.pth")
        if cached:
            shutil.copy(cached[0], weights)
        else:
            sh(f"{sys.executable} -m gdown --id {WEIGHTS_GDRIVE_ID} -O {weights}.part && mv {weights}.part {weights}")
    status("build done")

    # --- experiments
    def exp(seq, variants, end_s=None, tag="main"):
        cmd = (f"cd {REPO} && {sys.executable} -u {SCRIPTS}/run_depth_exp_colab.py --seq {seq} --variants {variants} --repo {REPO} "
               f"--dbaf {DBAF} --weights {weights} --work {TMP}/work --no-clearml {EXTRA_ARGS}" + (f" --end_s {end_s}" if end_s else ""))
        try:
            sh(cmd, every=1)
        finally:
            src_dir = f"{REPO}/results/dbafusion_exp/rover/{seq}"
            if os.path.isdir(src_dir):
                shutil.copytree(src_dir, f"{OUT}/results/{tag}/{seq}", dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("raw_result.txt"))

    if SMOKE:
        status("smoke", **SMOKE)
        exp(SMOKE["seq"], SMOKE["variants"], SMOKE["end_s"], tag="smoke")
    for seq in SEQS:
        status("experiment", seq=seq, variants=VARIANTS)
        try:
            exp(seq, VARIANTS)
        except RuntimeError as e:                  # keep going with the other sequences
            print(f"!! {seq}: {e}", flush=True)
        shutil.rmtree(f"{REPO}/data/rover/{seq}", ignore_errors=True)   # free /tmp for the next sequence
        shutil.rmtree(f"{TMP}/work/undist/{seq}", ignore_errors=True)
    status("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        status("FAILED", error=repr(e)[:500])
        raise
