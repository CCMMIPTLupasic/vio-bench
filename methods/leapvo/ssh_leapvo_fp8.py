"""LEAP-VO + stereo, every 3rd frame, M3ED tree_tunnel on the lab RTX 5060 Ti (Blackwell sm_120, `ssh gpu`, 02.11):
tracker in fp16 (control, same GPU) vs fp16 + the tracker's Linear layers in fp8 (leap_stereo.py --fp8, torchao).
Runs kaggle_leapvo.main() with the server's paths; variants one after another on the one GPU so the timings don't mix.

Server env (~/vb_setup.sh): micromamba env `leap` = python 3.12, CUDA 12.8 nvcc/headers (conda), torch 2.8.0+cu128,
torchao 0.13.0. Code snapshot in ~/vb/vio-bench, LEAP-VO 7667cf3 in ~/vb/leapvo, weights ~/vb/weights/leap_kernel.pth.

run:   ssh gpu 'cd ~/vb/vio-bench && setsid nohup ~/mamba/envs/leap/bin/python -u methods/leapvo/ssh_leapvo_fp8.py \
           > ~/vb/out/leapvo-fp8-v1.log 2>&1 < /dev/null &'
ClearML: vio-bench / leapvo/m3ed/tree_tunnel/<variant>, tags ssh-5060ti, leapvo-fp8-v1.
"""
import glob
import os
import subprocess
import sys

HOME = os.path.expanduser("~")
VB = f"{HOME}/vb"
REPO = f"{VB}/vio-bench"
ENV = os.path.dirname(os.path.dirname(sys.executable))          # the micromamba env: nvcc + CUDA headers live here
LAUNCHER = os.environ.get("LAUNCHER", "leapvo-fp8-v1")
SMOKE_T = os.environ.get("T_MAX")                                 # e.g. T_MAX=20 -> first 20 s only (smoke test)

for p in ("scripts", "tools/rover", "tools/m3ed", "methods/leapvo"):
    sys.path.insert(0, f"{REPO}/{p}")
import kaggle_common as K  # noqa: E402
import kaggle_leapvo as KL  # noqa: E402

OUT = f"{VB}/out/{LAUNCHER}" + (f"-smoke{SMOKE_T}" if SMOKE_T else "")
os.makedirs(OUT, exist_ok=True)
K.OUT, K.TMP, K.REPO, K.HOST_TAG = OUT, f"{VB}/tmp", REPO, "ssh-5060ti"
KL.OUT, KL.TMP, KL.REPO, KL.LEAP = OUT, f"{VB}/tmp", REPO, f"{VB}/leapvo"
KL.LAUNCHER = LAUNCHER + ("-smoke" if SMOKE_T else "")
KL.ROVER = []
KL.CLEARML_SEQS = {"tree_tunnel": KL.CLEARML_SEQS["tree_tunnel"]}
KL.STRIDE = {"m3ed": 3}
KL.NGPU = 1                                                       # one variant at a time -> clean timings
extra = ["--t-max", SMOKE_T] if SMOKE_T else []
KL.VARIANTS = {"stereo_fp16_s3_5060ti": ["--mode", "stereo", "--fp16"] + extra,
               "stereo_fp8_s3_5060ti": ["--mode", "stereo", "--fp8"] + extra}
KL.unpack_code = lambda: None                                     # the code is already in REPO


def clearml_creds():
    from clearml import Task
    Task.get_tasks(project_name="vio-bench", task_name="^__probe__$")   # bad keys / no network -> raises here
    print("clearml: ok", flush=True)


def build(K):
    L = KL.LEAP
    if not os.path.exists(f"{L}/.git"):
        K.sh(f"git clone -q https://github.com/chiaki530/leapvo {L} && cd {L} && git checkout -q {KL.LEAP_COMMIT}")
    if not os.path.exists(f"{L}/thirdparty/eigen-3.4.0"):
        K.sh(f"cd {L} && wget -q https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip && unzip -q eigen-3.4.0.zip -d thirdparty")
    try:
        import torch, cuda_corr, lietorch_backends  # noqa: F401  (torch first: it loads libc10 for the extensions)
    except ImportError:
        K.sh(f"{sys.executable} {REPO}/methods/leapvo/patch_build.py {L}")
        env = f"CUDA_HOME={ENV} PATH={ENV}/bin:$PATH TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=8"
        K.sh(f"cd {L} && {env} {sys.executable} -m pip install --no-build-isolation -q . 2>&1 | tail -5")
    K.sh(f"{sys.executable} -c 'import torch, torchao, cuda_corr, lietorch_backends; "
         f"print(torch.__version__, torch.version.cuda, torchao.__version__, torch.cuda.get_device_name(0))'")
    w = f"{VB}/weights/leap_kernel.pth"
    sha = subprocess.run(["sha256sum", w], capture_output=True, text=True).stdout.split()[0]
    assert sha == KL.W_SHA256, f"leap_kernel.pth sha256 {sha} != {KL.W_SHA256}"
    return w


K.clearml_creds = clearml_creds
KL.build = build
KEEP_P, KEEP_DS = f"{VB}/prep_keep_tree_tunnel", f"{VB}/ds_keep_tree_tunnel"
if os.path.exists(f"{KEEP_P}/mav0") and os.path.exists(f"{KEEP_DS}/gt_tum.txt"):
    # the smoke run's rectified frames (full sequence, same stereo_rect call) and dataset copy: skip the 17 min prep;
    # main() removes KEEP_P at the end, the finally below removes KEEP_DS
    KL.prep_clearml = lambda K, seq, ds_id, scale, lever: (print(f"prep: reusing {KEEP_P}", flush=True) or KEEP_P,
                                                           f"{KEEP_DS}/gt_tum.txt", None)

if __name__ == "__main__":
    try:
        KL.main()
    except Exception as e:
        K.status("FAILED", error=repr(e)[:500])
        raise
    finally:                                                      # don't leave the dataset on a shared disk
        keep = [] if SMOKE_T else [KEEP_DS, KEEP_P]
        for d in glob.glob(f"{HOME}/.clearml/cache/storage_manager/datasets/ds_{KL.CLEARML_SEQS['tree_tunnel'][1]}*") + keep:
            subprocess.run(["rm", "-rf", d])
