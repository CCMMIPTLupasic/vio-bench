"""Kaggle GPU kernel: LEAP-VO with the stereo inverse-depth prior (stereo) and + the gyro rotation prior (stereo_gyro),
methods/leapvo/leap_stereo.py, on ROVER garden/campus/park and M3ED tree_tunnel, one run each.

LEAP-VO upstream chiaki530/leapvo 7667cf3 (CC BY-NC 4.0), CUDA extensions built here for sm75; weights
leap_kernel.pth from the official Google Drive folder, uploaded as the private dataset andreoostanin/leapvo-weights
(sha256 checked). Images: the stereo pair rectified into one pinhole (ROVER undistort_asl.py --stereo 640x480 hfov 100,
every 2nd frame = 15 Hz; M3ED stereo_rect.py 640x400, all frames 25 Hz). The two variants run in parallel, one per T4.

v2 (leapvo-fp16-v1, 02.11): tree_tunnel only; the tracker in fp16 (leap_stereo.py --fp16) + speed-ups; GPU0 = stereo fp16
(control vs the fp32 v1 run: same result -> fp16 is safe), GPU1 = stereo + gyro prior with sigma 10x smaller (2e-4 rad).

push:  KN=vio-bench-leapvo CODE=methods/leapvo/kaggle_leapvo.py EXTRA_DATASETS='"andreoostanin/leapvo-weights"' \
       bash methods/dbafusion/kaggle/push_kaggle.sh
Every (seq, variant) -> ClearML vio-bench / leapvo/<rover|m3ed>/<seq>/<variant>, tags kaggle, LAUNCHER.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

LAUNCHER = "leapvo-fp16-v1"
OUT, TMP = "/kaggle/working", "/tmp/vb"
REPO = f"{TMP}/vio-bench"
LEAP = f"{TMP}/leapvo"
LEAP_COMMIT = "7667cf3"
W_SHA256 = "8bd20f5dde2015748840c509b6dd5b40a78785e06dce5778a35b60749e27c124"
VARIANTS = {"stereo_fp16": ["--mode", "stereo", "--fp16"],
            "stereo_gyro_s2e-4_fp16": ["--mode", "stereo_gyro", "--fp16", "--gyro-sigma", "2e-4"]}
ROVER = []
# ClearML datasets (vio-bench/datasets): seq -> (dataset tag, id, stereo_rect --scale, lever file inside the dataset or None)
CLEARML_SEQS = {"tree_tunnel": ("m3ed", "236dc26449b84aefb42a55d77bb52c4c", 0.5, None)}
ROSARIO = {"sequence03": ("rosario", "922bddffbf2b4367931547d7145e1d0f", 1.0, "lever.yaml")}   # soybean field, ZED 15 Hz
STRIDE = {"rover": 2, "m3ed": 1, "rosario": 2}
NGPU = 2                                                         # Kaggle T4 x2
SEQ_VARIANTS = {}                                                # seq -> its own VARIANTS (else VARIANTS)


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


def build(K):
    if not os.path.exists(f"{LEAP}/.git"):
        K.sh(f"git clone -q https://github.com/chiaki530/leapvo {LEAP} && cd {LEAP} && git checkout -q {LEAP_COMMIT}")
    if not os.path.exists(f"{LEAP}/thirdparty/eigen-3.4.0"):
        K.sh(f"cd {LEAP} && wget -q https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip && unzip -q eigen-3.4.0.zip -d thirdparty")
    K.sh(f"{sys.executable} -m pip -q install hydra-core omegaconf einops timm evo==1.37.1 2>&1 | tail -2")
    K.sh(f"{sys.executable} {REPO}/methods/leapvo/patch_build.py {LEAP}")
    K.sh(f"cd {LEAP} && TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=4 {sys.executable} -m pip install --no-build-isolation -q . 2>&1 | tail -5")
    K.sh(f"{sys.executable} -c 'import torch, cuda_corr, lietorch_backends; print(torch.__version__, torch.version.cuda)'")
    w = sorted(glob.glob("/kaggle/input/**/leap_kernel.pth", recursive=True))
    assert w, "leap_kernel.pth not found: add andreoostanin/leapvo-weights"
    sha = subprocess.run(["sha256sum", w[0]], capture_output=True, text=True).stdout.split()[0]
    assert sha == W_SHA256, f"leap_kernel.pth sha256 {sha} != {W_SHA256}"
    return w[0]


def prep_rover(K, seq):
    D = K.fetch_asl(seq, stereo=True)
    P = f"{TMP}/prep/{seq}"
    K.sh(f"cd {REPO} && {sys.executable} tools/rover/undistort_asl.py {D} --stereo --size 640 480 --hfov 100.0 --out {P} --force", every=100)
    shutil.copy(f"{D}/gt_tum.txt", P)
    shutil.rmtree(f"{D}/asl", ignore_errors=True)
    return P, f"{P}/gt_tum.txt", K.CALIB


def prep_clearml(K, seq, ds_id, scale, lever):
    """M3ED / Rosario: asl + calib.yaml from ClearML, rectified into one pinhole by tools/m3ed/stereo_rect.py."""
    from clearml import Dataset
    src = Dataset.get(dataset_id=ds_id).get_local_copy()
    P = f"{TMP}/prep/{seq}"
    K.sh(f"{sys.executable} {REPO}/tools/m3ed/stereo_rect.py {src} --out {P} --scale {scale} "
         f"--defaults {REPO}/methods/dbafusion/configs/rover_t265.yaml", every=100)
    return P, f"{src}/gt_tum.txt", f"{src}/{lever}" if lever else None


def main():
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    K.STALL_S = 40 * 60
    K.status("start")
    print(subprocess.run("nvidia-smi; nproc; free -g; df -h /tmp", shell=True, capture_output=True, text=True).stdout, flush=True)
    K.clearml_creds()
    weights = build(K)
    K.status("build done")
    seqs = [(s, "rover", lambda s=s: prep_rover(K, s)) for s in ROVER] + \
           [(s, c[0], lambda s=s, c=c: prep_clearml(K, s, *c[1:])) for s, c in CLEARML_SEQS.items()]
    summary = {}
    for seq, ds, prep in seqs:
        K.status("prep", seq=seq)
        P, gt, lever = prep()
        items = list(SEQ_VARIANTS.get(seq, VARIANTS).items())
        for r0 in range(0, len(items), NGPU):                      # one variant per GPU, in rounds
            jobs = []
            for g, (v, vargs) in enumerate(items[r0:r0 + NGPU]):
                res = f"{OUT}/results/{ds}/{seq}/{v}"
                os.makedirs(res, exist_ok=True)
                cmd = [sys.executable, "-u", f"{REPO}/methods/leapvo/leap_stereo.py", "--leap", LEAP, "--weights", weights,
                       "--asl", P, "--out", res, "--stride", str(STRIDE[ds])] + vargs
                jobs.append((v, res, cmd, K.start(cmd, f"{res}/log.txt", env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), cwd=LEAP)))
            K.status("running", seq=seq)
            for v, res, cmd, p in jobs:
                rc = K.wait(p, [f"{res}/log.txt"])
                traj = f"{res}/traj_tum.txt"
                vals = K.evaluate(res, v, traj, gt, lever=lever, dataset=ds)
                st = json.load(open(f"{res}/run_stats.json")) if os.path.exists(f"{res}/run_stats.json") else {}
                vals.update({k: x for k, x in st.items() if isinstance(x, (int, float))})
                ok = rc == 0 and os.path.exists(traj) and os.path.getsize(traj) > 0
                summary[f"{seq}/{v}"] = dict(ok=ok, rc=rc, **{k: vals.get(k) for k in ("ape_rmse", "speed1s_rel_med", "speed3s_rel_med",
                                                                                       "speed3s_ratio_med", "s_per_frame")})
                print(f"== {seq}/{v}: {json.dumps(summary[f'{seq}/{v}'])}", flush=True)
                K.gzip_log(f"{res}/log.txt")
                K.report_clearml(f"leapvo/{ds}/{seq}/{v}", res,
                                 dict(cmd=" ".join(cmd), method="LEAP-VO + priors", variant=v, seq=seq, dataset=ds, launcher=LAUNCHER,
                                      leap_commit=LEAP_COMMIT, weights_sha256=W_SHA256[:12],
                                      stride=int(cmd[len(cmd) - 1 - cmd[::-1].index("--stride") + 1])),   # last --stride wins
                                 vals, [LAUNCHER, ds, seq, v], ok, rc)
        json.dump(summary, open(f"{OUT}/results/summary.json", "w"), indent=1)
        dumps = [(v, f"{OUT}/results/{ds}/{seq}/{v}") for v, va in items if "--dump-tracks" in va]
        dumps = [(v, d) for v, d in dumps if os.path.exists(f"{d}/tracks.npz")]
        if dumps:                                                  # what the tracker holds on to, variants side by side
            vo = f"{OUT}/results/{ds}/{seq}/tracks_viz"
            try:
                K.sh(f"{sys.executable} {REPO}/methods/leapvo/track_viz.py --img {P}/mav0/cam0/data --out {vo} "
                     + " ".join(f"--run {v}={d}" for v, d in dumps))
                K.report_clearml(f"leapvo/{ds}/{seq}/tracks", vo, dict(launcher=LAUNCHER, seq=seq, dataset=ds, runs=",".join(v for v, _ in dumps)),
                                 {f"{v}/{k}": x for v, st in json.load(open(f"{vo}/stats.json")).items() for k, x in st.items()
                                  if isinstance(x, (int, float))}, [LAUNCHER, ds, seq, "tracks"], True, 0)
            except Exception as e:
                print("!! track_viz failed:", repr(e)[:300], flush=True)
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
