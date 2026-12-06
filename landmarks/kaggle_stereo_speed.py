"""Kaggle GPU kernel: two-frame stereo VO with the rotation from the gyro (landmarks/stereo_speed.py), depth from SGBM
vs FoundationStereo, on ROVER garden/campus/park (T265, as exp/fl-rover-stereo-speed) and M3ED tree_tunnel (OVC, car
~8 m/s under trees, where DBA-Fusion stereo got the scale +21%, exp/dbaf-m3ed-stereo).

Each sequence is one process: the flow is computed once and t is solved for every depth source x depth range, so the
variants differ only in the depth. Two sequences run at a time, one per T4.
Data: ROVER from the HuggingFace mirror (kaggle_common.fetch_asl, cam0+cam1), M3ED from ClearML Dataset m3ed/tree_tunnel.
FoundationStereo NVlabs 6e88068, weights 23-51-11 (ViT-L) from a HF mirror, sha256 checked (3 mirrors agree).

push:  KN=vio-bench-stereo-speed CODE=landmarks/kaggle_stereo_speed.py bash methods/dbafusion/kaggle/push_kaggle.sh
Every sequence x variant -> ClearML vio-bench / fl/stereo_speed/<seq>/<variant>, tags kaggle, LAUNCHER.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile

LAUNCHER = "fl-stereo-speed-fs-v1"
OUT, TMP = "/kaggle/working", "/tmp/vb"
REPO = f"{TMP}/vio-bench"
M3ED_ID = "236dc26449b84aefb42a55d77bb52c4c"             # ClearML vio-bench/datasets m3ed/tree_tunnel
FS_COMMIT = "6e88068"
FS_REPO, FS_FILE = "pablovela5620/foundation-stereo", "model_best_bp2.pth"
FS_SHA256 = "60e79bde9c6a00acea551625ff814fe06e5a6806e2c0c9829baee248de87c5f1"
FS_ITERS = 16
# (seq, rig, K frame gaps, z-max list or None = rig default + 'far' range); longest first, two at a time
ROVER = {"park_2023-07-31": None, "campus_small_2024-02-19": None, "garden_small_2024-05-29_1": None}
ROVER_K, ROVER_Z = [3, 6], [8, 20]                        # 30 Hz: 0.1 / 0.2 s, as exp/fl-rover-stereo-speed
M3ED_K, M3ED_Z_FAR = [2, 5, 12], 60.0                     # 25 Hz: 0.08 / 0.2 / 0.48 s
STEP = 3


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
    for p in ("scripts", "tools/m3ed"):
        sys.path.insert(0, f"{REPO}/{p}")


def foundation_stereo(K):
    root = f"{TMP}/FoundationStereo"
    if not os.path.exists(f"{root}/core"):
        K.sh(f"git clone -q https://github.com/NVlabs/FoundationStereo {root} && cd {root} && git checkout -q {FS_COMMIT}")
    K.sh(f"{sys.executable} -m pip -q install timm omegaconf einops huggingface_hub 2>&1 | tail -2")
    from huggingface_hub import hf_hub_download
    d = f"{root}/pretrained_models/23-51-11"
    os.makedirs(d, exist_ok=True)
    for f in ("cfg.yaml", FS_FILE):
        shutil.copy(hf_hub_download(FS_REPO, f), f"{d}/{f}")
    sha = subprocess.run(["sha256sum", f"{d}/{FS_FILE}"], capture_output=True, text=True).stdout.split()[0]
    assert sha == FS_SHA256, f"FoundationStereo weights sha256 {sha} != {FS_SHA256}"
    return root, f"{d}/{FS_FILE}"


def main():
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    import stereo_rect
    import yaml
    K.status("start")
    print(subprocess.run("nvidia-smi; nproc; free -g; df -h /tmp", shell=True, capture_output=True, text=True).stdout, flush=True)
    K.clearml_creds()
    fs_root, fs_ckpt = foundation_stereo(K)
    K.status("FoundationStereo ready")
    from clearml import Dataset
    m3 = Dataset.get(dataset_id=M3ED_ID).get_local_copy()
    g = stereo_rect.rect_geometry(yaml.safe_load(open(f"{m3}/calib.yaml")))
    z_m3 = round(g["fx"] * g["baseline"] / 2.0, 1)
    jobs = [(s, ["--rig", "rover", "--K", *map(str, ROVER_K), "--z-max", *map(str, ROVER_Z)]) for s in ROVER]
    jobs.insert(1, ("tree_tunnel", ["--rig", "m3ed", "--seq-dir", m3, "--K", *map(str, M3ED_K), "--z-max", str(z_m3), str(M3ED_Z_FAR)]))
    for s in ROVER:
        K.status("fetch", seq=s)
        K.fetch_asl(s, stereo=True)
    gpus = max(1, int(subprocess.run("nvidia-smi -L | wc -l", shell=True, capture_output=True, text=True).stdout.strip() or 1))
    common = ["--step", str(STEP), "--depth", "sgbm", "fs", "--fs-root", fs_root, "--fs-ckpt", fs_ckpt, "--fs-iters", str(FS_ITERS)]
    done = []
    for k in range(0, len(jobs), gpus):
        batch = []
        for j, (s, extra) in enumerate(jobs[k:k + gpus]):
            res = f"{OUT}/results/{s}"
            os.makedirs(res, exist_ok=True)
            cmd = [sys.executable, "-u", "-m", "landmarks.stereo_speed", "--seq", s, "--out", res] + extra + common
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(j), OMP_NUM_THREADS="2", PYTHONPATH=REPO)
            batch.append((s, res, cmd, K.start(cmd, f"{res}/log.txt", env=env, cwd=REPO)))
        K.status("running", jobs=[b[0] for b in batch])
        done += [(s, res, cmd, K.wait(p, [f"{res}/log.txt"])) for s, res, cmd, p in batch]
    summary = {}
    for s, res, cmd, rc in done:
        for js in sorted(glob.glob(f"{res}/{s}__*.json")):
            v = os.path.basename(js)[len(s) + 2:-5]
            o = json.load(open(js))
            vres = f"{res}/{v}"
            os.makedirs(vres, exist_ok=True)
            shutil.copy(js, vres); shutil.copy(js[:-5] + "_pairs.npy", vres); shutil.copy(f"{res}/log.txt", vres)
            vals = {f"{kk}_{m}": x for kk, d in o.items() if kk.startswith("K") for m, x in d.items() if not isinstance(x, dict)}
            vals.update({f"{kk}_{w}_{m}": x for kk, d in o.items() if kk.startswith("K")
                         for w in ("1s", "3s") for m, x in d[w].items()})
            vals.update({kk: x for kk, x in o.items() if isinstance(x, (int, float)) and not isinstance(x, bool)})
            summary[f"{s}/{v}"] = {kk: round(d[w]["rel_med"], 4) for kk, d in o.items() if kk.startswith("K") for w in ("3s",)}
            print(f"== {s}/{v}: {json.dumps(summary[f'{s}/{v}'])}", flush=True)
            K.report_clearml(f"fl/stereo_speed/{s}/{v}", vres,
                             dict(cmd=" ".join(cmd), method="two-frame stereo VO + gyro rotation", seq=s, variant=v,
                                  launcher=LAUNCHER, depth=o["depth"], z_max=o["z_max"], step=STEP, fs_commit=FS_COMMIT,
                                  fs_weights=f"{FS_REPO}@{FS_SHA256[:12]}", fs_iters=FS_ITERS,
                                  dataset=M3ED_ID if s == "tree_tunnel" else "rover HF mirror"),
                             vals, [LAUNCHER, "stereo-speed", s, o["depth"]], rc == 0, rc)
        if rc:
            summary[f"{s}/FAILED"] = rc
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
