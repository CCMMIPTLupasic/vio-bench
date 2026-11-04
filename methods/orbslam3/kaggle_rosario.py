"""Kaggle CPU kernel: Rosario v1 (soybean field, ZED stereo 15 Hz + LSM6DS0 IMU, RTK GT) -> ASL -> ORB-SLAM3 stereo/mono
inertial (3 runs each) + a ClearML Dataset per sequence for the GPU kernel (DBA-Fusion, kaggle_rosario_dbaf.py).

The Rosario server (fs01.cifasis-conicet.gov.ar:90) gives only ~0.3-0.7 MB/s and parallel ranges do not add up, so the
slow download lives in this CPU kernel (no GPU quota) and the GPU kernel reads the converted data from ClearML.

push:  GPU=0 KN=vio-bench-rosario CODE=methods/orbslam3/kaggle_rosario.py KAGGLE_KERNEL_SOURCES='["andreoostanin/vio-bench-orbslam3"]' \
       bash methods/dbafusion/kaggle/push_kaggle.sh
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading

SEQS = ["sequence03", "sequence04"]          # 1.83 / 1.64 GB, 3.3 / 2.7 min (smallest single-file bags)
BASE = "http://fs01.cifasis-conicet.gov.ar:90/robot"
LAUNCHER = "rosario-v1"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
DL = f"{TMP}/dl"


def unpack_code():
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/kaggle_common.py", recursive=True)]
    os.makedirs(REPO, exist_ok=True)
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))
        assert tars, "code snapshot not found"
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    for p in ("scripts", "methods/orbslam3", "tools/rosario", "tools"):
        sys.path.insert(0, f"{REPO}/{p}")


def download(K, seq):
    n = seq[-2:]
    os.makedirs(f"{DL}/{seq}", exist_ok=True)
    for f in (f"{seq}.bag", f"calibration{n}.yaml", f"{seq}_gt.txt"):
        for attempt in range(8):                     # slow server: resume with -C - on failures
            try:
                K.sh(f"curl -sS --fail -C - --retry 5 --retry-delay 20 -o {DL}/{seq}/{f} {BASE}/{f}", every=1000)
                break
            except RuntimeError as e:
                print(f"download {f} attempt {attempt + 1}: {e}", flush=True)
    sz = os.path.getsize(f"{DL}/{seq}/{seq}.bag")
    want = int(subprocess.run(f"curl -sI {BASE}/{seq}.bag | grep -i content-length | tr -dc 0-9", shell=True,
                              capture_output=True, text=True).stdout or 0)
    assert sz == want, f"{seq}.bag incomplete: {sz} of {want} bytes"


def main():
    os.makedirs(TMP, exist_ok=True)
    unpack_code()
    import kaggle_common as K
    import kaggle_orbslam3 as KO
    import kaggle_orbslam3_m3ed as KM
    import yaml
    K.STALL_S = 60 * 60
    K.status("start")
    K.clearml_creds()
    K.sh(f"{sys.executable} -m pip -q install evo==1.37.1 pyyaml scipy rosbags 2>&1 | tail -2")
    errs, done = {}, {}

    def dl_all():
        for s in SEQS:
            try:
                download(K, s)
                done[s] = True
            except Exception as e:
                errs[s] = repr(e)
    th = threading.Thread(target=dl_all, daemon=True)
    th.start()                                       # downloads (hours) overlap the ORB-SLAM3 build
    if not os.path.exists("/workspace"):
        os.symlink(REPO, "/workspace")
    KO.build(K)
    K.status("build done")
    from clearml import Dataset
    summary = {}
    for seq in SEQS:
        while seq not in done and seq not in errs:
            th.join(timeout=60)
            K.status("downloading", seq=seq, mb=round(os.path.getsize(f"{DL}/{seq}/{seq}.bag") / 1e6) if os.path.exists(f"{DL}/{seq}/{seq}.bag") else 0)
        if seq in errs:
            summary[seq] = {"download_failed": errs[seq][:300]}
            continue
        D = f"{REPO}/data/rosario/{seq}"
        n = seq[-2:]
        K.sh(f"{sys.executable} {REPO}/tools/rosario/rosario_to_asl.py --bag {DL}/{seq}/{seq}.bag --calib {DL}/{seq}/calibration{n}.yaml "
             f"--gt {DL}/{seq}/{seq}_gt.txt --out {D}", every=1)
        shutil.copy(f"{DL}/{seq}/calibration{n}.yaml", D)
        os.remove(f"{DL}/{seq}/{seq}.bag")
        man = json.load(open(f"{D}/manifest.json"))
        # converted sequence -> ClearML Dataset for the GPU kernel (and later reuse)
        try:
            ds = Dataset.create(dataset_project="vio-bench/datasets", dataset_name=f"rosario/{seq}")
            ds.add_files(D)
            ds.upload()
            ds.finalize()
            print(f"clearml dataset rosario/{seq} -> {ds.id}", flush=True)
            man["clearml_dataset"] = ds.id
        except Exception as e:
            print(f"!! clearml dataset {seq}: {e!r}"[:300], flush=True)
        cal = yaml.safe_load(open(f"{D}/calib.yaml"))
        fps = round(man["cam_rate_hz"])
        summary[seq] = {"manifest": man}
        for mode in ("stereo_inertial", "mono_inertial"):
            st = f"{TMP}/rosario_{seq}_{mode}.yaml"
            KM.settings_yaml(cal, mode, st, fps=fps)
            summary[seq][mode] = KO.run_one(K, seq, D, mode, st, dataset="rosario", lever=f"{D}/lever.yaml", launcher=LAUNCHER)
            json.dump(summary, open(f"{K.OUT}/results/summary.json", "w"), indent=1, default=str)
        shutil.rmtree(D, ignore_errors=True)
    print("SUMMARY", json.dumps(summary, indent=1, default=str), flush=True)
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
