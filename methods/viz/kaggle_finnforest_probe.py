"""Kaggle CPU kernel: reconnaissance of FinnForest (Tampere, car on forest roads, CC BY 4.0, Fairdata/IDA) before writing a
converter: what is inside the ground-truth/calibration archive and the smallest summer sequence (S03, 8 Hz rectified
images, 7.9 GB): file layout, image size/rate, whether IMU data and camera-IMU extrinsics exist, GT format.

Download: Etsin issues a one-file URL (POST https://etsin.fairdata.fi/api/download/authorize {cr_id, file}); no login, no
HTTP ranges. Small files (calibration, GT, toolkit, listings, one image per camera) -> ClearML task vio-bench / probe/finnforest.

push:  GPU=0 KN=vio-bench-finnforest-probe CODE=methods/viz/kaggle_finnforest_probe.py bash methods/dbafusion/kaggle/push_kaggle.sh
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

CR = "06926f4b-b36a-4d6e-873c-aa3e7d84ab49"
FILES = ["/Forest_Dataset/AllGroundTruths_and_Calibration.zip", "/Forest_Dataset/toolkit.zip",
         "/Forest_Dataset/RectifiedData/rectifiedImageFormat/dataset_8Hz/S03_8HZ_summer_seq3_shortOdomSeq.zip"]
TMP = "/tmp/ff"
OUT = "/kaggle/working/probe"


def url(path):
    import requests
    r = requests.post("https://etsin.fairdata.fi/api/download/authorize", json={"cr_id": CR, "file": path}, timeout=60)
    r.raise_for_status()
    return r.json()["url"]


def fetch(path):
    dst = f"{TMP}/{os.path.basename(path)}"
    for attempt in range(5):
        t0 = time.time()
        rc = subprocess.run(["curl", "-sS", "--fail", "-o", dst, url(path)]).returncode
        if rc == 0 and zipfile.is_zipfile(dst):
            print(f"{path}: {os.path.getsize(dst) / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
            return dst
        print(f"{path}: attempt {attempt + 1} failed (rc {rc})", flush=True)
    raise RuntimeError(f"download failed: {path}")


def main():
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    c = glob.glob("/kaggle/input/**/clearml.conf", recursive=True)
    assert c, "clearml-creds not attached"
    shutil.copy(c[0], os.path.expanduser("~/clearml.conf"))
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "clearml"], check=True)
    report = {}
    for path in FILES:
        z = fetch(path)
        name = os.path.basename(z)
        with zipfile.ZipFile(z) as zf:
            infos = zf.infolist()
            exts = {}
            for i in infos:
                e = os.path.splitext(i.filename)[1].lower() or "(dir)"
                exts.setdefault(e, [0, 0])
                exts[e][0] += 1
                exts[e][1] += i.file_size
            dirs = sorted({os.path.dirname(i.filename) for i in infos})
            report[name] = dict(n=len(infos), bytes=sum(i.file_size for i in infos), ext=exts, dirs=dirs[:200])
            open(f"{OUT}/{name}.list.txt", "w").write("\n".join(f"{i.file_size}\t{i.filename}" for i in infos))
            small = [i for i in infos if not i.is_dir() and (i.file_size < 20e6 and os.path.splitext(i.filename)[1].lower()
                                                               not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))]
            for i in small[:400]:
                zf.extract(i, f"{OUT}/{name}_files")
            seen = set()
            for i in infos:                                        # one image per image directory
                d = os.path.dirname(i.filename)
                if os.path.splitext(i.filename)[1].lower() in (".png", ".jpg", ".jpeg") and d not in seen:
                    seen.add(d)
                    zf.extract(i, f"{OUT}/{name}_images")
        if "S03" not in name:
            os.remove(z)
    json.dump(report, open(f"{OUT}/report.json", "w"), indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("n", "bytes", "ext")} for k, v in report.items()}, indent=1), flush=True)
    from clearml import Task
    task = Task.init(project_name="vio-bench", task_name="probe/finnforest", reuse_last_task_id=False,
                     auto_connect_frameworks=False, auto_connect_streams=False, auto_resource_monitoring=False)
    task.add_tags(["kaggle", "probe", "finnforest"])
    shutil.make_archive(f"{TMP}/probe", "zip", OUT)
    task.upload_artifact("probe.zip", artifact_object=f"{TMP}/probe.zip")
    task.upload_artifact("report.json", artifact_object=f"{OUT}/report.json")
    task.flush(wait_for_uploads=True)
    task.close()
    print("probe task", task.id, flush=True)


if __name__ == "__main__":
    main()
