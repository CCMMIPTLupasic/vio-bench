"""Kaggle GPU kernel: DBA-Fusion mono / stereo / stereo_imus on Rosario v1 (soybean field, ZED 15 Hz, 12 cm baseline).

Data: ClearML Dataset vio-bench/datasets rosario/<seq>, written by the CPU kernel methods/orbslam3/kaggle_rosario.py
(tools/rosario/rosario_to_asl.py: asl cam0+cam1 gray, IMU in SI, calib.yaml, gt_tum.txt = RTK GPS antenna, lever.yaml).
Same code path as M3ED (kaggle_m3ed_stereo.main): stereo_rect.py at full resolution (672x376), every 2nd frame (7.5 Hz,
as ROVER), estimates moved to the GPS antenna with lever.yaml for the evaluation.

push:  KN=vio-bench-rosario-dbaf CODE=methods/dbafusion/kaggle/kaggle_rosario_dbaf.py \\
       EXTRA_DATASETS='"andreoostanin/vio-bench-dbaf-cache"' KAGGLE_KERNEL_SOURCES='["andreoostanin/vio-bench-dbaf-stereo"]' \\
       bash methods/dbafusion/kaggle/push_kaggle.sh
"""
import glob
import os
import shutil
import sys
import tarfile

SEQS = {"sequence03": "922bddffbf2b4367931547d7145e1d0f"}
REPO = "/tmp/vb/vio-bench"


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
    for p in ("scripts", "tools/rover", "tools/m3ed", "methods/dbafusion/kaggle", "methods/dbafusion/scripts"):
        sys.path.insert(0, f"{REPO}/{p}")


if __name__ == "__main__":
    unpack_code()
    import kaggle_m3ed_stereo as KM
    KM.unpack_code = lambda: None                     # already unpacked
    try:
        KM.main(seqs=SEQS, dataset="rosario", stride=2, rect_scale=1.0, lever="lever.yaml", launcher="rosario-dbaf-v1",
                cam="ZED stereo rectified 672x376", fps=15)
    except Exception as e:
        import kaggle_common as K
        K.status("FAILED", error=repr(e)[:500])
        raise
