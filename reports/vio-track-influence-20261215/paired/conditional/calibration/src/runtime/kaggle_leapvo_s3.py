"""Kaggle GPU kernel: kaggle_leapvo.py with every 3rd frame (02.11), fp16 tracker, on M3ED tree_tunnel (25 -> 8.3 Hz) and
Rosario sequence03 (soybean field, ZED 15 -> 5 Hz). Variants as leapvo-fp16-v1: stereo fp16, stereo + gyro prior sigma 2e-4 rad.

push:  KN=vio-bench-leapvo-s3 CODE=methods/leapvo/kaggle_leapvo_s3.py EXTRA_DATASETS='"andreoostanin/leapvo-weights"' \\
       bash methods/dbafusion/kaggle/push_kaggle.sh
ClearML: vio-bench / leapvo/<m3ed|rosario>/<seq>/<variant>_s3, LAUNCHER leapvo-s3-v1.
"""
import glob
import os
import shutil
import sys
import tarfile

REPO = "/tmp/vb/vio-bench"

if __name__ == "__main__":
    os.makedirs(REPO, exist_ok=True)
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/scripts/kaggle_common.py", recursive=True)]
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        with tarfile.open(sorted(glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True))[0]) as t:
            t.extractall(REPO)
    sys.path.insert(0, f"{REPO}/methods/leapvo")
    import kaggle_leapvo as KL
    KL.LAUNCHER = "leapvo-s3-v1"
    KL.ROVER = []
    KL.CLEARML_SEQS = {**KL.CLEARML_SEQS, **KL.ROSARIO}
    KL.STRIDE = {"m3ed": 3, "rosario": 3}
    KL.VARIANTS = {"stereo_fp16_s3": ["--mode", "stereo", "--fp16"],
                   "stereo_gyro_s2e-4_fp16_s3": ["--mode", "stereo_gyro", "--fp16", "--gyro-sigma", "2e-4"]}
    try:
        KL.main()
    except Exception as e:
        import kaggle_common as K
        K.status("FAILED", error=repr(e)[:500])
        raise
