"""Kaggle GPU kernel: kaggle_leapvo.py sweep (02.11): every 2nd / 4th frame (100 points), and every 3rd frame with 50 / 25 points per frame
(5x5 grid instead of 10x10), fp16 tracker, stereo prior only, on M3ED tree_tunnel and
Rosario sequence03; the --stride in the variant args overrides the per-dataset one (argparse: last wins).

push:  KN=vio-bench-leapvo-sweep CODE=methods/leapvo/kaggle_leapvo_sweep.py EXTRA_DATASETS='"andreoostanin/leapvo-weights"' \\
       bash methods/dbafusion/kaggle/push_kaggle.sh
ClearML: vio-bench / leapvo/<m3ed|rosario>/<seq>/stereo_fp16_s<N>[_p<M>], LAUNCHER leapvo-sweep-v1.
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
    KL.LAUNCHER = "leapvo-sweep-v1"
    KL.ROVER = []
    KL.CLEARML_SEQS = {**KL.CLEARML_SEQS, **KL.ROSARIO}
    KL.STRIDE = {"m3ed": 3, "rosario": 3}
    KL.VARIANTS = {"stereo_fp16_s2": ["--mode", "stereo", "--fp16", "--stride", "2"],
                   "stereo_fp16_s4": ["--mode", "stereo", "--fp16", "--stride", "4"],
                   "stereo_fp16_s3_p50": ["--mode", "stereo", "--fp16", "--stride", "3", "--patches", "50"],
                   "stereo_fp16_s3_p25": ["--mode", "stereo", "--fp16", "--stride", "3", "--patches", "25"]}
    try:
        KL.main()
    except Exception as e:
        import kaggle_common as K
        K.status("FAILED", error=repr(e)[:500])
        raise
