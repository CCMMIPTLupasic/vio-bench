"""Kaggle GPU kernel: LEAP-VO + stereo prior (fp16) on the fixed benchmark set of 02.11 with the tracks dumped and drawn:
  ROVER garden_large_day_2024-05-29_1 (fine for all methods), ROVER park_2023-07-31 (mono methods fall apart),
  M3ED car_forest_tree_tunnel (scale overestimated by every stereo method), Rosario v1 sequence03 (soybean field).
Per sequence two frame steps (the reference step and every 3rd frame) -> track_viz.py puts their points side by side.
Strides are of the raw rate (ROVER 30 Hz, M3ED 25 Hz, Rosario 15 Hz).

push:  KN=vio-bench-leapvo-bench4 CODE=methods/leapvo/kaggle_leapvo_bench4.py EXTRA_DATASETS='"andreoostanin/leapvo-weights"' \\
       bash methods/dbafusion/kaggle/push_kaggle.sh
ClearML: vio-bench / leapvo/<ds>/<seq>/stereo_fp16_s<N> and leapvo/<ds>/<seq>/tracks, LAUNCHER leapvo-bench4-v1.
"""
import glob
import os
import shutil
import sys
import tarfile

REPO = "/tmp/vb/vio-bench"


def v(stride):
    return ["--mode", "stereo", "--fp16", "--stride", str(stride), "--dump-tracks"]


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
    KL.LAUNCHER = "leapvo-bench4-v1"
    KL.ROVER = ["garden_large_day_2024-05-29_1", "park_2023-07-31"]
    KL.CLEARML_SEQS = {**KL.CLEARML_SEQS, **KL.ROSARIO}
    KL.SEQ_VARIANTS = {"garden_large_day_2024-05-29_1": {"stereo_fp16_s2": v(2), "stereo_fp16_s3": v(3)},
                       "park_2023-07-31": {"stereo_fp16_s2": v(2), "stereo_fp16_s3": v(3)},
                       "tree_tunnel": {"stereo_fp16_s1": v(1), "stereo_fp16_s3": v(3)},
                       "sequence03": {"stereo_fp16_s2": v(2), "stereo_fp16_s3": v(3)}}
    try:
        KL.main()
    except Exception as e:
        import kaggle_common as K
        K.status("FAILED", error=repr(e)[:500])
        raise
