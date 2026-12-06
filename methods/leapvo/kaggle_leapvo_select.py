"""Kaggle GPU kernel: which points LEAP-VO tracks. Upstream grid_grad scores its 8 candidates per cell at (x, x) instead of
(x, y), so the choice is effectively random; leap_stereo.py --select grad scores them right, --select corner by Shi-Tomasi.
Every 3rd frame, 100 points, LEAP-VO + stereo prior (fp16), tracks dumped (keyframe sampling fixed) and drawn, on the fixed set:
  ROVER garden_large_day_2024-05-29_1 (fine for all methods), ROVER park_2023-07-31 (mono methods fall apart),
  M3ED car_forest_tree_tunnel (scale overestimated by every stereo method), Rosario v1 sequence03 (soybean field).
Per sequence upstream / grad / corner -> track_viz.py puts their points side by side. Stride 3 of the raw rate (ROVER 30 Hz,
M3ED 25 Hz, Rosario 15 Hz). Parent: kaggle_leapvo_bench4.py (upstream, s2|s1 and s3, LAUNCHER leapvo-bench4-v1).

push:  KN=vio-bench-leapvo-select CODE=methods/leapvo/kaggle_leapvo_select.py EXTRA_DATASETS='"andreoostanin/leapvo-weights"' \\
       bash methods/dbafusion/kaggle/push_kaggle.sh
ClearML: vio-bench / leapvo/<ds>/<seq>/stereo_fp16_s3_sel_<upstream|grad|corner> and leapvo/<ds>/<seq>/tracks, LAUNCHER leapvo-select-v1.
"""
import glob
import os
import shutil
import sys
import tarfile

REPO = "/tmp/vb/vio-bench"


def v(sel):
    return ["--mode", "stereo", "--fp16", "--stride", "3", "--dump-tracks", "--select", sel]


SEL = {f"stereo_fp16_s3_sel_{s}": v(s) for s in ("grad", "corner", "upstream")}      # grad + corner in the first round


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
    KL.LAUNCHER = "leapvo-select-v1"
    KL.ROVER = ["garden_large_day_2024-05-29_1", "park_2023-07-31"]
    KL.CLEARML_SEQS = {**KL.CLEARML_SEQS, **KL.ROSARIO}
    KL.SEQ_VARIANTS = {}
    KL.VARIANTS = SEL
    try:
        KL.main()
    except Exception as e:
        import kaggle_common as K
        K.status("FAILED", error=repr(e)[:500])
        raise
