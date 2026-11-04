"""Kaggle script kernel: hypothesis 5a (VGGT feed-forward poses + IMU linear alignment) on the ROVER init phase.

inputs  /kaggle/input/<code dataset>/  vio-bench code snapshot (dir or vio-bench-code.tar.gz; push_kaggle.sh)
outputs /kaggle/working/ff_init/<seq>.csv (+ .log), STATUS.json
Only the first SECONDS of each sequence are fetched (HTTP Range prefix), rectified like the DBA-Fusion runs.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

SEQS = {"park_2023-07-31": "6:36:1", "garden_small_2024-05-29_1": "6:30:1"}   # seq -> window starts a:b:step [s]
SECONDS = 45
LENGTHS = "1.2,3,6"

OUT = "/kaggle/working"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
T0 = time.time()
os.makedirs(f"{OUT}/ff_init", exist_ok=True)


def status(stage, **kw):
    json.dump(dict(stage=stage, elapsed_min=round((time.time() - T0) / 60, 1), **kw), open(f"{OUT}/STATUS.json", "w"), indent=1)
    print(f"##### [{(time.time() - T0) / 60:6.1f} min] {stage} {kw if kw else ''}", flush=True)


def sh(cmd, every=25):
    print("$", cmd[:300], flush=True)
    p = subprocess.Popen(["/bin/bash", "-c", "set -o pipefail; " + cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for i, line in enumerate(p.stdout):
        tail = (tail + [line])[-40:]
        if i % every == 0 or "rror" in line:
            print(line, end="", flush=True)
    p.wait()
    if p.returncode:
        print("".join(tail), flush=True)
        raise RuntimeError(f"failed (exit {p.returncode}): {cmd[:200]}")


def main():
    status("start")
    src = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(p))))
           for p in glob.glob("/kaggle/input/**/methods/dbafusion/scripts/run_dbafusion.py", recursive=True)]
    if src:
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True)
        assert tars, "code snapshot not found"
        os.makedirs(REPO, exist_ok=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    sh(f"{sys.executable} -m pip -q install 'git+https://github.com/facebookresearch/vggt' pyyaml 2>&1 | tail -3")
    status("vggt installed")
    tools = f"{REPO}/tools/rover"
    os.makedirs(f"{REPO}/data/rover", exist_ok=True)
    shutil.copyfile(f"{tools}/calib/calib_t265.yaml", f"{REPO}/data/rover/calib_t265.yaml")
    for seq, starts in SEQS.items():
        D = f"{REPO}/data/rover/{seq}"
        if not os.path.exists(f"{D}/gt_tum.txt"):
            sh(f"cd {REPO} && {sys.executable} {tools}/fetch_subset.py fetch {seq} --stereo no --max-gb 100 --max-seconds {SECONDS}", every=10)
            sh(f"cd {REPO} && {sys.executable} {tools}/convert_asl.py {seq}", every=1000)
        und = f"{TMP}/undist/{seq}"
        sh(f"cd {REPO} && {sys.executable} {tools}/undistort_asl.py {D} --size 640 480 --hfov 100.0 --out {und} --force", every=1000)
        status("data ready", seq=seq)
        sh(f"cd {REPO} && {sys.executable} -u methods/ff_init/vggt_vi_init.py --seqdir {D} --undist {und} "
           f"--calib {REPO}/data/rover/calib_t265.yaml --starts {starts} --lengths {LENGTHS} --out {OUT}/ff_init/{seq}.csv "
           f"2>&1 | tee {OUT}/ff_init/{seq}.log", every=1)
        status("done", seq=seq)
    status("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        status("FAILED", error=repr(e)[:500])
        raise
