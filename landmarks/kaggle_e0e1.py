"""Kaggle CPU script kernel: E0 (flow cache) + E1 (far-landmark rules) on ROVER, every job logged to ClearML.

inputs  /kaggle/input/<code dataset>/  vio-bench code snapshot (vio-bench-code.tar.gz, push: landmarks/push_kaggle.sh)
        /kaggle/input/<clearml-creds>/clearml.conf
outputs /kaggle/working/fl/<seq>/<cam>/..., /kaggle/working/STATUS.json, /kaggle/working/fl/<seq>_<cam>.log
Frames come straight from the HuggingFace ROVER mirror (HTTP Range), nothing is stored but the per-cell cache.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

MODE = os.environ.get("FL_MODE", "smoke")       # push_kaggle.sh prepends MODE = "..." to this file
DS = os.environ.get("FL_DS", "rover")           # rover | fieldsafe
FS_BAGS = {"smoke": ["2016-10-25-11-41-21_example"], "full": ["2016-10-25-11-09-42"]}
SEQS = ["garden_small_2024-05-29_1", "park_2023-07-31", "campus_small_2024-02-19"]
CAMS = ["d435", "picam", "t265"]
ONLY = [j for j in os.environ.get("FL_ONLY", "").split(",") if j]   # e.g. "park_2023-07-31/d435": rerun these jobs only

OUT = "/kaggle/working"
REPO = "/tmp/vio-bench"
T0 = time.time()
STALL_S, TRACEBACK_GRACE_S = 20 * 60, 60


def status(stage, **kw):
    json.dump(dict(stage=stage, mode=MODE, elapsed_min=round((time.time() - T0) / 60, 1), **kw), open(f"{OUT}/STATUS.json", "w"), indent=1)
    print(f"##### [{(time.time() - T0) / 60:6.1f} min] {stage} {kw if kw else ''}", flush=True)


def sh(cmd):
    print("$", cmd[:300], flush=True)
    subprocess.run(["/bin/bash", "-c", cmd], check=True)


def run_job(seq, cam, extra, module="landmarks.job"):
    """job in its own process group; killed when stuck (Traceback + silence, or long silence)."""
    log = f"{OUT}/fl/{seq}_{cam}.log"
    cmd = [sys.executable, "-u", "-W", "ignore", "-m", module, "--out", f"{OUT}/fl"] + extra
    if module == "landmarks.job":
        cmd += ["--seq", seq, "--cam", cam]
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        last, size, tb = time.time(), 0, False
        while p.poll() is None:
            time.sleep(10)
            s = os.path.getsize(log)
            if s != size:
                size, last = s, time.time()
                txt = open(log, errors="replace").read()
                tb = "Traceback" in txt
                print(f"  [{seq}/{cam}] " + txt.strip().splitlines()[-1][:200], flush=True)
            quiet = time.time() - last
            if (tb and quiet > TRACEBACK_GRACE_S) or quiet > STALL_S:
                os.killpg(p.pid, 9); p.wait()
                print(f"!! killed stuck job {seq}/{cam} (traceback={tb}, quiet {quiet:.0f} s)", flush=True)
                return -9
    print(open(log, errors="replace").read()[-1500:], flush=True)
    return p.returncode


def main():
    status("start")
    src = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/landmarks/job.py", recursive=True)]
    if src:                                   # Kaggle unpacks archives in datasets
        shutil.copytree(src[0], REPO, dirs_exist_ok=True)
    else:
        tars = glob.glob("/kaggle/input/**/vio-bench-code.tar.gz", recursive=True)
        assert tars, "code snapshot not found: " + repr(glob.glob("/kaggle/input/*/*")[:20])
        os.makedirs(REPO, exist_ok=True)
        with tarfile.open(tars[0]) as t:
            t.extractall(REPO)
    c = glob.glob("/kaggle/input/**/clearml.conf", recursive=True)
    if not c:
        raise SystemExit("clearml-creds dataset not attached: add andreoostanin/clearml-creds to dataset_sources")
    shutil.copy(c[0], os.path.expanduser("~/clearml.conf"))
    sh(f"{sys.executable} -m pip -q install clearml requests lz4 2>&1 | tail -2")
    from clearml import Task
    Task.get_tasks(project_name="far-landmarks", task_name="^__probe__$")   # bad keys / no network -> raises here
    status("clearml ok", cpus=os.cpu_count())
    os.makedirs(f"{OUT}/fl", exist_ok=True)
    res = {}
    if DS == "fieldsafe":
        for bag in FS_BAGS[MODE]:
            status("job", bag=bag, done=res)
            res[bag] = run_job(bag, "multisense", ["--bag", bag] + (["--tag", "smoke"] if MODE == "smoke" else []), module="landmarks.job_fs")
        status("DONE", done=res)
        return
    seqs, extra = (SEQS[:1], ["--t-max", "60", "--tag", "smoke"]) if MODE == "smoke" else (SEQS, [])
    for seq in seqs:
        for cam in CAMS:
            if ONLY and f"{seq}/{cam}" not in ONLY:
                continue
            status("job", seq=seq, cam=cam, done=res)
            rc = run_job(seq, cam, extra)
            res[f"{seq}/{cam}"] = rc
    status("DONE", done=res)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        status("FAILED", error=repr(e)[:500])
        raise
