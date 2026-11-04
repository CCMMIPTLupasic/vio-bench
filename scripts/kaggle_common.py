"""Shared pieces of the vio-bench Kaggle kernels that run on ROVER (methods/*/kaggle_*.py).

The kernel script itself only unpacks the code snapshot (push_kaggle.sh) into REPO and then imports this module:
  logging/status, shell with tail, ClearML credentials (fail fast), ROVER data prep (mono or stereo, rectified or raw),
  evaluation (APE via eval/evaluate.py, speed via eval/speed_eval.py), one ClearML task per job, and a watchdog
  that kills a job's process group when it hangs (VIGS v7 lost a 12 h quota that way).
"""
import glob
import gzip
import json
import os
import shutil
import signal
import subprocess
import sys
import time

OUT = "/kaggle/working"
TMP = "/tmp/vb"
REPO = f"{TMP}/vio-bench"
T0 = time.time()
CALIB = f"{REPO}/tools/rover/calib/calib_t265.yaml"
HOST_TAG = "kaggle"                                   # ClearML tag of where the job ran (ssh launchers override it)


def status(stage, **kw):
    json.dump(dict(stage=stage, elapsed_min=round((time.time() - T0) / 60, 1), **kw), open(f"{OUT}/STATUS.json", "w"), indent=1)
    print(f"##### [{(time.time() - T0) / 60:6.1f} min] {stage} {kw if kw else ''}", flush=True)


def sh(cmd, env=None, every=25, log=None):
    print("$", cmd[:300], flush=True)
    p = subprocess.Popen(["/bin/bash", "-c", "set -o pipefail; " + cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    tail = []
    lf = open(log, "a") if log else None
    for i, line in enumerate(p.stdout):
        tail = (tail + [line])[-60:]
        if lf:
            lf.write(line)
        if i % every == 0 or "rror" in line:
            print(line, end="", flush=True)
    p.wait()
    if lf:
        lf.close()
    if p.returncode:
        print("".join(tail), flush=True)
        raise RuntimeError(f"failed (exit {p.returncode}): {cmd[:200]}")


def find_inputs(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def clearml_creds():
    """Fail fast without ClearML: every job is reported there (private dataset andreoostanin/clearml-creds)."""
    c = find_inputs("clearml.conf")
    assert c, "clearml.conf not found: add andreoostanin/clearml-creds to dataset_sources"
    shutil.copy(c[0], os.path.expanduser("~/clearml.conf"))
    sh(f"{sys.executable} -m pip -q install clearml 2>&1 | tail -2")
    from clearml import Task
    Task.get_tasks(project_name="vio-bench", task_name="^__probe__$")   # bad keys / no network -> raises here
    print("clearml: ok", flush=True)


# ------------------------------------------------------------------ data

def fetch_asl(seq, stereo):
    """ROVER T265 (+ right camera if stereo) + IMU + GT in ASL layout at REPO/data/rover/<seq>/asl (HuggingFace mirror)."""
    D = f"{REPO}/data/rover/{seq}"
    os.makedirs(f"{REPO}/data/rover", exist_ok=True)
    shutil.copyfile(CALIB, f"{REPO}/data/rover/calib_t265.yaml")
    if not os.path.exists(f"{D}/asl/mav0/cam0/data.csv") or (stereo and not os.path.exists(f"{D}/asl/mav0/cam1/data.csv")):
        py, tools = sys.executable, f"{REPO}/tools/rover"
        sh(f"cd {REPO} && {py} {tools}/fetch_subset.py fetch {seq} --stereo {'yes' if stereo else 'no'} --max-gb 100 "
           f"&& {py} {tools}/convert_asl.py {seq}", every=200)
    assert os.path.exists(f"{D}/gt_tum.txt")
    return D


def rect_check(undist, n=20):
    """Median |dy| (px) of ORB matches between rectified left/right images: ~0 for a correct stereo rectification."""
    import cv2
    import numpy as np
    names = sorted(os.listdir(f"{undist}/mav0/cam0/data"))
    orb, bf, dys = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True), []
    for f in names[len(names) // 10::max(1, len(names) // n)][:n]:
        l, r = (cv2.imread(f"{undist}/mav0/{c}/data/{f}", 0) for c in ("cam0", "cam1"))
        kl, dl = orb.detectAndCompute(l, None)
        kr, dr = orb.detectAndCompute(r, None)
        if dl is None or dr is None:
            continue
        for m in bf.match(dl, dr):
            (xl, yl), (xr, yr) = kl[m.queryIdx].pt, kr[m.trainIdx].pt
            if m.distance < 40 and 0 < xl - xr < 80:
                dys.append(abs(yl - yr))
    return dict(rect_dy_med_px=float(np.median(dys)) if dys else None, rect_dy_p90_px=float(np.percentile(dys, 90)) if dys else None,
                rect_matches=len(dys))


# ------------------------------------------------------------------ evaluation + ClearML

def evaluate(res, label, traj, gt, lever=CALIB, dataset="rover"):
    """APE (SE(3); ROVER: prism lever arm from `lever`, None when the GT is already the IMU/body pose, e.g. M3ED) and
    speed error over 1/3 s windows; returns a flat dict of numbers."""
    arm = ["--lever-arm-calib", lever] if lever else []
    out = {}
    if not (os.path.exists(traj) and os.path.getsize(traj)):
        return out
    ev = f"{res}/eval_{label}"
    subprocess.run([sys.executable, f"{REPO}/eval/evaluate.py", "--gt", gt, "--est", f"{label}={traj}", "--dataset", dataset,
                    "--seq", "seq", "--out-root", ev, "--trans-only", "--interp-est"] + arm,
                   stdout=open(f"{ev}.log", "w"), stderr=subprocess.STDOUT, cwd=REPO)
    mj = sorted(glob.glob(f"{ev}/**/metrics.json", recursive=True))
    if mj:
        r = next(iter(json.load(open(mj[0]))["methods"].values()))
        for k, x in (r.get("ape_trans_m") or {}).items():
            if isinstance(x, (int, float)):
                out[f"ape_{k}"] = float(x)
        for k in ("n_matched", "duration_s", "gt_path_length_m", "est_path_length_m"):
            if isinstance(r.get(k), (int, float)):
                out[k] = float(r[k])
    sj = f"{res}/speed_{label}.json"
    subprocess.run([sys.executable, f"{REPO}/eval/speed_eval.py", "--gt", gt, "--est", f"{label}={traj}", "--json", sj] + arm, stdout=open(f"{res}/speed_{label}.log", "w"), stderr=subprocess.STDOUT, cwd=REPO)
    if os.path.exists(sj):
        for W, d in json.load(open(sj))[label].items():
            for k, x in d.items():
                out[f"speed{W}_{k}"] = float(x)
    return out


def report_clearml(task_name, res, params, values, tags, ok, rc, series=None):
    """One task per job: params, single values, optional time series {title: {series: [(it, value)]}}, eval plots, artifacts.
    Warns instead of raising: the files stay in the kernel output and can be uploaded later (tag uploaded-later)."""
    try:
        from clearml import Task
        task = Task.init(project_name="vio-bench", task_name=task_name, reuse_last_task_id=False,
                         auto_connect_frameworks=False, auto_connect_streams=False, auto_resource_monitoring=False)
        task.add_tags([HOST_TAG, *tags] + ([] if ok else ["failed"]))
        task.connect(dict(params, exit_code=rc), name="run")
        lg = task.get_logger()
        for k, x in values.items():
            if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x:
                lg.report_single_value(k, float(x))
        for title, ss in (series or {}).items():
            for s, pts in ss.items():
                for it, v in pts:
                    lg.report_scalar(title, s, float(v), iteration=int(it))
        for img in glob.glob(f"{res}/eval_*/**/*.png", recursive=True):
            lg.report_image("eval", os.path.relpath(img, res)[:-4], iteration=0, local_path=img)
        for f in sorted(glob.glob(f"{res}/*")):
            if os.path.isfile(f) and os.path.getsize(f) < 200e6:
                task.upload_artifact(os.path.basename(f), artifact_object=f)
        task.flush(wait_for_uploads=True)
        tid = task.id
        task.close()                                   # the next Task.init in this process needs the current task closed
        if not ok:                                     # mark_failed on the live task makes ClearML kill this process
            Task.get_task(task_id=tid).mark_failed(status_reason=f"exit {rc}", force=True)
        print(f"clearml: {task_name} -> {task.id}", flush=True)
        return task.id
    except Exception as e:
        print(f"!! clearml report {task_name} failed: {e!r}"[:300], flush=True)


def gzip_log(path):
    if os.path.exists(path):
        with open(path, "rb") as f, gzip.open(path + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
        os.remove(path)


# ------------------------------------------------------------------ jobs with a watchdog

STALL_S, TRACEBACK_GRACE_S = 20 * 60, 60


def stuck(logs):
    logs = [f for f in logs if os.path.exists(f)]
    if not logs:
        return None
    idle = time.time() - max(os.path.getmtime(f) for f in logs)
    tb = any("Traceback (most recent call last)" in open(f, errors="replace").read() for f in logs)
    if tb and idle > TRACEBACK_GRACE_S:
        return f"Traceback and no output for {idle:.0f} s"
    if idle > STALL_S:
        return f"no output for {idle:.0f} s"
    return None


def kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    p.wait()


def start(cmd, log, env=None, cwd=None):
    print(f"$ {' '.join(cmd)[:400]}", flush=True)
    lf = open(log, "w")
    lf.write("# " + " ".join(cmd) + "\n")
    lf.flush()
    return subprocess.Popen(cmd, env=env, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)


def wait(p, logs, poll=10):
    """Wait for a job; kill its process group when it is stuck. Returns the exit code (-9 when killed)."""
    while p.poll() is None:
        why = stuck(logs)
        if why:
            print(f"!! watchdog: {why} -> killed", flush=True)
            kill(p)
            return -9
        time.sleep(poll)
    return p.returncode
