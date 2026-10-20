"""Colab: one ROVER sequence end-to-end -> ClearML (data are expected under <repo>/data/rover/<seq>, see below).

Steps (each result is uploaded as soon as it exists):
  fetch T265 cam_left + IMU + GT (tools/rover/fetch_subset.py fetch --stereo no) -> convert_asl.py -> VN-100 / D435i IMU
  (fetch_subset.py aux) -> ClearML Dataset vio-bench/datasets rover/<seq> (asl + gt + aux) -> rectify (undistort_asl.py)
  -> DBA-Fusion (configs/rover_t265.yaml) -> TUM -> eval/evaluate.py (--trans-only --interp-est --lever-arm-calib, SE3 and
  Sim3) -> eval/orientation_rover.py (DBA-Fusion vs VN-100 vs T265 filters vs GT-derived heading/slope) -> ClearML task
  vio-bench / dbafusion/rover/<seq>.

usage: python run_rover_colab.py --seq garden_large_day_2024-05-29_1 [--repo /content/vio-bench]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo", default="/content/vio-bench")
    ap.add_argument("--dbaf", default="/content/DBA-Fusion")
    ap.add_argument("--weights", default="/content/cache/dbafusion/droid.pth")
    a = ap.parse_args()
    R, seq = a.repo, a.seq
    scripts, tools = f"{R}/methods/dbafusion/scripts", f"{R}/tools/rover"
    D = f"{R}/data/rover/{seq}"
    res = f"{R}/results/dbafusion/rover/{seq}"
    os.makedirs(res, exist_ok=True)
    sys.path.insert(0, scripts)

    def run(cmd, log, cwd=R):
        print("$", " ".join(cmd), flush=True)
        with open(log, "w") as lf:
            return subprocess.run(cmd, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT).returncode

    t0 = time.time()
    os.makedirs(f"{R}/data/rover", exist_ok=True)
    shutil.copyfile(f"{tools}/calib/calib_t265.yaml", f"{R}/data/rover/calib_t265.yaml")
    if not os.path.exists(f"{D}/gt_tum.txt"):
        assert run([sys.executable, f"{tools}/fetch_subset.py", "fetch", seq, "--stereo", "no", "--max-gb", "100"], f"{res}/fetch.log") == 0
        assert run([sys.executable, f"{tools}/convert_asl.py", seq], f"{res}/convert.log") == 0
    if not os.path.exists(f"{D}/aux/vn100_imu.txt"):
        run([sys.executable, f"{tools}/fetch_subset.py", "aux", seq], f"{res}/aux.log")
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)

    from clearml import Dataset, Task
    ds = subprocess.Popen([sys.executable, "-c", f"""
from clearml import Dataset
ds = Dataset.create(dataset_project="vio-bench/datasets", dataset_name="rover/{seq}", dataset_tags=["rover", "{seq}", "t265", "vn100", "asl"],
                    description="ROVER {seq}: T265 left fisheye (ASL) + T265 IMU + VN-100 (filtered orientation) + D435i IMU + total-station GT")
ds.add_files("{D}"); ds.upload(show_progress=False, max_workers=8); ds.finalize(); print("DATASET", ds.id)
"""], stdout=open(f"{res}/dataset.log", "w"), stderr=subprocess.STDOUT)

    undist = f"/content/work/undist/{seq}"
    if not os.path.exists(f"{undist}/mav0/cam0/data.csv"):
        assert run([sys.executable, f"{tools}/undistort_asl.py", D, "--size", "640", "480", "--hfov", "100.0", "--out", undist,
                    "--force"], f"{res}/undistort.log") == 0
    cfg = f"{R}/methods/dbafusion/configs/rover_t265.yaml"
    task = Task.init(project_name="vio-bench", task_name=f"dbafusion/rover/{seq}", reuse_last_task_id=False,
                     tags=["dbafusion", "rover", seq], auto_connect_frameworks=False)
    log = task.get_logger()

    def up(name, path):
        if os.path.exists(path):
            try:
                task.upload_artifact(name, artifact_object=path, wait_on_upload=True)
            except Exception as e:
                print(f"!! upload {name}: {e!r}"[:200], flush=True)

    rc = run([sys.executable, "-u", f"{scripts}/run_dbafusion.py", "--dbaf_root", a.dbaf, "--asl_dir", undist, "--config", cfg,
              "--weights", a.weights, "--out", f"{res}/raw_result.txt", "--stats", f"{res}/run_stats.json"], f"{res}/log.txt", cwd=a.dbaf)
    up("log", f"{res}/log.txt")
    if rc:
        task.mark_failed(status_reason=f"run_dbafusion exit {rc}"); print("RUN FAILED", rc); ds.wait(); return
    import to_tum
    info = to_tum.convert(f"{res}/raw_result.txt", f"{res}/traj_tum.txt")
    for n, p in [("traj_tum", "traj_tum.txt"), ("raw_result", "raw_result.txt"), ("run_stats", "run_stats.json")]:
        up(n, f"{res}/{p}")
    summary = {"run": json.load(open(f"{res}/run_stats.json")), "tum": info}
    for name, extra in [("se3", []), ("sim3", ["--sim3"])]:
        out = f"{res}/eval_{name}"
        run([sys.executable, f"{R}/eval/evaluate.py", "--gt", f"{D}/gt_tum.txt", "--est", f"dbafusion={res}/traj_tum.txt", "--dataset",
             "rover", "--seq", seq, "--out-root", out, "--trans-only", "--interp-est", "--lever-arm-calib",
             f"{R}/data/rover/calib_t265.yaml"] + extra, f"{res}/eval_{name}.log")
        up(f"eval_{name}", out); up(f"eval_{name}_log", f"{res}/eval_{name}.log")
        mj = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs if f == "metrics.json"]
        if mj:
            m = json.load(open(mj[0])); summary[name] = m

            def walk(d, pre=""):
                for k, v in (d.items() if isinstance(d, dict) else []):
                    if isinstance(v, dict): walk(v, f"{pre}{k}/")
                    elif isinstance(v, (int, float)) and not isinstance(v, bool): log.report_single_value(f"{name}/{pre}{k}", v)
            walk(m)
    run([sys.executable, f"{R}/eval/orientation_rover.py", "--seqs", seq, "--skip-dbaf-park", "0"], f"{res}/orientation.log")
    up("orientation_log", f"{res}/orientation.log")
    od = f"{R}/results/orientation/rover/{seq}"
    up("orientation", od)
    if os.path.exists(f"{od}/metrics.json"):
        om = json.load(open(f"{od}/metrics.json")); summary["orientation"] = om
        for src, d in om.get("sources", {}).items():
            for k, v in d.items():
                if isinstance(v, dict) and "rmse_deg" in v: log.report_single_value(f"orientation/{src}/{k}", v["rmse_deg"])
    json.dump(summary, open(f"{res}/summary.json", "w"), indent=1, default=str)
    up("summary", f"{res}/summary.json")
    task.close()
    ds.wait()
    print("DONE", seq, open(f"{res}/dataset.log").read()[-200:], flush=True)


if __name__ == "__main__":
    main()
