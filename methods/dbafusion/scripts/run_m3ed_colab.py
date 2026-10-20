"""Colab: DBA-Fusion on one converted M3ED sequence -> TUM -> evaluate (6DoF GT) -> orientation analysis -> ClearML.

Inputs: <data>/m3ed/<seq>/{asl, gt_tum.txt, dbafusion.yaml} from tools/m3ed/m3ed_to_asl.py, a built DBA-Fusion
(dbafusion_colab.ipynb cells 2-16) and the ClearML env vars. Every result file is uploaded to the ClearML task
vio-bench / dbafusion/m3ed/<seq> as soon as it exists (a later failure never loses an earlier result).

usage: python run_m3ed_colab.py --seq SEQ [--repo /content/vio-bench] [--data /content/data/m3ed]
"""
import argparse
import json
import os
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--repo", default="/content/vio-bench")
    ap.add_argument("--data", default="/content/data/m3ed")
    ap.add_argument("--dbaf", default="/content/DBA-Fusion")
    ap.add_argument("--weights", default="/content/cache/dbafusion/droid.pth")
    ap.add_argument("--results", default="/content/results/dbafusion/m3ed")
    ap.add_argument("--config", default=None, help="config (default <data>/<seq>/dbafusion.yaml)")
    ap.add_argument("--variant", default="", help="name suffix of the result dir / ClearML task for a config variant")
    a = ap.parse_args()
    scripts = f"{a.repo}/methods/dbafusion/scripts"
    sys.path.insert(0, scripts)
    vname = a.seq + (f"__{a.variant}" if a.variant else "")
    seq_dir, res = f"{a.data}/{a.seq}", f"{a.results}/{vname}"
    os.makedirs(res, exist_ok=True)
    cfg_path, gt = a.config or f"{seq_dir}/dbafusion.yaml", f"{seq_dir}/gt_tum.txt"
    import yaml
    from clearml import Task
    cfg = yaml.safe_load(open(cfg_path))
    task = Task.init(project_name="vio-bench", task_name=f"dbafusion/m3ed/{vname}", reuse_last_task_id=False,
                     tags=["dbafusion", "m3ed", a.seq] + ([a.variant] if a.variant else []), auto_connect_frameworks=False)
    task.connect(cfg, name="config")
    task.connect(json.load(open(f"{seq_dir}/manifest.json")), name="sequence")
    log = task.get_logger()

    def up(name, path):
        if os.path.exists(path):
            try:
                task.upload_artifact(name, artifact_object=path, wait_on_upload=True)
            except Exception as e:  # keep going: the other artifacts are still worth having
                print(f"!! upload {name} failed: {e!r}"[:300], flush=True)

    def run(cmd, logfile):
        print("$", " ".join(cmd), flush=True)
        with open(logfile, "w") as lf:
            p = subprocess.run(cmd, cwd=a.dbaf, stdout=lf, stderr=subprocess.STDOUT)
        return p.returncode

    rc = run([sys.executable, f"{scripts}/asl_to_dbafusion.py", "--asl_dir", f"{seq_dir}/asl", "--config", cfg_path,
              "--check"], f"{res}/check.log")
    up("check_log", f"{res}/check.log")
    t0 = time.time()
    rc = run([sys.executable, "-u", f"{scripts}/run_dbafusion.py", "--dbaf_root", a.dbaf, "--asl_dir", f"{seq_dir}/asl",
              "--config", cfg_path, "--weights", a.weights, "--out", f"{res}/raw_result.txt",
              "--stats", f"{res}/run_stats.json"], f"{res}/log.txt")
    up("log", f"{res}/log.txt")
    if rc:
        task.add_tags(["failed"]); task.mark_failed(status_reason=f"run_dbafusion exit {rc}"); print("RUN FAILED", rc)
        return
    import to_tum
    info = to_tum.convert(f"{res}/raw_result.txt", f"{res}/traj_tum.txt")
    stats = json.load(open(f"{res}/run_stats.json")); stats.update(info); stats["wall_s"] = time.time() - t0
    json.dump(stats, open(f"{res}/run_stats.json", "w"), indent=1)
    for n, p in [("traj_tum", "traj_tum.txt"), ("raw_result", "raw_result.txt"), ("run_stats", "run_stats.json")]:
        up(n, f"{res}/{p}")
    up("config_used", cfg_path)
    print("TRAJ", info, flush=True)

    # APE/RPE with the repo evaluation (full 6DoF GT: rotation metrics on), SE(3) and Sim(3)
    summary = {"run": stats}
    for name, extra in [("se3", []), ("sim3", ["--sim3"])]:
        out = f"{res}/eval_{name}"
        rc = run([sys.executable, f"{a.repo}/eval/evaluate.py", "--gt", gt, "--est", f"dbafusion={res}/traj_tum.txt",
                  "--dataset", "m3ed", "--seq", a.seq, "--out-root", out] + extra, f"{res}/eval_{name}.log")
        up(f"eval_{name}_log", f"{res}/eval_{name}.log")
        up(f"eval_{name}", out)
        mj = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs if f == "metrics.json"]
        if mj:
            m = json.load(open(mj[0])); summary[name] = m
            flat = {}

            def walk(d, pre=""):
                for k, v in (d.items() if isinstance(d, dict) else []):
                    if isinstance(v, dict): walk(v, f"{pre}{k}/")
                    elif isinstance(v, (int, float)) and not isinstance(v, bool): flat[f"{pre}{k}"] = v
            walk(m)
            for k, v in flat.items():
                log.report_single_value(f"{name}/{k}", v)
    # orientation errors vs 6DoF GT (+ IMU-only filter baseline, flat-ground baseline)
    rc = run([sys.executable, f"{a.repo}/eval/orientation_m3ed.py", "--seq-dir", seq_dir, "--est", f"dbafusion={res}/traj_tum.txt",
              "--out", f"{res}/orientation"], f"{res}/orientation.log")
    up("orientation_log", f"{res}/orientation.log")
    up("orientation", f"{res}/orientation")
    if os.path.exists(f"{res}/orientation/metrics.json"):
        om = json.load(open(f"{res}/orientation/metrics.json")); summary["orientation"] = om
        for src, d in om.get("sources", {}).items():
            for k, v in d.items():
                for kk, vv in (v.items() if isinstance(v, dict) else [("", v)]):
                    if isinstance(vv, (int, float)): log.report_single_value(f"orientation/{src}/{k}/{kk}".rstrip("/"), vv)
    json.dump(summary, open(f"{res}/summary.json", "w"), indent=1, default=str)
    up("summary", f"{res}/summary.json")
    task.close()
    print("DONE", a.seq, flush=True)


if __name__ == "__main__":
    main()
