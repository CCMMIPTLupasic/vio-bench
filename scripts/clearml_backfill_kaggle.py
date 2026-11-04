#!/usr/bin/env python3
"""Upload finished Kaggle runs (downloaded to results/kaggle/<run>) to ClearML afterwards, tag `uploaded-later`.
For runs whose kernel had no ClearML logging. Same task layout as methods/ff_vio_kaggle/kaggle_ffvio.py:report_clearml.

  pixi run python scripts/clearml_backfill_kaggle.py ffvio_v6 dbaf_v3 dbaf_v5 dbaf_v8 [--dry]
Task names: ffvio_* -> <method>/rover/<seq>/<variant> (job dir <method>_<variant>); dbaf_* -> dbafusion_exp/rover/<seq>/<variant>.
Only results/main (full runs); smoke runs are skipped.
"""
import argparse, glob, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "methods", "ff_vio_kaggle"))
import kaggle_ffvio  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for run in a.runs:
        for res in sorted(d for d in glob.glob(f"results/kaggle/{run}/results/main/*/*") if os.path.isdir(d)):
            seq, job = res.split("/")[-2:]
            st = json.load(open(f"{res}/run_stats.json")) if os.path.exists(f"{res}/run_stats.json") else {}
            rc = st.get("exit_code", 0)
            ok = rc == 0 and os.path.exists(f"{res}/traj_tum.txt") and os.path.getsize(f"{res}/traj_tum.txt") > 0
            if run.startswith("dbaf"):
                name, task_name = f"dbafusion_{job}", f"dbafusion_exp/rover/{seq}/{job}"
            else:
                name, task_name = job, None
            print(f"{run} {seq} {job} ok={ok}", flush=True)
            if not a.dry:
                kaggle_ffvio.report_clearml(seq, name, res, "main", ok, rc, launcher=run.replace("_v", "-v"),
                                            extra_tags=("uploaded-later",), task_name=task_name)


if __name__ == "__main__":
    main()
