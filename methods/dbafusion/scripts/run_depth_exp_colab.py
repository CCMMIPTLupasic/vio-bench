"""Colab / Kaggle: hypothesis 4 (metric depth prior for VI init) -- DBA-Fusion variants with/without D435i depth on one ROVER sequence.

Data as run_rover_colab.py (T265 left + IMU + GT, rectified), plus D435i depth (fetch_subset.py depth) projected onto
DBA-Fusion's 1/8 grid of T265 cam0 (tools/rover/d435_depth_to_t265.py). Variants (--variants, comma separated):
  base        upstream DBA-Fusion (same config as the main table)
  depth       depth prior on every frame, VI init estimates the scale s as usual
  depth_fix   depth prior on every frame, VI init keeps the (metric) visual scale: s = 1
  depth30_fix depth prior only for the first 30 s (enough for init), s = 1
Each variant -> results/dbafusion_exp/rover/<seq>/<variant>/{traj_tum.txt,log.txt,run_stats.json,eval_se3/...,init.json}
and a ClearML task vio-bench / dbafusion_exp/rover/<seq>/<variant>.

usage: python run_depth_exp_colab.py --seq park_2023-07-31 [--variants base,depth,depth_fix,depth30_fix] [--end_s 120]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

VARIANTS = {
    "base": [],
    "depth": ["--depth_npz", "{npz}"],
    "depth_fix": ["--depth_npz", "{npz}", "--fix_scale"],
    "depth30_fix": ["--depth_npz", "{npz}", "--depth_until_s", "30", "--fix_scale"],
    # metric monocular network depth on the T265 image itself (tools/rover/mono_depth_to_t265.py), no D435i
    "mono30_fix": ["--depth_npz", "{mono}", "--depth_until_s", "30", "--fix_scale"],
    "mono_fix": ["--depth_npz", "{mono}", "--fix_scale"],
    "mono_ab_fix": ["--depth_npz", "{mono}", "--depth_ab", "0.05,0.1,0.05", "--fix_scale"],
    # Metric3D overestimates T265 depth ~1.5x (v5, 24.10): let VI init estimate s, network depth gives the shape only
    "mono30": ["--depth_npz", "{mono}", "--depth_until_s", "30"],
    "mono": ["--depth_npz", "{mono}"],
    "mono_ab": ["--depth_npz", "{mono}", "--depth_ab", "0.05,1.0,0.05"],
}


def init_info(log):
    """VI-init lines of a DBA-Fusion log: the three alignment passes (s, |g|) and whether init happened."""
    L = open(log, errors="replace").read().splitlines()
    gs = [l for l in L if l.startswith("g,s:")]
    s = [float(l.split("]")[-1]) for l in gs]
    g = [float(sum(float(x) ** 2 for x in re.findall(r"[-\d.e+]+", l.split("[")[1].split("]")[0])) ** 0.5) for l in gs]
    return {"alignment_s": s, "alignment_g_norm": g, "n_excitation_rejects": sum("excitation not enough" in l for l in L)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--variants", default="base,depth,depth_fix,depth30_fix")
    ap.add_argument("--end_s", type=float, default=None, help="process only the first N seconds (quick look)")
    ap.add_argument("--repo", default="/content/vio-bench")
    ap.add_argument("--dbaf", default="/content/DBA-Fusion")
    ap.add_argument("--weights", default="/content/cache/dbafusion/droid.pth")
    ap.add_argument("--work", default="/content/work", help="scratch dir for the rectified images")
    ap.add_argument("--no-clearml", action="store_true")
    ap.add_argument("--mono_model", default="metric3d_vit_large")
    ap.add_argument("--validate_mono", action="store_true", help="also fetch D435i depth to check the network's metric scale")
    a = ap.parse_args()
    R, seq = a.repo, a.seq
    scripts, tools = f"{R}/methods/dbafusion/scripts", f"{R}/tools/rover"
    D = f"{R}/data/rover/{seq}"
    top = f"{R}/results/dbafusion_exp/rover/{seq}"
    os.makedirs(top, exist_ok=True)
    sys.path.insert(0, scripts)

    def run(cmd, log, cwd=R):
        print("$", " ".join(cmd)[:300], flush=True)
        with open(log, "w") as lf:
            return subprocess.run(cmd, cwd=cwd, stdout=lf, stderr=subprocess.STDOUT).returncode

    t0 = time.time()
    os.makedirs(f"{R}/data/rover", exist_ok=True)
    shutil.copyfile(f"{tools}/calib/calib_t265.yaml", f"{R}/data/rover/calib_t265.yaml")
    if not os.path.exists(f"{D}/gt_tum.txt"):
        assert run([sys.executable, f"{tools}/fetch_subset.py", "fetch", seq, "--stereo", "no", "--max-gb", "100"], f"{top}/fetch.log") == 0
        assert run([sys.executable, f"{tools}/convert_asl.py", seq], f"{top}/convert.log") == 0
    need_depth = any("{npz}" in VARIANTS[v] for v in a.variants.split(",")) or a.validate_mono
    need_mono = any("{mono}" in VARIANTS[v] for v in a.variants.split(","))
    npz = f"{D}/d435i_on_t265.npz"
    if need_depth and not os.path.exists(npz):
        if not os.path.exists(f"{D}/d435i_depth/FETCH_DONE"):
            assert run([sys.executable, f"{tools}/fetch_subset.py", "depth", seq], f"{top}/fetch_depth.log") == 0
        assert run([sys.executable, f"{tools}/d435_depth_to_t265.py", D, "--check"], f"{top}/depth_project.log") == 0
        print(open(f"{top}/depth_project.log").read()[-400:], flush=True)
    undist = f"{a.work}/undist/{seq}"
    if not os.path.exists(f"{undist}/mav0/cam0/data.csv"):
        assert run([sys.executable, f"{tools}/undistort_asl.py", D, "--size", "640", "480", "--hfov", "100.0", "--out", undist,
                    "--force"], f"{top}/undistort.log") == 0
    mono = f"{D}/mono_on_t265.npz" if not a.end_s else f"{D}/mono_on_t265_{a.end_s:g}s.npz"
    if need_mono and not os.path.exists(mono):
        until = ["--until-s", str(a.end_s)] if a.end_s else []
        assert run([sys.executable, "-u", f"{tools}/mono_depth_to_t265.py", D, "--undist", undist, "--model", a.mono_model,
                    "--compare", npz, "--out", mono] + until, f"{top}/mono_depth.log") == 0, open(f"{top}/mono_depth.log").read()[-1500:]
        print(open(f"{top}/mono_depth.log").read()[-700:], flush=True)
        if os.path.exists(mono.replace(".npz", ".json")):
            shutil.copy(mono.replace(".npz", ".json"), f"{top}/mono_depth.json")
        shutil.copy(mono, f"{top}/{os.path.basename(mono)}")       # keep the network depth (~10-20 MB) for reuse
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)

    cfg = f"{R}/methods/dbafusion/configs/rover_t265.yaml"
    summary = {}
    for v in a.variants.split(","):
        res = f"{top}/{v}"
        os.makedirs(res, exist_ok=True)
        extra = [x.format(npz=npz, mono=mono) for x in VARIANTS[v]] + (["--end_s", str(a.end_s)] if a.end_s else [])
        t1 = time.time()
        rc = run([sys.executable, "-u", f"{scripts}/run_dbafusion.py", "--dbaf_root", a.dbaf, "--asl_dir", undist, "--config", cfg,
                  "--weights", a.weights, "--out", f"{res}/raw_result.txt", "--stats", f"{res}/run_stats.json"] + extra,
                 f"{res}/log.txt", cwd=a.dbaf)
        if rc:
            print(f"!! {v}: run_dbafusion exit {rc}; tail:\n" + "\n".join(open(f"{res}/log.txt").read().splitlines()[-15:]), flush=True)
            summary[v] = {"failed": rc}
            continue
        import to_tum
        to_tum.convert(f"{res}/raw_result.txt", f"{res}/traj_tum.txt")
        out = f"{res}/eval_se3"
        run([sys.executable, f"{R}/eval/evaluate.py", "--gt", f"{D}/gt_tum.txt", "--est", f"{v}={res}/traj_tum.txt", "--dataset",
             "rover", "--seq", seq, "--out-root", out, "--trans-only", "--interp-est", "--lever-arm-calib",
             f"{R}/data/rover/calib_t265.yaml"], f"{res}/eval_se3.log")
        mj = [os.path.join(r, f) for r, _, fs in os.walk(out) for f in fs if f == "metrics.json"]
        m = json.load(open(mj[0]))["methods"][v] if mj else {}
        info = init_info(f"{res}/log.txt")
        info.update(json.load(open(f"{res}/run_stats.json")))
        ape = m.get("ape_trans_m") or {}
        info["ape_rmse"], info["ape_max"] = ape.get("rmse"), ape.get("max")
        info["metrics"] = m
        json.dump(info, open(f"{res}/init.json", "w"), indent=1, default=str)
        summary[v] = {k: info.get(k) for k in ("ape_rmse", "ape_max", "alignment_s", "frames_with_depth", "ab_final", "wall_time_s")}
        if os.path.exists(f"{res}/raw_result_ab.txt"):
            shutil.copy(f"{res}/raw_result_ab.txt", f"{res}/ab.txt")
        print(f"== {v}: {json.dumps(summary[v], default=str)} ({time.time() - t1:.0f} s)", flush=True)
        if not a.no_clearml:
            try:
                from clearml import Task
                task = Task.init(project_name="vio-bench", task_name=f"dbafusion_exp/rover/{seq}/{v}", reuse_last_task_id=False,
                                 tags=["dbafusion", "rover", seq, "depth-prior", v], auto_connect_frameworks=False)
                for k in ("ape_rmse", "ape_max"):
                    if info.get(k) is not None:
                        task.get_logger().report_single_value(k, info[k])
                task.upload_artifact("result", artifact_object=res, wait_on_upload=True)
                task.close()
            except Exception as e:
                print(f"!! clearml {v}: {e!r}"[:200], flush=True)
    json.dump(summary, open(f"{top}/summary.json", "w"), indent=1, default=str)
    print("SUMMARY", json.dumps(summary, default=str), flush=True)
    print("DONE", seq, flush=True)


if __name__ == "__main__":
    main()
