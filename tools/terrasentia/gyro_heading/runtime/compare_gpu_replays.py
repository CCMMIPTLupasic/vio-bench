"""Run the frozen, cached TerraSentia command sequentially in three fresh output directories."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(reference, variant):
    for filename in ("traj_tum.txt", "track_depth_summary.json"):
        if digest(reference / filename) != digest(variant / filename):
            raise ValueError(f"{variant.name}: {filename} differs")
    with (np.load(reference / "track_depth_latest.npz", allow_pickle=False) as a,
          np.load(variant / "track_depth_latest.npz", allow_pickle=False) as b):
        if set(a.files) != set(b.files):
            raise ValueError(f"{variant.name}: snapshot fields differ")
        for name in a.files:
            np.testing.assert_equal(a[name], b[name], err_msg=f"{variant.name}: {name}")


def run(archived_command, entrypoint, root):
    command = json.loads(archived_command.read_text())
    if (not isinstance(command, list) or len(command) < 4 or command[1] != "-u"
            or Path(command[2]).name != "leap_stereo.py"):
        raise ValueError("Expected the archived leap_stereo.py command array")
    required = {"--tracker": "cached", "--select": "cached", "--depth-noise-model": "disparity",
                "--rgbd-depth-observations": "tracked", "--ba-iters": "4"}
    for option, expected in required.items():
        if option == "--ba-iters" and option not in command:
            continue  # pinned archive default
        if command[command.index(option) + 1] != expected:
            raise ValueError(f"Unexpected {option} value")
    from clearml import Task
    project = Task.get_task(task_id="67690b130b404e83b894cc4a7d250258").get_project_name()
    original = Path(command[command.index("--out") + 1])
    # The archived output is useful as an external control if it is still on this GPU.
    command[2] = str(entrypoint.resolve(strict=True))
    if root.exists():
        raise FileExistsError(f"Choose a new output directory: {root}")
    root.mkdir(parents=True)
    modes = {"baseline": [], "final": ["--final-track-depth-snapshot"],
             "final_and_reuse": ["--final-track-depth-snapshot", "--reuse-track-depth-observations"]}
    report = {}
    for name, flags in modes.items():
        out = (root / name).resolve()
        out.mkdir()
        cmd = command.copy()
        cmd[cmd.index("--out") + 1] = str(out)
        (out / "command.json").write_text(json.dumps(cmd + flags, indent=2))
        task = Task.init(project_name=project, task_name=f"terrasentia/depth-rows/{name}",
                         reuse_last_task_id=False, auto_connect_frameworks=False)
        try:
            task.connect({"source_task": "67690b130b404e83b894cc4a7d250258", "flags": flags})
            start = time.perf_counter()
            with (out / "process.log").open("w") as log:
                with subprocess.Popen(cmd + flags, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
                    for line in proc.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                    if proc.wait():
                        raise subprocess.CalledProcessError(proc.returncode, proc.args)
            elapsed = time.perf_counter() - start
            stats = json.loads((out / "run_stats.json").read_text())
            if stats["ba_iters"] != 4:
                raise ValueError(f"{name}: expected four BA iterations")
            if (stats["frames"], stats["frontend"]["cache_reads"], stats["tracked_depth"]["ba_calls"]) != (3598, 1799, 14408):
                raise ValueError(f"{name}: incomplete or different workload")
            if name != "baseline":
                compare(root / "baseline", out)
            elif (original / "traj_tum.txt").is_file():
                if digest(original / "traj_tum.txt") != digest(out / "traj_tum.txt"):
                    raise ValueError("Control trajectory differs from the archived GPU result")
            report[name] = dict(process_s=elapsed, loop_s=stats["wall_s"], ba_s=stats["t_ba_s"],
                                fps=stats["frames"] / stats["wall_s"], gpu=stats["gpu"],
                                peak_gb=stats["max_mem_gb"], trajectory_sha256=digest(out / "traj_tum.txt"))
            (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
            for key in ("process_s", "loop_s", "ba_s", "fps", "peak_gb"):
                task.get_logger().report_scalar("runtime", key, report[name][key], iteration=0)
            for artifact in ("run_stats.json", "traj_tum.txt", "track_depth_summary.json",
                             "track_depth_latest.npz", "command.json"):
                task.upload_artifact(artifact, artifact_object=str(out / artifact), wait_on_upload=True)
        except BaseException:
            task.mark_failed()
            raise
        finally:
            task.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archived_command", type=Path)
    parser.add_argument("patched_entrypoint", type=Path)
    parser.add_argument("new_output_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archived_command, args.patched_entrypoint, args.new_output_directory), indent=2))
