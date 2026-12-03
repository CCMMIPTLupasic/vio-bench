"""Score measured stereo windows against each sequence's archived position reference."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from anchor_replay import Anchor, interpolate, replay, rigid_rmse
from terra_transfer_score import score as score_terra
from transfer_stereo import timestamps

ROOT = Path(__file__).resolve().parent
POSES = ROOT / "results/other-lk"
ARMS = {
    "park": [0.07057006986554, 0.1742628514738404, -0.40500919218331277],
    "garden": [0.07057006986554, 0.1742628514738404, -0.40500919218331277],
    "rosario": [0.5219154005394766, 0.01451421133306469, -0.2859836755324583],
}


def assess(name, tr, out):
    ts, xyz = tr[:, 0], tr[:, 1:4]
    if name.startswith("terrasentia"):
        return score_terra(name, ts, xyz, out)
    path = POSES / name
    m = np.loadtxt(
        path
        / ("common_gt_aligned.txt" if name == "park" else "matched_position_eval.txt")
    )
    times = m[:, 0]
    arm = Slerp(ts, Rotation.from_quat(tr[:, 4:8]))(times).apply(ARMS[name])
    original_marker = interpolate(ts, xyz, times) + arm
    baseline = rigid_rmse(original_marker, m[:, 4:7])
    if (
        rigid_rmse(original_marker, m[:, 1:4]) >= 0.0001
        or abs(baseline - rigid_rmse(m[:, 1:4], m[:, 4:7])) >= 0.00001
    ):
        raise ValueError(f"{name}: archived marker association mismatch")
    return baseline, rigid_rmse(interpolate(ts, out, times) + arm, m[:, 4:7]), len(m)


def physical(name, tr, path, min_chord):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    valid = [r for r in rows if r["metric_chord_m"]]
    anchors = [
        Anchor(
            float(r["start_s"]),
            float(r["end_s"]),
            float(r["metric_chord_m"]),
            float(r["available_s"]) + float(r["cpu_wall_s"]),
        )
        for r in valid
    ]
    corrected, _, updates = replay(
        tr[:, 0], tr[:, 1:4], anchors, center_reference=True, min_chord_m=min_chord
    )
    before, after, n = assess(name, tr, corrected)
    return [
        name,
        path.stem,
        min_chord,
        len(rows),
        len(valid),
        len(updates),
        n,
        before,
        after,
    ]


def gate_certificate(name, grid):
    tr = np.loadtxt(POSES / name / "traj_tum.txt")
    ns = timestamps(grid)
    ts = ns.astype(float) * 1e-9
    vt, xyz = tr[:, 0], tr[:, 1:4]
    w = (np.diff(vt)[:-1] / (vt[2:] - vt[:-2]))[:, None]
    ref = 0.5 * (xyz[1:-1] + xyz[:-2] + w * (xyz[2:] - xyz[:-2]))
    sec = (ns - ns[0]) * 1e-9
    # Cover all graph-frame starts, including end rounding when a nominal start
    # lies between frames. A scheduled end can shift by half a frame for each
    # boundary. Test every end within this entire timestamp envelope.
    step = np.max(np.diff(sec))
    best = 0.0
    count = 0
    for i, t0 in enumerate(ts):
        if not vt[1] <= t0 <= vt[-2]:
            continue
        lo = np.searchsorted(sec, sec[i] + 1.8 - step - 1e-6)
        hi = np.searchsorted(sec, sec[i] + 1.8 + step + 1e-6, side="right")
        t1 = ts[lo:hi]
        t1 = t1[t1 <= vt[-2]]
        if len(t1):
            chords = np.linalg.norm(
                interpolate(vt[1:-1], ref, t1) - interpolate(vt[1:-1], ref, [t0]),
                axis=1,
            )
            best = max(best, chords.max())
            count += len(chords)
    return name, count, step, best, assess(name, tr, xyz)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    arg = parser.parse_args()
    tr = np.loadtxt(POSES / arg.name / "traj_tum.txt")
    with arg.out.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sequence",
                "profile",
                "min_chord_m",
                "scheduled",
                "measured",
                "updates",
                "gt_count",
                "baseline_m",
                "APE_m",
            ]
        )
        for path in arg.files:
            for threshold in (1.0, 0.35):
                writer.writerow(physical(arg.name, tr, path, threshold))


if __name__ == "__main__":
    main()
