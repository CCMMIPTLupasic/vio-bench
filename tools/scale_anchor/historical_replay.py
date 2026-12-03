"""Re-score the same archived M3ED fixes across five physical sampling phases."""

import csv
from pathlib import Path

import numpy as np

from anchor_replay import Anchor, calibrate_stereo, readanchors, replay, score_matched


def score_run(name, t, m, data, archive, foundation, dense):
    rows = []
    ts, xyz = t[:, 0], t[:, 1:4]
    baseline = score_matched(m, ts, xyz, xyz)[0]

    def record(source, phase, anchors, lag=0.0, centered=False):
        corrected, gains, updates = replay(
            ts, xyz, anchors, lag=lag, center_reference=centered
        )
        _, ape = score_matched(m, ts, xyz, corrected)
        rows.append(
            {
                "run": name,
                "source": source,
                "phase_s": round(1.8 * phase, 1),
                "extra_lag_s": lag,
                "updates": len(updates),
                "gt_count": len(m),
                "APE_m": ape,
                "baseline_m": baseline,
                "last_gain": gains[-1],
            }
        )
        if name == "lk-tracker" and phase == 0 and source == "stereo_cpu_timed":
            out = t.copy()
            out[:, 1:4] = corrected
            np.savetxt(archive / "lk-corrected.tum", out, fmt="%.10f")
            np.savetxt(
                archive / "lk-scale-updates.csv",
                updates,
                delimiter=",",
                header="applied_s,start_s,end_s,own_m,anchor_m,ratio,gain",
                comments="",
            )

    record("control", 0, [])
    record("dense_stereo", 0, dense)
    for phase in range(5):
        path = data / f"physical-phases/n240-w15-phase{15 * phase}.csv"
        windows = readanchors(path)
        record("stereo", phase, windows)
        # Charge the entire CPU burst *after* observing its final image.
        with path.open() as stream:
            times = [float(r["cpu_wall_s"]) for r in csv.DictReader(stream)]
        delayed = [
            Anchor(a.start, a.end, a.metres, a.available + cost)
            for a, cost in zip(windows, times, strict=True)
        ]
        record("stereo_cpu_timed", phase, delayed)
        record("foundation", phase, foundation[phase::5], 1.8)
        record("foundation_centered", phase, foundation[phase::5], 1.8, centered=True)
        mixed_timed = calibrate_stereo(
            readanchors(data / "cost/graph-600-every1-r1.csv", charge_cpu=True),
            foundation[phase:],
            5,
            1.8,
        )
        record("mixed_centered_timed", phase, mixed_timed, centered=True)
        record("mixed", phase, calibrate_stereo(dense, foundation[phase:], 5, 1.8))
    return rows


def main():
    root = Path(__file__).resolve().parent
    data = root / "results"
    archive = data / "historical"
    foundation = readanchors(root / "foundation-archive.csv")
    dense = readanchors(data / "cost/graph-600-every1-r1.csv")
    rows = []
    reference = None
    for poses in sorted(archive.glob("*/m3ed-full/gyro_online/heading")):
        name = poses.parents[2].name
        t = np.loadtxt(poses / "traj_tum.txt")
        m = np.loadtxt(poses / "matched_position_eval.txt")
        signature = m[:, [0, 4, 5, 6]]
        if reference is None:
            reference = signature
        np.testing.assert_array_equal(reference, signature)
        rows.extend(score_run(name, t, m, data, archive, foundation, dense))
    if not rows:
        raise ValueError("No archived poses")
    with (archive / "phase-scores.csv").open("w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r["phase_s"] == 0:
            print(r["run"], r["source"], round(r["APE_m"], 4), r["updates"])


if __name__ == "__main__":
    main()
