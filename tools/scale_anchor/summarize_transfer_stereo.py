"""Summarize measured windows and verify the archived baselines on their common GT."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from anchor_replay import Anchor, replay
from score_transfer_stereo import POSES, assess

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/stereo-transfer"
EXPECTED = {
    "park": (0.3866980165, 822),
    "garden": (0.6625036578, 1040),
    "rosario": (2.6863372319, 980),
    "terrasentia-ct3": (11.8514939633, 1773),
    "terrasentia-lk": (3.4879662994, 644),
}


def fit_constant(name, tr):
    xyz = tr[:, 1:4]
    return minimize_scalar(
        lambda scale: assess(name, tr, xyz[0] + scale * (xyz - xyz[0]))[1],
        bounds=(0.5, 2.0),
        method="bounded",
    )


def main():
    rows, oracle = [], []
    for name, (expected, count) in EXPECTED.items():
        tr = np.loadtxt(POSES / name / "traj_tum.txt")
        t, xyz = tr[:, 0], tr[:, 1:4]
        baseline, _, n = assess(name, tr, xyz)
        assert abs(baseline - expected) < 1e-5 and count == n
        best = fit_constant(name, tr)
        oracle.append([name, n, baseline, best.x, best.fun])
        dataset = "terra" if name.startswith("terrasentia") else name
        for path in sorted(OUT.glob(f"{dataset}-*phase*.csv")):
            with path.open() as stream:
                windows = list(csv.DictReader(stream))
            anchors = [
                Anchor(
                    float(r["start_s"]),
                    float(r["end_s"]),
                    float(r["metric_chord_m"]),
                    float(r["available_s"]) + float(r["cpu_wall_s"]),
                )
                for r in windows
                if r["metric_chord_m"]
            ]
            in_span = sum(a.start >= t[1] and a.end <= t[-2] for a in anchors)
            for threshold in (1.0, 0.35):
                corrected, _, updates = replay(
                    t, xyz, anchors, center_reference=True, min_chord_m=threshold
                )
                _, ape, _ = assess(name, tr, corrected)
                if not updates:
                    np.testing.assert_allclose(corrected, xyz, atol=1e-10, rtol=0.0)
                rows.append(
                    [
                        name,
                        path.stem,
                        threshold,
                        len(windows),
                        len(anchors),
                        in_span,
                        len(updates),
                        n,
                        baseline,
                        ape,
                        100 * (ape / baseline - 1),
                        np.median([u[5] for u in updates]) if updates else "",
                        sum(float(r["cpu_wall_s"]) for r in windows),
                    ]
                )
    for path, header, body in [
        (
            "summary.csv",
            [
                "trajectory",
                "schedule",
                "min_chord_m",
                "windows_scheduled",
                "geometry_valid",
                "geometry_valid_in_pose_span",
                "updates",
                "common_GT",
                "baseline_m",
                "APE_m",
                "change_percent",
                "median_accepted_scale_ratio",
                "donor_cpu_elapsed_s",
            ],
            rows,
        ),
        (
            "constant-scale-diagnostic.csv",
            [
                "trajectory",
                "common_GT",
                "baseline_m",
                "GT_fitted_constant_scale",
                "APE_m_with_GT_fitted_scale",
            ],
            oracle,
        ),
    ]:
        with (OUT / path).open("w") as stream:
            w = csv.writer(stream)
            w.writerow(header)
            w.writerows(body)
    print("verified archived baselines", len(oracle), "measured comparisons", len(rows))


if __name__ == "__main__":
    main()
