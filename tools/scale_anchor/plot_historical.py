"""Plot measured M3ED step alternation and fixed-scale APE across update phases."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from anchor_replay import interpolate


def main():
    out = Path(__file__).resolve().parent / "results/historical"
    poses = out / "lk-tracker/m3ed-full/gyro_online/heading"
    matched = np.loadtxt(poses / "matched_position_eval.txt")
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11, 4.0), layout="constrained", width_ratios=(1.03, 1)
    )
    sources = [
        (
            "Визуальная поза в момент выдачи",
            out / "diagnostic/visual-emitted.tum",
            "#a54726",
        ),
        ("Уточнённая поза BA", out / "diagnostic/final-revised.tum", "#24617e"),
        ("Visual + gyro-heading", poses / "traj_tum.txt", "#283845"),
    ]
    summary = []
    for label, file, color in sources:
        tr = np.loadtxt(file)
        t = tr[:, 0]
        truth = interpolate(matched[:, 0], matched[:, 4:7], t)
        length = np.linalg.norm(np.diff(tr[:, 1:4], axis=0), axis=1)
        true_length = np.linalg.norm(np.diff(truth, axis=0), axis=1)
        idx = np.rint(t[:-1] / 0.12).astype(int)
        sel = (t[:-1] > 10) & (t[:-1] < 115) & (true_length > 0.4)
        for k in (0, 1):
            mask = sel & (idx % 2 == k)
            summary.append(
                (file.name, k, mask.sum(), np.median(length[mask] / true_length[mask]))
            )
        if label == "Visual + gyro-heading":
            continue
        show = (t[:-1] >= 35) & (t[:-1] <= 38)
        a.plot(
            t[:-1][show],
            length[show] / true_length[show],
            ".-",
            lw=1,
            ms=4,
            color=color,
            label=label,
        )
    a.axhline(1, lw=0.8, color="0.5", ls="--")
    a.set(
        xlabel="Время записи, с",
        ylabel="Длина шага / длина шага по GT",
        title="Длина соседних шагов, M3ED",
    )
    a.legend(frameon=False, loc="lower right", fontsize=8)
    with (out / "step-parity.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["file", "start_step_parity", "moving_steps", "median_step_ratio_to_gt"]
        )
        writer.writerows(summary)
    with (out / "endpoint-scores.csv").open() as stream:
        endpoints = [r for r in csv.DictReader(stream) if r["run"] == "lk-tracker"]
    with (out / "phase-scores.csv").open() as stream:
        donors = [r for r in csv.DictReader(stream) if r["run"] == "lk-tracker"]
    modes = [
        ("Исходный LK", [10.351381001508052]),
        (
            "Стерео 3,6 с",
            [
                float(r["APE_m"])
                for r in endpoints
                if r["schedule"].startswith("n120-period3") and r["reference"] == "raw"
            ],
        ),
        (
            "FoundationVIO 9 с¹",
            [float(r["APE_m"]) for r in donors if r["source"] == "foundation_centered"],
        ),
        (
            "Стерео 9 с¹",
            [
                float(r["APE_m"])
                for r in endpoints
                if r["schedule"].startswith("n240-w15") and r["reference"] == "centered"
            ],
        ),
        (
            "Стерео 3,6 с¹",
            [
                float(r["APE_m"])
                for r in endpoints
                if r["schedule"].startswith("n120-period3")
                and r["reference"] == "centered"
            ],
        ),
    ]
    for i, (_, values) in enumerate(modes):
        b.hlines(i, min(values), max(values), color="#7b9ba8", lw=2, zorder=1)
        b.scatter(values, np.full(len(values), i), s=22, color="#27546a", zorder=2)
    b.set_yticks(range(len(modes)), [key for key, _ in modes])
    b.invert_yaxis()
    b.set(xlabel="APE SE(3), м", title="Отдельная точка для каждой фазы")
    b.grid(axis="x", alpha=0.2)
    fig.supxlabel(
        "¹ Усреднение концов окна по трём опубликованным позам. FoundationVIO взят из архива.",
        fontsize=9,
    )
    fig.savefig(out / "scale-parity.pdf")
    fig.savefig(out / "scale-parity.png", dpi=180)


if __name__ == "__main__":
    main()
