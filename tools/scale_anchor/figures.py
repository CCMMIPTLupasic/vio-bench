"""Render scale error and full-route fixed-scale trajectory APE from saved measurements."""

import argparse
import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def draw(root, out):
    data = read(root / "graph-grid-windows.csv")
    policies = read(root / "cross-replay.csv")
    names = [
        ("sparse_joint", "Стерео, фиксированная поправка", "#bb6653"),
        ("sparse_shrink", "Стерео, уточнение по изображениям", "#067471"),
        ("foundation_archive", "FoundationVIO, архив", "#6250a4"),
    ]
    fig, (ax, ap) = plt.subplots(
        2, 1, figsize=(11, 7.5), height_ratios=[1.4, 1.0], layout="constrained"
    )
    for key, name, color in names:
        sel = [r for r in data if r["method"] == key]
        x = np.array([float(r["b"]) for r in sel])
        e = np.array(
            [
                100 * (float(r["est"]) / float(r["gt"]) - 1)
                if float(r["gt"]) > 1 and r["valid"] == "True"
                else np.nan
                for r in sel
            ]
        )
        ax.plot(x, e, marker=".", markersize=5, linewidth=1.25, color=color, label=name)
    ax.axhline(0, color="#303030", linewidth=0.8)
    ax.axvline(60, color="0.5", ls="--", lw=1)
    ax.set(
        xlabel="Конец окна, с",
        ylabel="Ошибка длины, %",
        title="M3ED Tree Tunnel · перемещение за 1,8 с",
    )
    ax.legend(loc="best", frameon=False, ncol=1, fontsize=9)
    ax.grid(axis="y", alpha=0.22)
    settings = [
        ("stereo", "Стерео с заданным интервалом", "#067471"),
        ("foundation_archive", "FoundationVIO из архива", "#6250a4"),
        (
            "stereo+foundation_archive",
            "Стерео каждые 1,8 с + редкий FoundationVIO",
            "#ae672a",
        ),
    ]
    for i, (key, label, c) in enumerate(settings):
        xs = []
        ys = []
        down = []
        up = []
        for stride in (1, 3, 5, 10):
            lag = 0 if key == "stereo" else 1.8
            values = [
                float(r["APE_m"])
                for r in policies
                if r["source"] == key
                and int(r["stride"]) == stride
                and float(r["heavy_lag_s"]) == lag
            ]
            mid = np.median(values)
            xs.append(stride * 1.8 + (i - 1) * 0.13)
            ys.append(mid)
            down.append(mid - min(values))
            up.append(max(values) - mid)
        ap.errorbar(
            xs, ys, yerr=[down, up], marker="o", lw=1.5, capsize=3, color=c, label=label
        )
    control = float(next(r["APE_m"] for r in policies if r["source"] == "control"))
    ap.axhline(
        control,
        ls="--",
        lw=1,
        color="0.35",
        label=f"Контроль GFTT + PnP + gyro-heading, {control:.2f} м",
    )
    ap.set(
        xlabel="Интервал между вызовами редкого источника, с",
        ylabel="APE SE(3), м",
        title="Перенос только масштаба · 1191 метка GT",
    )
    ap.set_xticks([1.8, 5.4, 9, 18], ["1,8", "5,4", "9", "18"])
    ap.yaxis.set_major_locator(MaxNLocator(6))
    ap.grid(axis="y", alpha=0.22)
    ap.legend(loc="best", frameon=False, fontsize=9)
    fig.savefig(out.with_suffix(".png"), dpi=180)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    draw(a.results, a.out)
