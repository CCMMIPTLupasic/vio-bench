import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from summary import read
from matplotlib.lines import Line2D

rows = {(r["route"], r["model"]): r for r in read("metrics")}
routes = ["m3ed", "klt-m3ed", "klt-ponds", "klt-long", "klt-sand", "klt-city"]
labels = [
    "Tree Tunnel",
    "Tree Tunnel · KLT",
    "Ponds Short",
    "Ponds Long",
    "Sand",
    "UCity",
]


def val(n, m, k):
    return float(rows[n, m][k])


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


ink = "#132943"
gray = "#53677C"
blue = "#076EAF"
teal = "#008577"
red = "#B43B21"
fig = plt.figure(figsize=(12, 7.2))
fig.text(
    0.05,
    0.93,
    "TWIG-VIO    /    M3ED                                      23.12.2026",
    color=gray,
    weight="bold",
    size=10,
)
fig.text(
    0.05,
    0.85,
    "Насколько результат зависит от начала окна IMU?",
    color=ink,
    size=22,
    weight="bold",
)
fig.text(
    0.05,
    0.792,
    "Для каждой записи меняется только начало первого окна в 6 с. Оценка охватывает весь маршрут.",
    color=gray,
    size=12,
)
for i, (k, title, col) in enumerate(
    [
        ("ape", "Ошибка положения, м", blue),
        ("scale_rms", "Ошибка масштаба за 10 с, %", teal),
    ]
):
    left = 0.16 + 0.442 * i
    ax = fig.add_axes([left, 0.24, 0.26, 0.43])
    fig.text(left, 0.718, title, weight="bold", size=13, color=ink)
    fig.text(left + 0.272, 0.68, "Было    Медиана", color=gray, size=9)
    for j, n in enumerate(routes):
        x = np.array(
            [
                val(n, m, k)
                for m in [
                    "live",
                    "live_phase5",
                    "live_phase10",
                    "live_phase15",
                    "live_phase20",
                ]
            ]
        )
        median = np.median(x)
        ref = val(n, "ref", k)
        if j % 2 == 0:
            ax.axhspan(j - 0.5, j + 0.5, color="#F3F6F9", zorder=-3)
        ax.plot([x.min(), x.max()], [j] * 2, color=col, lw=2, alpha=0.55)
        ax.scatter(x, [j] * len(x), color=col, s=20, zorder=3)
        ax.scatter(median, j, color=col, s=90, edgecolor="white", linewidth=1, zorder=4)
        ax.scatter(ref, j, color=ink, s=115, marker="|", linewidth=2, zorder=5)
        for t, v, c in [
            (1.168, ref, gray),
            (1.389, median, red if median > ref else col),
        ]:
            ax.text(
                t,
                j,
                (f"{v:.3f}".replace(".", ",") if n=="klt-m3ed" and i else fmt(v)),
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                color=c,
                weight="bold" if t > 1.2 else "normal",
                size=11,
            )
    ax.set_ylim(len(routes) - 0.5, -0.5)
    ax.set_xlim(0, 12.5 if i == 0 else 17)
    ax.set_xticks(np.arange(0, 13, 3) if not i else np.arange(0, 17, 4))
    ax.set_yticks(range(len(routes)), labels if not i else [""] * 6)
    ax.grid(axis="x", color="#D7E1E9", lw=0.65, zorder=-2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, labelsize=10, colors=ink)
fig.legend(
    handles=[
        Line2D(
            [],
            [],
            marker="|",
            markersize=13,
            mew=2,
            ls="",
            color=ink,
            label="Без общей поправки",
        ),
        Line2D([], [], marker="o", ms=4, color=gray, label="Пять стартов через 1,2 с"),
        Line2D([], [], marker="o", ms=9, ls="", color=gray, label="Медиана"),
        Line2D(
            [], [], marker="s", ms=7, ls="", color=red, label="Медиана хуже исходной"
        ),
    ],
    loc="center",
    bbox_to_anchor=(0.5, 0.135),
    frameon=False,
    ncol=4,
    fontsize=10,
    labelcolor=ink,
)
fig.text(
    0.05,
    0.047,
    "APE RMSE после SE(3). Масштаб по длине перемещений свыше 5 м. Две первые строки относятся к одной поездке.",
    size=10,
    color=gray,
)
fig.savefig("TWIG-imu-shift.pdf")
fig.savefig("preview.png", dpi=105)
