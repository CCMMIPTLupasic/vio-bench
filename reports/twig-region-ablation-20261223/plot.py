import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink = "#172F47"
red = "#BE4828"
teal = "#00776D"
gray = "#4F697E"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#c6cfd1",
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
with open("blend_summary.csv") as f:
    rows = [
        r for r in csv.DictReader(f) if r["prior"] == "density" and r["init"] == "best"
    ]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
fig.subplots_adjust(
    left=0.085, right=0.96, top=0.79, bottom=0.17, hspace=0.48, wspace=0.25
)
fig.text(0.04, 0.93, "Что даёт соседство треков", fontsize=20, weight="bold")
fig.text(
    0.04,
    0.872,
    "Средняя абсолютная ошибка длины шага, мм. Во всех вариантах сохранены веса точек по плотности.",
    fontsize=10,
)
for ax, key, title in zip(
    axes.ravel(),
    ["winter", "summer", "m3ed", "shadow_joint"],
    [
        "FoMo Winter",
        "FoMo Summer",
        "Tree Tunnel",
        "Зимняя тень · 12 шагов KLT + CoTracker3",
    ],
):
    v = np.array([float(r[key]) for r in rows])
    x = np.arange(len(v))
    ax.set_title(title, loc="left", fontsize=12, weight="bold")
    ax.plot(x, v, color=teal, marker="o", ms=6, lw=2)
    ax.set_xticks(x, ["0%", "25%", "50%", "75%", "100%"])
    ax.margins(x=0.12, y=0.30)
    ax.grid(axis="y", alpha=0.2)
    for i in [0, 3, 4]:
        ax.annotate(
            f"{v[i]:.2f}".replace(".", ","),
            (i, v[i]),
            xytext=(-16 if key == "summer" and i == 3 else 0, 9),
            textcoords="offset points",
            ha="center",
            color=teal,
            weight="bold",
        )
    if key == "summer":
        ax.annotate(
            "75 ошибок свыше 5 см",
            (0.05, 0.70),
            xycoords="axes fraction",
            color=red,
            weight="bold",
        )
        ax.scatter(4, v[4], color=red, zorder=4)
fig.text(
    0.5,
    0.071,
    "Доля локальных наблюдений в смеси каждой области",
    ha="center",
    weight="bold",
)
fig.text(
    0.5,
    0.023,
    "0% — одна смесь по всему кадру. При 100% каждая область опирается только на своих соседей.",
    ha="center",
    color=gray,
)
fig.savefig("preview.png", dpi=125)
fig.savefig("TWIG-regions.pdf")
