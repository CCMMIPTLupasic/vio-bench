import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from local import predict
from scipy.spatial import cKDTree


def read(n):
    with open(n + ".csv") as f:
        return list(csv.DictReader(f))


ink = "#152f47"
grey = "#61758a"
teal = "#00786d"
red = "#bd482e"
blue = "#375fa5"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd7df",
        "xtick.color": grey,
        "ytick.color": grey,
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)
a = dict(np.load("inputs/winter_805_10.npz"))
i = np.where(a["ids"] == 57)[0][0]
s = a["short"]
dist, j = cKDTree(s[:, :2]).query(a["src"][i, :2], k=32, distance_upper_bound=60)
j = j[(dist >= 8) & (dist < 60)]
obs = s[j, 2:4] - s[j, :2]
v, p = predict(a)[1]["static_free"]
flow = np.load("inputs/winter_805_10_target.npy")[i] - a["src"][i, :2]
fig = plt.figure(figsize=(11.6, 6), facecolor="white")
fig.text(0.065, 0.92, "Два движения в одной окрестности", size=21, weight="bold")
fig.text(
    0.065,
    0.853,
    "FoMo Winter   /   Пакет 805, трек 57.  Пример с границы тени, переход 803 → 804.",
    size=12,
    color=grey,
)
ax = fig.add_axes([0.09, 0.24, 0.39, 0.49])
ax.set_axisbelow(True)
ax.grid(color="#e5eaef", lw=0.8)
ax.scatter(*obs.T, color=grey, s=26, alpha=0.72, edgecolor="white", linewidth=0.5)
for u, c in zip(v[i], [blue, teal]):
    ax.annotate("", u, (0, 0), arrowprops=dict(arrowstyle="->", lw=2, color=c))
    ax.scatter(*u, marker="o", s=160, facecolor="none", edgecolor=c, lw=2)
ax.scatter(*flow, marker="x", color=red, s=65, lw=2, zorder=6)
ax.set_xlabel("Смещение вправо, px")
ax.set_ylabel("Смещение вниз, px")
ax.invert_yaxis()
ax.set_title(
    f"Смещения {len(j)} соседних точек KLT", loc="left", size=12, weight="bold", pad=12
)
ax.annotate(
    "Вторая версия",
    xy=v[i, 1],
    xytext=(0.36, 0.91),
    textcoords="axes fraction",
    arrowprops=dict(arrowstyle="-", color=teal),
    color=teal,
)
ax.annotate(
    "По движению камеры",
    xy=v[i, 0],
    xytext=(0.12, 0.15),
    textcoords="axes fraction",
    arrowprops=dict(arrowstyle="-", color=blue),
    color=blue,
)
fig.text(
    0.085,
    0.069,
    "Красный крестик показывает смещение трека CoTracker3.",
    size=9.5,
    color=red,
)
x = 0.54
fig.text(x, 0.76, "Вес каждой версии до наблюдения точки", weight="bold", size=12)
rows = [
    r
    for r in read("memory_tracks")
    if r["packet"] == "805"
    and r["j"] == "10"
    and r["id"] == "57"
    and r["name"] == "static_free"
    and r["weight"] in ("0", "0.5")
]
for j, (r, l) in enumerate(zip(rows, ["По соседям", "По соседям и истории точки"])):
    y = 0.635 - 0.175 * j
    fig.text(x, y, l, size=11)
    ax = fig.add_axes([x, y - 0.087, 0.38, 0.06])
    val = float(r["p0"])
    ax.barh([0], [val], color=blue)
    ax.barh([0], [1 - val], left=[val], color=teal)
    ax.set_xlim(0, 1)
    ax.axis("off")
    for v0, mid in [(val, val / 2), (1 - val, (1 + val) / 2)]:
        ax.text(
            mid,
            0,
            f"{100 * v0:.0f}%",
            ha="center",
            va="center",
            color="white",
            weight="bold",
            size=11,
        )
fig.text(x, 0.255, "Ошибка выбранного вектора", size=11, color=grey)
fig.text(
    x,
    0.18,
    ("%.2f px   →   %.2f px" % tuple(float(r["error"]) for r in rows)).replace(
        ".", ","
    ),
    size=21,
    weight="bold",
)
fig.text(
    x,
    0.074,
    "Пример выбран для иллюстрации смены решения.\nЭталонной разметки движения отдельной точки нет.",
    size=9.5,
    color=grey,
)
fig.savefig("TWIG-local-motion.pdf")
fig.savefig("preview.png", dpi=105)
