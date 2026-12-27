import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from summary import read
import numpy as np
from matplotlib.lines import Line2D

ink = "#132943"
gray = "#53677C"
blue = "#076EAF"
teal = "#008577"
red = "#B43B21"
fig = plt.figure(figsize=(12, 7.4))
fig.text(
    0.05,
    0.935,
    "TWIG-VIO    /    M3ED                                    23.12.2026",
    color=gray,
    weight="bold",
    size=10,
)
fig.text(
    0.05,
    0.853,
    "Ближние и дальние точки помогают различить две ошибки",
    color=ink,
    size=20,
    weight="bold",
)
fig.text(
    0.05,
    0.795,
    "На Tree Tunnel внесли сдвиг стерео +0,25 px и ошибку трекинга +0,30 px вдоль параллакса.",
    color=gray,
    size=12,
)
ax = fig.add_axes([0.174, 0.245, 0.28, 0.435])
fig.text(0.05, 0.71, "Отклик оценки сдвига, px", size=14, weight="bold", color=ink)
cases = ["pos", "alongp", "both", "sp", "mimic"]
table = {r["case"]: r for r in read("paired") if r["route"] == "m3ed"}
y = np.arange(5)
ax.axvline(0, color="#aebdcc", lw=1, zorder=0)
for k, offset, c, name in [
    ("matched", -0.16, gray, "Две группы глубины"),
    ("joint", 0.16, blue, "С учётом ошибки трекинга"),
]:
    x = np.array([float(table[i][k]) for i in cases])
    ax.barh(y + offset, x, 0.26, color=c, label=name)
    for j, val in enumerate(x):
        ax.text(
            val + (0.012 if val >= 0 else -0.012),
            j + offset,
            f"{val:.2f}".replace(".", ","),
            ha="left" if val >= 0 else "right",
            va="center",
            color=c,
            size=9,
        )
ax.set_yticks(
    y,
    [
        "Только стерео",
        "Только трекинг",
        "Обе ошибки",
        "Масштаб +3%",
        "Имитирующий\nсдвиг трека¹",
    ],
)
ax.set_xlim(-0.36, 0.36)
ax.set_ylim(4.5, -0.5)
ax.set_xticks([])
ax.legend(
    loc="upper left",
    bbox_to_anchor=(-0.36, -0.03),
    frameon=False,
    fontsize=10,
    labelcolor=ink,
)
right = fig.add_axes([0.645, 0.245, 0.268, 0.435])
fig.text(
    0.54, 0.71, "Ошибка положения на записях, м", size=14, weight="bold", color=ink
)
for j, r in enumerate(read("comparison")[:5]):
    x0, x1, x2 = [float(r[m + "_ape"]) for m in ("ref", "pool", "joint")]
    right.plot([x0, x1], [j, j], lw=3, color="#83c8c0", zorder=1)
    right.scatter(x2, j, marker="x", s=56, color=red, zorder=3)
    right.scatter(x1, j, color=teal, s=80, zorder=4)
    right.scatter(x0, j, marker="|", s=150, color=ink, lw=2, zorder=5)
    right.text(
        12.45,
        j,
        f"{x1:.2f}".replace(".", ","),
        va="center",
        color=teal,
        weight="bold",
        fontsize=10,
    )
right.set_yticks(y, ["Tree Tunnel", "Ponds Short", "Ponds Long", "Sand", "UCity"])
right.set_xlim(0, 12.25)
right.set_ylim(4.5, -0.5)
right.set_xticks([0, 3, 6, 9, 12])
right.grid(axis="x", lw=0.6, color="#d9e3ec", zorder=-2)
right.set_axisbelow(True)
for a in [ax, right]:
    a.spines[:].set_visible(False)
    a.tick_params(length=0, pad=7, labelsize=10, colors=ink)
handles = [
    Line2D([], [], ls="", marker=m, ms=9, color=c, label=name)
    for m, c, name in [
        ("|", ink, "Без поправки"),
        ("x", red, "Прямая"),
        ("o", teal, "С проверкой IMU"),
    ]
]
fig.legend(
    handles=handles,
    ncol=3,
    loc="center",
    bbox_to_anchor=(0.748, 0.147),
    frameon=False,
    fontsize=10,
    labelcolor=ink,
    columnspacing=0.8,
    handletextpad=0.3,
)
fig.text(
    0.05,
    0.063,
    "¹ В этом тесте ошибка трекинга меняется с глубиной и параллаксом так же, как при сдвиге стерео.",
    color=gray,
    size=10,
)
fig.text(
    0.05,
    0.029,
    "Слева показана медиана изменений за 19 окон по 6 с. Справа — APE RMSE после SE(3) на полных записях.",
    color=gray,
    size=10,
)
fig.savefig("TWIG-near-far.pdf")
fig.savefig("preview.png", dpi=105)
