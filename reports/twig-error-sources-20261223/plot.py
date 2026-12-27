import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink = "#172F47"
red = "#BC482E"
teal = "#00776D"
gray = "#516C80"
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


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.6))
fig.subplots_adjust(left=0.16, right=0.97, top=0.75, bottom=0.22, wspace=0.75)
fig.text(0.04, 0.91, "Какие ошибки трека можно различить", size=19, weight="bold")
fig.text(
    0.04,
    0.84,
    "Tree Tunnel   /   Оценка по трём переходам KLT. В обоих опытах большее значение лучше.",
    size=11,
)
ax, bx = axes
r = read("injected")
for i, amp in enumerate(["1.0", "0.25"]):
    values = [
        np.mean(
            [
                float(d["balanced"]) * 100
                for d in r
                if d["pattern"] == "path"
                and d["subset"] == "all"
                and d["shift"] == amp
                and d["method"] == m
            ]
        )
        for m in ["geom", "stereo", "anchor", "both"]
    ]
    bars = ax.barh(
        np.arange(4) + 0.17 * (2 * i - 1),
        values,
        height=0.31,
        color=[teal, gray][i],
        label=["1 px", "0,25 px"][i],
    )
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
ax.set_yticks(range(4), ["Геометрия", "+ стерео", "+ прямой поиск", "+ оба сигнала"])
ax.set_xlim(40, 100)
ax.invert_yaxis()
ax.axvline(50, linestyle=":", color=ink)
ax.set_title("Внесённая ошибка", loc="left", weight="bold", pad=11)
ax.set_xlabel("Верно определена причина, %")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
f = read("forecast")
for i, n in enumerate(["straight", "bend"]):
    v = [
        next(float(d["auc"]) for d in f if d["method"] == m and d["clip"] == n)
        for m in ["norm", "perp", "stereo", "both", "neighbor"]
    ]
    bars = bx.barh(
        np.arange(5) + 0.17 * (2 * i - 1),
        v,
        height=0.31,
        color=[teal, gray][i],
        label=["Прямая", "Поворот"][i],
    )
    bx.bar_label(bars, fmt="%.3f", padding=2, fontsize=9)
bx.set_yticks(
    range(5),
    ["Вся невязка", "Поперечная", "Модель со стерео", "С обоими сигналами", "Соседи"],
)
bx.set_xlim(0.46, 1.02)
bx.invert_yaxis()
bx.set_title("Реальные треки", loc="left", weight="bold", pad=11)
bx.axvline(0.5, linestyle=":", color=ink)
bx.set_xlabel("AUC прогноза поперечной ошибки > 2 px на шаге 5")
bx.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.text(
    0.04,
    0.024,
    "Слева ошибка начальной диспаратности и постепенный дрейф дают одинаковую конечную невязку. Справа учтены дожившие треки.",
    color=gray,
    fontsize=9,
)
fig.savefig("preview.png", dpi=125)
fig.savefig("TWIG-error-sources.pdf")
