import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read(f):
    with open(f + ".csv") as fp:
        return list(csv.DictReader(fp))


def pick(rows, **filters):
    r = [v for v in rows if all(v[k] == str(x) for k, x in filters.items())]
    assert len(r) == 1
    return r[0]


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
fig = plt.figure(figsize=(12, 8), facecolor="white")
fig.text(
    0.065, 0.94, "Когда дрейф трека выглядит как ошибка глубины", size=21, weight="bold"
)
fig.text(
    0.065,
    0.891,
    "M3ED   /   Четыре автомобильные записи   •   4 перехода за 0,48 с",
    color=grey,
    size=12,
)
fig.text(0.065, 0.815, "Различимость двух внесённых ошибок", weight="bold", size=13)
fig.text(
    0.065,
    0.776,
    "ROC AUC на 24 фрагментах. Случайный выбор даёт 0,5.",
    size=10,
    color=grey,
)
a = fig.add_axes([0.21, 0.49, 0.248, 0.251])
data = read("identification")
for j, (delta, color) in enumerate([(0.5, blue), (1.0, teal)]):
    keys = ["shape", "plane", "short", "repeat", "common"]
    vals = [
        float(
            pick(
                data,
                set="car",
                age=4,
                group="matched",
                method=m,
                drift="exact",
                delta=delta,
            )["auc"]
        )
        for m in keys
    ]
    y = np.arange(5) + 0.165 * (2 * j - 1)
    a.hlines(y, 0.5, vals, lw=3, color=color)
    a.scatter(vals, y, s=21, color=color)
    for k, v in zip(y, vals):
        a.text(
            v + 0.017,
            k,
            ("%.2f" % v).replace(".", ","),
            va="center",
            fontsize=8.5,
            color=color,
        )
a.set_yticks(
    range(5),
    [
        "История точки",
        "Стерео соседей",
        "Движение соседей",
        "Повторное стерео",
        "Повтор со смещением",
    ],
)
a.set(xlim=(0.5, 1.08), xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1])
a.invert_yaxis()
a.grid(axis="x", color="#e5eaef", lw=0.8)
a.set_axisbelow(True)
fig.legend(
    handles=[
        Line2D([], [], color=c, lw=3, label=m)
        for c, m in [(blue, "±0,5 px"), (teal, "±1 px")]
    ],
    ncol=2,
    loc="center",
    bbox_to_anchor=(0.32, 0.42),
    frameon=False,
)
fig.text(0.52, 0.815, "Реальная ошибка глубины по лидару", weight="bold", size=13)
fig.text(
    0.52,
    0.776,
    "Те же 425 точек для всех способов, по фрагменту на запись.",
    size=10,
    color=grey,
)
b = fig.add_axes([0.666, 0.49, 0.266, 0.251])
data = read("depth")
rows = [pick(data, group="car", age=4, method=m) for m in ["stereo", "own", "median"]]
risk = pick(read("risk"), group="car", start=2, end=4, method="aggregate", pct=20)
v1 = [float(v["median"]) * 100 for v in rows] + [float(risk["after"]) * 100]
v2 = [float(v["p90"]) * 100 for v in rows] + [float(risk["p90"]) * 100]
for j, (values, color) in enumerate([(v1, teal), (v2, red)]):
    bars = b.barh(np.arange(4) + 0.17 * (2 * j - 1), values, height=0.31, color=color)
    b.bar_label(
        bars,
        labels=[("%.1f" % v).replace(".", ",") + "%" for v in values],
        padding=4,
        fontsize=9,
    )
b.set_yticks(
    range(4), ["Исходное стерео", "Триангуляция", "Медиана стерео", "С проверкой риска"]
)
b.set(xlim=(0, 40), xticks=[0, 10, 20, 30])
b.invert_yaxis()
b.set_axisbelow(True)
b.grid(axis="x", color="#e5eaef", lw=0.8)
fig.legend(
    handles=[
        Line2D([], [], color=c, lw=5, label=m)
        for c, m in [(teal, "Медиана"), (red, "90-й процентиль")]
    ],
    ncol=2,
    loc="center",
    bbox_to_anchor=(0.78, 0.42),
    frameon=False,
)
fig.text(
    0.065,
    0.33,
    "Можно ли заранее выявить крупные ошибки триангуляции?",
    weight="bold",
    size=14,
)
fig.text(
    0.065,
    0.285,
    "На втором переходе сравнили триангуляцию и стерео. На четвёртом сверили глубину с лидаром.",
    fontsize=11,
    color=grey,
)
for x, val, txt in [
    (0.065, "74 из 425", "треков отмечены заранее"),
    (0.395, "44 из 67", "ошибок глубины > 20% выявлены"),
    (0.735, "30 из 74", "предупреждений ложные"),
]:
    fig.text(x, 0.19, val, size=20, color=teal, weight="bold")
    fig.text(x, 0.147, txt, size=10)
fig.text(
    0.065,
    0.057,
    "При расхождении глубин более чем в 1,2 раза вместо триангуляции берётся медиана доступных диспаратностей.",
    size=10,
    color=grey,
)
fig.savefig("TWIG-baselines.pdf")
fig.savefig("preview.png", dpi=105)
