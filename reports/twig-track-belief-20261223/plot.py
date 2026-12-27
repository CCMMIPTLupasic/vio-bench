import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from labels import POLYGONS
from matplotlib.lines import Line2D


def read(n):
    with open(n + ".csv") as f:
        return list(csv.DictReader(f))


ink = "#172c42"
grey = "#61758a"
teal = "#00786d"
red = "#bd482e"
blue = "#3760aa"
gold = "#be8b2f"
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
fig = plt.figure(figsize=(12, 8.35), facecolor="white")
fig.text(
    0.06, 0.938, "Можно ли доверять треку на следующем кадре?", size=21, weight="bold"
)
fig.text(
    0.06,
    0.894,
    "FoMo Winter   /   Пакет 805, переход 803 → 804. Пунктиром показан ручной контур тени.",
    color=grey,
    size=12,
)
tracks = [r for r in read("tracks") if r["packet"] == "805"]


def field(key):
    return np.array([float(r[key]) for r in tracks])


for j, (key, title) in enumerate(
    [("conf", "Уверенность CoTracker3"), ("area", "Согласие с движением камеры")]
):
    a = fig.add_axes([0.06 + 0.47 * j, 0.51, 0.41, 0.32])
    a.set_title(title, loc="left", size=13, weight="bold", pad=10)
    a.set(
        xlim=(0, 640),
        ylim=(400, 0),
        aspect="equal",
        facecolor="#f4f6f7",
        xticks=[],
        yticks=[],
    )
    poly = np.array(POLYGONS[805])
    a.fill(*poly.T, color="#e2e7eb")
    a.plot(*poly.T, "--", lw=1.15, color=grey)
    for s, c in enumerate([red, gold, teal]):
        mask = np.where(field(key) >= 0.8, 2, np.where(field(key) <= 0.2, 0, 1)) == s
        a.scatter(
            field("x")[mask],
            field("y")[mask],
            s=22,
            facecolor=c,
            edgecolor="white",
            linewidth=0.45,
        )
    for spine in a.spines.values():
        spine.set_visible(False)
fig.legend(
    handles=[
        Line2D([], [], color=c, marker="o", ls="", label=m)
        for c, m in [(red, "До 0,2"), (gold, "Между 0,2 и 0,8"), (teal, "От 0,8")]
    ],
    ncol=3,
    loc="center",
    bbox_to_anchor=(0.50, 0.483),
    frameon=False,
)
fig.text(
    0.06,
    0.420,
    "Tree Tunnel   /   Сколько выбранных основных треков сохранились с ошибкой до 2 px",
    size=13,
    weight="bold",
)
data = read("transfer")
for j, (age, top) in enumerate([(3, 589), (5, 574)]):
    b = fig.add_axes([0.18 + j * 0.46, 0.136, 0.285, 0.202])
    methods = ["location", "residual", "own", "local"]
    rows = [
        next(
            r
            for r in data
            if r["bridge"] == "True"
            and r["clip"] == "both"
            and int(r["age"]) == age
            and r["model"] == m
        )
        for m in methods
    ]
    assert all(int(r["topN"]) == top for r in rows)
    x = [int(r["topgood"]) for r in rows]
    bars = b.barh(range(4), x, color=[grey, grey, blue, teal], height=0.62)
    b.set_yticks(
        range(4), ["Положение", "Ошибка в пикселях", "Признаки трека", "Трек и соседи"]
    )
    b.tick_params(axis="y", labelsize=9, length=0)
    b.set(xlim=(0, top), xticks=[0, 100, 200, 300, 400, 500])
    b.invert_yaxis()
    b.set_title(
        f"Через {age} перехода   /   из {top}"
        if age == 3
        else f"Через 5 переходов   /   из {top}",
        loc="left",
        fontsize=11,
        pad=11,
    )
    b.bar_label(bars, labels=[str(v) for v in x], padding=4, size=10)
    b.set_axisbelow(True)
    b.grid(axis="x", color="#dfe6eb", lw=0.8)
fig.text(
    0.06,
    0.05,
    "На каждом кадре отбирали около четверти треков. Модель обучали на другом фрагменте той же поездки.",
    color=grey,
    fontsize=10.5,
)
fig.savefig("TWIG-belief.pdf")
fig.savefig("preview.png", dpi=105)
