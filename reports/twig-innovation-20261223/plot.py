import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from innovation import NAMES


def load(name):
    with open(name + ".csv") as stream:
        return list(csv.DictReader(stream))


ink = "#162f47"
teal = "#087568"
orange = "#bd5829"
blue = "#356c9b"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
    }
)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4))
fig.subplots_adjust(left=0.126, right=0.97, top=0.72, bottom=0.245, wspace=0.31)
fig.text(
    0.032,
    0.907,
    "TWIG   /   Надёжность трека и уточнение глубины",
    fontsize=19,
    weight="bold",
)
fig.text(
    0.032,
    0.838,
    "Шесть фрагментов M3ED. Слева — прогноз на 0,24 с вперёд. Справа — глубина в кадре рождения точки по мере накопления наблюдений.",
    fontsize=10,
)
for axis in [ax, bx]:
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=6)
ax.set_title("Риск поперечной ошибки > 2 px, %", loc="left", pad=12, weight="bold")
d = load("klt")
for k, (name, color, label, m) in enumerate(
    [
        ("agree", teal, "< 1 px", "o"),
        ("differ", orange, "≥ 1 px", "s"),
        ("missing", blue, "Нет KLT", "^"),
    ]
):
    x = [
        100
        * float(
            next(
                r["risk"]
                for r in d
                if r["age"] == "0" and r["route"] == n and r["klt"] == name
            )
        )
        for n in NAMES
    ]
    ax.scatter(
        x, np.arange(6) + (k - 1) * 0.19, s=48, color=color, label=label, marker=m
    )
ax.set_yticks(
    range(6),
    ["Tree Tunnel", "Ponds Short", "Ponds Long", "Sand", "Spot Easy", "Spot Hard"],
)
ax.set_ylim(5.5, -0.5)
ax.set_xlim(0, 80)
ax.grid(axis="x", color="#d9e3eb")
ax.legend(
    title="Расхождение CT3 и KLT сейчас",
    loc="upper left",
    bbox_to_anchor=(0, -0.153),
    ncol=3,
    frameon=False,
    borderaxespad=0,
    handlelength=1,
    alignment="left",
)
ax.axhline(3.5, color="#d9e3eb")
bx.set_title("Ошибка глубины на автомобиле, %", loc="left", pad=12, weight="bold")
b = load("depth_control")
t = load("temper")


def get(table, name, age):
    data = [
        float(r["median"])
        for r in table
        if r["route"] in NAMES[:4] and r["model"] == name and int(r["age"]) == age
    ]
    assert len(data) == 4
    return np.mean(data)


for name, c, label, style in [
    ("online", blue, "Обычный вес", "o-"),
    ("taper", teal, "Вес 1 / возраст", "s-"),
    ("reference_motion", orange, "Эталонные позы", "^--"),
]:
    ages = [0, 1, 3, 5, 7]
    v = [get(b, "birth", 0)] + [
        get(t if name == "taper" else b, name, a) for a in ages[1:]
    ]
    bx.plot(ages, v, style, color=c, lw=2, markersize=6, label=label)
    bx.text(
        7.23,
        v[-1],
        f"{v[-1]:.2f}".replace(".", ","),
        color=c,
        va="center",
        weight="bold",
    )
bx.set_xticks(ages)
bx.set_xlim(-0.3, 8.35)
bx.set_ylim(5.5, 10)
bx.grid(axis="y", color="#d9e3eb")
bx.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ",")))
bx.set_xlabel("Возраст точки, кадров", labelpad=4)
bx.legend(
    loc="upper left",
    bbox_to_anchor=(-0.05, -0.206),
    frameon=False,
    ncol=3,
    fontsize=9,
    handlelength=1.6,
    columnspacing=1.2,
)
fig.text(
    0.032,
    0.017,
    "Слева учтены точки, видимые на следующем замере. Справа показано среднее четырёх медиан для фиксированного набора из 392 треков с лидаром.",
    fontsize=9,
    color="#496077",
)
fig.savefig("preview.png", dpi=134)
fig.savefig("TWIG-innovation.pdf")
