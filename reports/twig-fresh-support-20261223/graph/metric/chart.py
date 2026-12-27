import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
    }
)
ink = "#142E48"
slate = "#4A6378"
green = "#00796E"
red = "#BC482E"
blue = "#306FB1"
fig = plt.figure(figsize=(13, 9))


def text(x, y, t, z=12, color=ink, bold=False):
    fig.text(
        x,
        y,
        t,
        size=z,
        va="top",
        color=color,
        weight="bold" if bold else "normal",
        linespacing=1.38,
    )


def read(n):
    with open(n + ".csv") as stream:
        return list(csv.DictReader(stream))


text(0.055, 0.949, "TWIG    /    M3ED     •     23 ДЕКАБРЯ 2026", 10, green, True)
text(0.055, 0.895, "Где стерео помогает восстановить масштаб", 23, ink, True)
text(
    0.055,
    0.828,
    "Короткий граф KLT  /  Изменение APE на одном и том же наборе поз. Положительные значения означают улучшение.",
    12,
    slate,
)
data = [r for r in read("audit") if float(r["threshold"]) == 4]
ax = fig.add_axes([0.245, 0.505, 0.67, 0.26])
ax.axvline(0, color="#879FB3", lw=1)
ax.grid(axis="x", color="#DEEAEB", lw=0.6)
ax.set_axisbelow(True)
for k, (group, name) in enumerate(
    [
        ("car", "Авто, 24 отрезка"),
        ("new", "Авто, 8 новых"),
        ("spot", "Spot, 10 отрезков"),
    ]
):
    vals = np.array(
        [
            float(r["ape_gain"])
            for r in data
            if (
                "new"
                if r["series"].startswith("new")
                else "spot"
                if r["route"].startswith("spot")
                else "car"
            )
            == group
        ]
    )
    med = np.median(vals)
    y = 2 - k
    ax.scatter(
        vals,
        y + np.linspace(-0.19, 0.19, len(vals)),
        s=39,
        color=np.where(vals > 0, green, red),
        alpha=0.75,
        linewidths=0,
    )
    ax.scatter([med], [y], c=ink, marker="D", edgecolor="white", s=82, zorder=3)
    text(0.055, 0.741 - k * 0.26 / 3, name, 12, ink, True)
    text(
        0.055,
        0.713 - k * 0.26 / 3,
        ("Медиана %+.1f%%" % med).replace(".", ","),
        11,
        slate,
    )
ax.set(xlim=(-55, 105), ylim=(-0.5, 2.5), yticks=[], xticks=np.arange(-50, 101, 25))
ax.tick_params(length=0, colors=slate)
text(0.055, 0.43, "Tree Tunnel   /   восемь отрезков", 15, ink, True)
text(0.055, 0.386, "Показана ошибка в метрах до и после поправки.", 11, slate)
ax = fig.add_axes([0.09, 0.135, 0.38, 0.20])
r = [v for v in data if v["route"] == "m3ed"]
r.sort(
    key=lambda v: [
        "new1",
        "new2",
        "test",
        "fresh2",
        "first",
        "confirm",
        "second",
        "fresh",
    ].index(v["series"])
)
for k, item in enumerate(r):
    a, b = [float(item[x]) for x in ["base", "after"]]
    ax.plot([k, k], [a, b], color="#BCCCD5", lw=2)
    ax.scatter(k, a, s=35, c=blue)
    ax.scatter(k, b, s=35, c=green)
ax.set(
    xticks=range(8),
    xticklabels=[0, 104, 206, 330, 454, 578, 702, 826],
    ylim=(0, 1.67),
    yticks=[0, 0.5, 1, 1.5],
)
ax.tick_params(length=0, colors=slate)
ax.grid(axis="y", color="#DDE4E7", lw=0.6)
ax.set_axisbelow(True)
text(0.09, 0.084, "Кадр старта", 10, slate)
text(0.245, 0.084, "●  Исходная", 10, blue)
text(0.36, 0.084, "●  После", 10, green)
text(0.525, 0.43, "Tree Tunnel   /   полный TWIG", 15, ink, True)
text(0.525, 0.385, "993 позы, исходная поправка +1,5 px уже включена.", 11, slate)
for i, (k, v, color) in enumerate(
    [
        ("Исходная траектория", "1,286 м", ink),
        ("Лучший масштаб по эталону", "1,259 м", green),
        ("Поправка по восьми окнам", "18,889 м", red),
    ]
):
    text(0.525, 0.333 - i * 0.051, k, 12)
    text(0.846, 0.333 - i * 0.051, v, 12, color, True)
text(
    0.525,
    0.163,
    "На полном маршруте оптимальный множитель равен\n0,999. Модель дала 1,071. Перенос поправки на выход\nTWIG ухудшил траекторию.",
    11,
    slate,
)
fig.savefig("TWIG-scale.pdf")
fig.savefig("preview.png", dpi=70)
