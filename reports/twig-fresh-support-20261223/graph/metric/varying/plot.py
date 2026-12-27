import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, csv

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


def chart(rect):
    ax = fig.add_axes(rect)
    ax.tick_params(length=0, colors=slate, labelsize=9)
    ax.grid(axis="y", color="#DDE4E7", lw=0.6)
    ax.set_axisbelow(True)
    ax.set(xlim=(0, 120), xticks=np.arange(0, 121, 20))
    return ax


with open("profile.csv") as f:
    rows = list(csv.DictReader(f))


def values(k):
    return np.array([float(r[k]) for r in rows])


t = values("elapsed")
text(
    0.055,
    0.949,
    "TWIG    /    M3ED TREE TUNNEL      •      993 ПОЗЫ      •      840,14 М",
    10,
    green,
    True,
)
text(0.055, 0.899, "Масштаб меняется медленно вдоль маршрута", 23, ink, True)
text(
    0.055,
    0.84,
    "Локальная поправка по стерео снизила APE на 9,55%. Общая длина пути осталась прежней.",
    13,
    slate,
)
text(0.055, 0.765, "Изменение длины шага, %", 13, ink, True)
ax = chart([0.087, 0.545, 0.535, 0.166])
ax.axhline(0, color=slate, lw=0.8)
ax.plot(t[:-1], 100 * (values("correct")[:-1] - 1), color=green, lw=2.2)
ax.fill_between(t[:-1], 100 * (values("correct")[:-1] - 1), color=green, alpha=0.09)
text(0.055, 0.475, "Ошибка положения, м", 13, ink, True)
text(0.337, 0.475, "●   До", 11, blue, True)
text(0.423, 0.475, "●   После", 11, green, True)
ax = chart([0.087, 0.223, 0.535, 0.192])
for key, c in [("raw", blue), ("after", green)]:
    ax.plot(t, values(key), color=c, lw=1.1)
ax.set_ylim(bottom=0)
ax.set_xlabel("Время от начала маршрута, с", color=slate)
text(0.665, 0.765, "APE после совмещения SE(3)", 13, ink, True)
for i, (k, v, color) in enumerate(
    [
        ("Исходный TWIG", "1,286 м", ink),
        ("Поправка по трекам", "1,164 м", green),
        ("Линейный тренд¹", "1,177 м", ink),
        ("Окна по 10 с²", "1,287 м", ink),
        ("По эталону³", "1,090 м", slate),
    ]
):
    text(0.665, 0.70 - i * 0.053, k, 11)
    text(0.873, 0.70 - i * 0.053, v, 11, color, True)
text(0.665, 0.405, "Что даёт выигрыш", 13, ink, True)
text(
    0.665,
    0.357,
    "Начальные шаги стали чуть длиннее,\nконечные — короче. После удаления\nлинейного тренда корреляция оценки\nмасштаба с эталонной по 12 окнам\nпадает с 0,49 до 0,06.",
    11,
    slate,
)
text(
    0.055,
    0.116,
    "¹ Прямая, подогнанная к оценкам треков.     ² Длина сохраняется отдельно в каждом отрезке.     ³ Подгонка 12 коэффициентов по GT.",
    9.5,
    slate,
)
text(
    0.055,
    0.079,
    "В таблице использованы ближайшие по времени позы. График ошибки построен с интерполяцией эталона на время камеры.",
    9.5,
    slate,
)
fig.savefig("TWIG-local-scale.pdf")
fig.savefig("preview.png", dpi=80)
