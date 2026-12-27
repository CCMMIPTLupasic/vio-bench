from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import style as s
from style import (
    fmt,
    txt,
    page,
    end,
    read_csv,
    grid,
    teal,
    blue,
    navy,
    gold,
    muted,
    red,
)
from score import delta, load

keys = ["rosario", "winter", "m3ed", "summer", "park", "garden"]
names = [
    "Rosario\n03",
    "FoMo\nзима",
    "M3ED\nTree Tunnel",
    "FoMo\nлето",
    "ROVER\nPark",
    "ROVER\nGarden",
]
runs = {(r["ds"], r["mode"], r["variant"]): r for r in read_csv("scores.csv")}


def values(k, variant="combined", mode="main"):
    return np.array([float(runs[n, mode, variant][k]) for n in keys])


def legend(labels, colors, y):
    s.fig.legend(
        [Line2D([0], [0], lw=6, color=c) for c in colors],
        labels,
        ncol=len(labels),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, y),
        fontsize=11.2,
        handlelength=1.5,
    )


def primary():
    page(
        1,
        "Потоковая одометрия",
        "Наибольший выигрыш получен на Rosario 03",
        "Единая настройка для шести записей. Расчёт на CPU с сохранёнными треками, глубиной и IMU, по 100 точек за выбор.",
    )
    legend(["Balanced Tilt", "Balanced Turn"], [navy, teal], 0.775)
    for h in range(6):
        x = 0.067 + 0.303 * (h % 3)
        y = 0.523 - 0.221 * (h // 3)
        ax = s.fig.add_axes([x, y, 0.247, 0.111])
        old, new = values("ape", "base")[h], values("ape")[h]
        txt(x, y + 0.164, names[h].replace("\n", " "), 12, navy, True)
        gain = values("gain")[h]
        txt(x + 0.244, y + 0.164, "−" + fmt(gain, 1) + " %", 12, teal, True, "right")
        ax.set_xlim(0, 1.35 * old)
        for t, val, c in [(1, old, navy), (0, new, teal)]:
            ax.barh(t, val, color=c, height=0.68)
            ax.text(
                val + 0.036 * old,
                t,
                fmt(val),
                color=c,
                weight="bold",
                size=11,
                va="center",
            )
        ax.axis("off")
    txt(
        0.066,
        0.230,
        "APE, м   /   Среднеквадратичная ошибка положения после совмещения поворотом и переносом.",
        11.6,
        navy,
        True,
    )
    txt(
        0.066,
        0.177,
        "На Rosario сработала поправка курса. На остальных записях менялись только веса точек при оценке шага.\nНа Park и Garden разница около миллиметра.",
        11.3,
        muted,
    )
    end(
        "01-ape",
        "Каждая пара начинается с нуля и имеет свою шкалу. Параметры выбраны на этих же записях. Повторный запуск трекера на GPU не выполнялся.",
    )


def turn():
    page(
        2,
        "Rosario 03",
        "Поправка курса сработала до большого поворота",
        "Сравниваем, на какой угол повернулись камера и гироскоп за один и тот же интервал движения.",
    )
    legend(["Balanced Tilt", "Balanced Turn"], [navy, teal], 0.78)
    a = load("rosario", "main")
    ax = s.fig.add_axes([0.077, 0.38, 0.48, 0.30])
    for key, c in [("base", navy), ("combined", teal)]:
        z = np.load("rosario-main-" + key + ".npz")
        t, e, _ = delta(a, z["p"])
        ax.plot(t, np.linalg.norm(e, axis=1), color=c, lw=1.5)
    ax.axvline(62.301, lw=1.2, color=gold, ls="--")
    ax.text(65, 1.69, "Начало коррекции", fontsize=10, color=gold)
    ax.set_xlim(0, 201)
    ax.set_xticks(np.arange(0, 201, 40))
    ax.set_ylim(bottom=0)
    grid(ax)
    ax.set_title("Ошибка положения, м", loc="left", size=13, pad=12)
    ax.set_xlabel("Время, с")
    txt(0.605, 0.704, "Как принимается решение", 13, navy, True)
    txt(
        0.605,
        0.642,
        "При повороте вокруг оси Y камеры\nграф даёт примерно на 5 % больший\nугол, чем гироскоп. По оси X такого\nже расхождения нет.",
        11.6,
    )
    txt(
        0.605,
        0.474,
        "После двух согласованных оценок\nувеличиваем только следующие\nприращения курса. Оценка нуля\nгироскопа остаётся прежней.",
        11.6,
    )
    txt(0.075, 0.260, "Проверка с фиксированным коэффициентом", 13, teal, True)
    txt(
        0.075,
        0.202,
        "На 100-й секунде зафиксировали множитель 1,050. С ним APE за маршрут составила 0,182 м.\nПри продолжении обновлений получилось 0,184 м. Источник расхождения датчиков пока не установлен.",
        11.5,
    )
    end(
        "02-rosario",
        "Для оценки обоих вариантов применено одно совмещение на весь маршрут для каждой траектории. Данные эталона используются только при оценке.",
    )


def ray():
    page(
        3,
        "Оценка длины шага",
        "У периферийных точек меньше вес",
        "При расчёте масштаба учитываем, насколько далеко луч к точке отклоняется от оптической оси в обоих кадрах.",
    )
    ax = s.fig.add_axes([0.082, 0.39, 0.353, 0.295])
    angle = np.linspace(0, 65, 161)
    ax.plot(angle, np.cos(np.radians(angle)) ** 2, color=blue, lw=2.6)
    ax.plot([45, 45, 0], [0, 0.5, 0.5], color=gold, lw=1.2, ls="--")
    ax.scatter([45], [0.5], s=45, color=gold, zorder=3)
    ax.set_title("Вес относительно центра", loc="left", size=12.5, pad=11)
    ax.set_xticks([0, 15, 30, 45, 60])
    ax.set_xlim(0, 65)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Угол луча, °")
    grid(ax)
    ax = s.fig.add_axes([0.538, 0.39, 0.38, 0.295])
    x = np.arange(2)
    g = read_csv("weights.csv")
    for j, (k, c, title) in enumerate(
        [("base", navy, "Tilt"), ("angle", teal, "Мягкий"), ("angle4", gold, "Сильный")]
    ):
        v = [
            next(float(r["ape"]) for r in g if r["ds"] == n and r["variant"] == k)
            for n in ["winter", "summer"]
        ]
        for pos, val in zip(x + 0.29 * (j - 1), v):
            ax.bar(pos, val, width=0.274, color=c)
            ax.text(
                pos,
                val + 0.024,
                fmt(val, 3),
                fontsize=9.5,
                ha="center",
                color=c,
                weight="bold",
            )
    ax.set_title("FoMo   /   APE, м", loc="left", size=12.5, pad=11)
    ax.set_xticks(x, ["Зима", "Лето"])
    ax.set_ylim(0, 1.0)
    grid(ax)
    legend(
        ["Без поправки", "Мягкое снижение", "Сильное снижение"],
        [navy, teal, gold],
        0.784,
    )
    txt(0.075, 0.252, "Пример для равных углов в двух кадрах", 12, blue, True)
    txt(
        0.075,
        0.199,
        "При 45° вес точки вдвое меньше, чем в центре.\nСуммарный вес наблюдений сохраняется.",
        10.8,
    )
    txt(0.535, 0.252, "Почему выбрано мягкое снижение", 12, navy, True)
    txt(
        0.535,
        0.199,
        "Более сильная поправка помогает зимой,\nно летом APE растёт с 0,265 до 0,323 м.",
        10.8,
    )
    end(
        "03-rays",
        "Новые веса применяются при расчёте начального масштаба и совместной оптимизации шага. Калибровка камер не менялась.",
    )


def sensitivity():
    page(
        4,
        "Проверка устойчивости",
        "На что влияет выбор треков",
        "Повторяем расчёт на сохранённых результатах трекера с 121 точкой вместо 100. Маршруты те же.",
    )
    legend(["100 точек", "121 точка"], [teal, blue], 0.775)
    for j, (selection, title) in enumerate(
        [([0], "Rosario 03"), (list(range(1, 6)), "Остальные записи")]
    ):
        ax = s.fig.add_axes(
            [0.08 if not j else 0.38, 0.40, 0.209 if not j else 0.545, 0.28]
        )
        x = np.arange(len(selection))
        for k, (mode, c) in enumerate([("main", teal), ("wide", blue)]):
            v = values("gain", mode=mode)[selection]
            for pos, val in zip(x + (k - 0.5) * 0.37, v):
                ax.bar(pos, val, color=c, width=0.34)
                ax.text(
                    pos,
                    val + (2 if not j else (0.22 if val >= 0 else -0.28)),
                    fmt(val, 1),
                    ha="center",
                    va="bottom" if val >= 0 else "top",
                    weight="bold",
                    color=c,
                    fontsize=10,
                )
        ax.set_ylim((-4, 8) if j else (0, 82))
        ax.set_title(title + "   /   снижение APE, %", size=11, loc="left", pad=10)
        ax.set_xticks(x, [names[k] for k in selection])
        grid(ax)
    txt(0.07, 0.258, "Ограничение проверки курса", 12.4, navy, True)
    txt(
        0.07,
        0.207,
        "Поправка включилась только на Rosario. Нужен\nдругой маршрут с поворотами, чтобы проверить,\nкогда ей можно доверять.",
        10.9,
    )
    txt(0.528, 0.258, "Летний FoMo", 12.4, navy, True)
    txt(
        0.528,
        0.207,
        "При 121 точке APE выросла на 6,9 мм. При 100\nточках APE ниже, но ошибка смещения от старта\nдо финиша выросла с 0,64 до 0,70 м.",
        10.9,
    )
    end(
        "04-check",
        "Шкалы двух графиков различаются. Отрицательное значение означает рост ошибки. Данные независимого маршрута в эту проверку не входят.",
    )


if __name__ == "__main__":
    with PdfPages("twig-balanced-turn.pdf") as pdf:
        s.pdf = pdf
        primary()
        turn()
        ray()
        sensitivity()
