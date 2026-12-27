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

keys = ["m3ed", "summer", "winter", "rosario", "park", "garden"]
names = [
    "M3ED\nTree Tunnel",
    "FoMo\nлето",
    "FoMo\nзима",
    "Rosario\n03",
    "ROVER\nPark",
    "ROVER\nGarden",
]
runs = {(r["ds"], r["mode"]): r for r in read_csv("scores.csv")}


def values(k, mode="main"):
    return np.array([float(runs[n, mode][k]) for n in keys])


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
        "Точность траектории",
        "На Tree Tunnel APE снизилась на 21 %",
        "Одна настройка для шести записей. Сравнение на CPU с теми же треками, глубиной, показаниями IMU и калибровкой.",
    )
    legend(["Balanced Horizon", "Balanced Tilt"], [navy, teal], 0.775)
    for h in range(6):
        x = 0.067 + 0.303 * (h % 3)
        y = 0.523 - 0.221 * (h // 3)
        ax = s.fig.add_axes([x, y, 0.247, 0.111])
        old, new = values("base_ape")[h], values("ape")[h]
        txt(x, y + 0.164, names[h].replace("\n", " "), 12, navy, True)
        gain = values("gain_pct")[h]
        txt(
            x + 0.244,
            y + 0.164,
            "≈ 0 %" if abs(gain) < 0.05 else "−" + fmt(gain, 1) + " %",
            12,
            teal,
            True,
            "right",
        )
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
        "На зимнем и летнем FoMo разница меньше 5 мм. На Rosario обе версии округляются до 0,577 м.\nНа Garden ошибка смещения от старта до финиша снизилась с 0,55 до 0,36 м.",
        11.3,
        muted,
    )
    end(
        "01-ape",
        "Каждая пара начинается с нуля и имеет свою шкалу. Использованы знакомые маршруты. Новый прогон нейросетей на GPU не выполнялся.",
    )


def tree():
    page(
        2,
        "M3ED  /  Tree Tunnel",
        "Меньше отклонение поперёк движения",
        "Слева показана ошибка позиции после одного совмещения за всю запись. Справа разложена ошибка смещения за 10 с.",
    )
    legend(["Balanced Horizon", "Balanced Tilt"], [navy, teal], 0.775)
    a = load("m3ed", "main")
    ax = s.fig.add_axes([0.075, 0.375, 0.448, 0.285])
    for k, c in [("horizon", navy), ("tilt", teal)]:
        p = np.load("m3ed-main-balanced-" + k + ".npz")["p"]
        t, e, _ = delta(a, p)
        ax.plot(t, np.linalg.norm(e, axis=1), color=c, lw=1.25)
    ax.set_xlim(0, 120)
    ax.set_xticks(np.arange(0, 121, 20))
    ax.set_ylim(bottom=0)
    grid(ax)
    ax.set_title("Ошибка позиции, м", loc="left", size=13, pad=12)
    ax.set_xlabel("Время, с")
    ax = s.fig.add_axes([0.605, 0.375, 0.32, 0.285])
    for j, (k, c) in enumerate([("base_", navy), ("", teal)]):
        vals = [values(k + m + "10")[0] for m in ["across", "along"]]
        x = np.arange(2) + (j - 0.5) * 0.37
        ax.bar(x, vals, width=0.34, color=c)
        for u, v in zip(x, vals):
            ax.text(u, v + 0.06, fmt(v, 2), ha="center", color=c, weight="bold")
    ax.set_xticks([0, 1], ["Поперёк", "Вдоль"])
    ax.set_ylim(0, 2.0)
    grid(ax)
    ax.set_title("Ошибка смещения, м", loc="left", size=13, pad=12)
    txt(0.074, 0.262, "11 из 12 интервалов с меньшей ошибкой", 13, teal, True)
    txt(
        0.074,
        0.206,
        "На последних метрах важно смещение от старта.\nЕго ошибка снизилась с 3,96 до 3,24 м.",
        11.5,
    )
    txt(0.565, 0.262, "Длина шага почти не изменилась", 13, navy, True)
    txt(
        0.565,
        0.206,
        "Средняя ошибка расстояния за 2 с осталась\nна уровне 42 см у обеих версий.",
        11.5,
    )
    end(
        "02-tree",
        "Слева интервалы по 10 с. Справа RMS для смещений больше 0,5 м. Поперечная составляющая включает отклонение по высоте.",
    )


def method():
    page(
        3,
        "Оценка наклона",
        "Как совмещаем два источника поворота",
        "Гироскоп даёт изменение ориентации между кадрами. Сравниваем его с поворотом, полученным после оптимизации.",
    )
    h = np.load("m3ed-main-balanced-tilt.npz")["h"]
    k = np.load("park-main-balanced-tilt.npz")["h"]
    ax = s.fig.add_axes([0.084, 0.378, 0.42, 0.308])
    for a, c, name in [(h, teal, "Tree Tunnel"), (k, navy, "Park")]:
        ax.plot(a[:, 0] - a[0, 0], a[:, 1], label=name, color=c, lw=1.8)
    ax.set_xlim(0, 117)
    ax.set_ylim(0, 16)
    ax.set_xlabel("Время, с")
    grid(ax)
    ax.legend(
        ncol=2, frameon=False, loc="center", bbox_to_anchor=(0.51, 0.64), fontsize=10
    )
    ax.set_title("Время затухания поправки, с", loc="left", size=13, pad=10)
    for y, label, lines in [
        (
            0.721,
            "1    Уточняем только наклон",
            "Берём часть расхождения, которая меняет\nкрен и тангаж. Для курса остаётся прежняя\nоценка по камере и гироскопу.",
        ),
        (
            0.535,
            "2    Учитываем скорость",
            "При быстром движении система уже меньше\nдоверяет вертикали по акселерометру. Тогда\nдольше сохраняем поправку гироскопа.",
        ),
        (
            0.348,
            "3    Поворачиваем каждый шаг",
            "Сохраняем длину шага. Затем применяем\nобычную коррекцию по акселерометру\nи публикуем текущую позу.",
        ),
    ]:
        txt(0.558, y, label, 12.5, navy, True)
        txt(0.558, y - 0.048, lines, 11.1)
    txt(
        0.081,
        0.255,
        "При постоянном окне 15 с APE на Park росла\nдо 0,47 м. При переменном времени затухания\nона составила 0,29 м.",
        11.5,
    )
    end(
        "03-model",
        "Показаны первые 117 с. Время затухания задаёт вес предыдущей поправки. За один такой интервал остаётся около 37 % её величины.",
    )


def control():
    page(
        4,
        "Проверка устойчивости",
        "Что меняется при другом числе точек",
        "Повторяем оценку на другом сохранённом прогоне тех же маршрутов. Сравниваем модели при одинаковом числе точек.",
    )
    ax = s.fig.add_axes([0.08, 0.393, 0.85, 0.29])
    x = np.arange(6)
    for j, (k, c) in enumerate([("main", teal), ("wide", blue)]):
        v = values("gain_pct", k)
        ps = x + (j - 0.5) * 0.37
        ax.bar(ps, v, width=0.34, color=c)
        for u, w in zip(ps, v):
            ax.text(
                u,
                max(w, 0) + 0.73,
                fmt(w, 1) if abs(w) > 0.05 else "≈0",
                ha="center",
                color=c,
                weight="bold",
            )
    ax.set_xticks(x, names)
    ax.set_ylim(-1.3, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    grid(ax)
    ax.set_ylabel("Снижение APE, %")
    legend(["100 точек", "121 точка"], [teal, blue], 0.779)
    txt(0.072, 0.264, "Tree Tunnel и Park", 13, teal, True)
    txt(
        0.072,
        0.212,
        "На обоих маршрутах эффект сохраняется.\nДля Tree Tunnel при 121 точке APE снизилась\nс 1,933 до 1,562 м.",
        11.2,
    )
    txt(0.536, 0.264, "Garden", 13, navy, True)
    txt(
        0.536,
        0.212,
        "При 121 точке ошибка выросла на 0,8 мм.\nВыигрыш в основной конфигурации зависит\nот выбранных треков.",
        11.2,
    )
    end(
        "04-check",
        "Расчёт повторён для 24 траекторий. Эти поездки использовались при разработке. Переносимость на другие маршруты ещё предстоит проверить.",
    )


if __name__ == "__main__":
    with PdfPages("twig-balanced-tilt.pdf") as pdf:
        s.pdf = pdf
        primary()
        tree()
        method()
        control()
