"""Rebuild the TWIG note from measured runs, verified clocks and frozen controls."""

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import style as s
from style import fmt, txt, page, end, read_csv, grid, teal, blue, navy, gold, muted

keys = ["m3ed", "summer", "winter", "rosario", "park", "garden"]
names = [
    "M3ED\nTree Tunnel",
    "FoMo\nлето",
    "FoMo\nзима",
    "Rosario\n03",
    "ROVER\nPark",
    "ROVER\nGarden",
]


def table(file):
    return {r["ds"]: r for r in read_csv(file)}


g = table("comparison.csv")
r = table("paired_cpu.csv")
windows = table("local.csv")
diag = {(v["ds"], v["variant"]): v for v in read_csv("diagnostics.csv")}
errs = np.load("errors.npz")


def numbers(k, db=g):
    return np.array([float(db[n][k]) for n in keys])


def legend(labels, colors, y):
    handles = [Line2D([0], [0], lw=6, color=c) for c in colors]
    s.fig.legend(
        handles,
        labels,
        ncol=len(labels),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, y),
        fontsize=11.2,
        handlelength=1.5,
    )


def plot_ape():
    page(
        1,
        "Потоковая одометрия",
        "Где удалось снизить ошибку траектории",
        "Сравнение с TWIG Balanced при прежней калибровке. Для каждой записи заново рассчитаны глубина и треки.",
    )
    legend(["Balanced", "Balanced Horizon"], [navy, teal], 0.775)
    for h in range(6):
        x = 0.067 + 0.303 * (h % 3)
        y = 0.523 - 0.221 * (h // 3)
        ax = s.fig.add_axes([x, y, 0.247, 0.111])
        old, new = numbers("base")[h], numbers("APE")[h]
        txt(x, y + 0.164, names[h].replace("\n", " "), 12, navy, True)
        txt(
            x + 0.244,
            y + 0.164,
            "−" + fmt(numbers("gain_pct")[h], 1) + " %",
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
        "На Park и Garden APE снизилась всего на 3 и 5 мм. На Garden ошибка смещения от старта до финиша\nвыросла с 0,47 до 0,55 м. На Park эта ошибка изменилась меньше чем на 4 мм.",
        11.3,
        muted,
    )
    end(
        "01-ape",
        "У каждой пары своя шкала от нуля. Параметры выбраны на этих же шести записях. Переносимость на другие маршруты ещё не проверена.",
    )


def change():
    page(
        2,
        "Два изменения",
        "Что дало выигрыш на разных маршрутах",
        "По отдельности включаем каждую поправку на одних и тех же сохранённых позах графа и измерениях IMU.",
    )
    legend(
        ["Только длина шага", "Только вертикаль", "Обе поправки"],
        [blue, gold, teal],
        0.782,
    )
    ax = s.fig.add_axes([0.09, 0.403, 0.84, 0.285])
    x = np.arange(6)
    for j, (k, c) in enumerate(
        [("horizon", blue), ("reference", gold), ("combined", teal)]
    ):
        h = 100 * (1.0 - numbers(k, r) / numbers("base", r))
        ps = x + (j - 1) * 0.26
        ax.bar(ps, h, width=0.235, color=c)
        for p, v in zip(ps, h):
            label = fmt(v, 1) if abs(v) >= 0.05 else "≈0"
            ax.text(
                p,
                max(v, 0.0) + 0.47,
                label,
                ha="center",
                color=c,
                weight="bold",
                size=9.8,
            )
    ax.set_xticks(x, names)
    ax.set_ylabel("Снижение APE, %")
    ax.set_ylim(-0.5, 18.3)
    ax.set_yticks([0, 5, 10, 15])
    grid(ax)
    for x, label, desc, c in [
        (
            0.063,
            "Tree Tunnel  ·  длина шага",
            "Граф уточняет позу с отставанием в 14 кадров.\nПо последней секунде уточнённых поз оцениваем,\nнасколько изменить длину переноса от этой опоры\nдо текущей позиции.",
            blue,
        ),
        (
            0.537,
            "Летний FoMo  ·  вертикаль",
            "За ориентир берём взвешенное среднее вертикалей.\nЧерез 15 с вес новой оценки падает до 37 %.\nТак поздний дрейф меньше смещает ориентир.\nТекущий наклон оцениваем за последние 5 с.",
            gold,
        ),
    ]:
        txt(x, 0.276, label, 12.7, c, True)
        txt(x, 0.227, desc, 10.65, navy)
    end(
        "02-controls",
        "Проценты рассчитаны по повторному расчёту на CPU. Поправки применяются при выдаче позы. Глубина, веса треков и граф прежние.",
    )


def lag_page():
    page(
        3,
        "Проверка механизма",
        "Как меняется оценка после уточнения графа",
        "Tree Tunnel. Для одного и того же кадра сравниваем выданную сразу позицию с той, которую позже уточнил граф.",
    )
    legend(["Balanced", "Balanced Horizon"], [navy, teal], 0.775)
    ax = s.fig.add_axes([0.09, 0.397, 0.833, 0.265])
    for key, c in [("balanced", navy), ("horizon", teal)]:
        t, delta = np.loadtxt("tree-" + key + ".csv", delimiter=",").T
        ax.plot(t, delta, lw=1.15, color=c)
    ax.set_xlim(0, 120)
    ax.set_xticks(np.arange(0, 121, 20))
    ax.set_xlabel("Время, с")
    ax.set_ylim(bottom=0)
    ax.set_title(
        "Расстояние между двумя оценками позиции, м", loc="left", size=12.4, pad=11
    )
    grid(ax)
    txt(0.076, 0.29, "Медиана снизилась с 1,00 до 0,20 м", 13.5, teal, True)
    txt(
        0.076,
        0.232,
        "Это расхождение двух оценок одного метода.\nПо нему видно, насколько точно удалось\nпредсказать будущую поправку графа.",
        11.4,
    )
    txt(0.548, 0.29, "Проверка по эталону", 13.5, navy, True)
    txt(
        0.548,
        0.232,
        "На тех же 490 опорных кадрах APE текущей\nпозиции снизилась с 2,10 до 1,99 м. Для поз\nпосле уточнения она осталась около 1,94 м.",
        11.4,
    )
    end(
        "03-lag",
        "Повторный расчёт на CPU. Поздние оценки используются только для анализа. При движении система публикует позу сразу после расчёта.",
    )


def trajectory():
    page(
        4,
        "Ошибка во времени",
        "На Tree Tunnel эффект зависит от участка",
        "Обе траектории совмещены с эталоном один раз за весь маршрут. Внутри интервалов совмещение не повторяем.",
    )
    legend(["Balanced", "Balanced Horizon"], [navy, teal], 0.774)
    for j, n in enumerate(keys[:2]):
        ax = s.fig.add_axes([0.081 + 0.457 * j, 0.383, 0.394, 0.282])
        for key, c in [("base", navy), ("singleHorizon", teal)]:
            t, e = errs[n + "_" + key].T
            ax.plot(t, e, color=c, lw=1.2)
        ax.set_xlabel("Время, с")
        ax.set_xlim(0, 120)
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_ylim(bottom=0)
        ax.set_title(
            names[j].replace("\n", " ") + "  ·  ошибка, м",
            loc="left",
            size=12.4,
            pad=11,
        )
        grid(ax)
        amount = windows[n]
        txt(
            0.081 + 0.457 * j,
            0.266,
            amount["better"]
            + " из "
            + amount["windows"]
            + " интервалов с меньшей ошибкой",
            12.4,
            teal,
            True,
        )
    txt(
        0.081,
        0.208,
        "На участке 60–89 с ошибка выросла с 1,51 до 1,55 м.\nЗа последние 30 с она снизилась с 2,82 до 2,63 м.",
        11,
    )
    txt(
        0.538,
        0.208,
        "Ошибка смещения от старта до финиша\nснизилась с 0,88 до 0,69 м.",
        11,
    )
    end(
        "04-time",
        "Интервалы по 10 с с покрытием от 9 с. Для оценки участка берём корень из среднего квадрата ошибки. Время от первой сопоставленной позы.",
    )


def costs():
    page(
        5,
        "Короткие перемещения",
        "Точность на коротких отрезках",
        "Сравниваем расстояние между двумя позициями с эталонным расстоянием. Усредняем модуль разности по всем парам.",
    )
    legend(
        ["Balanced", "Balanced Horizon", "Horizon со сглаживанием за 1 с"],
        [navy, teal, blue],
        0.771,
    )
    for j, n in enumerate(keys[:2]):
        ax = s.fig.add_axes([0.09 + 0.453 * j, 0.398, 0.374, 0.27])
        vals = [
            100 * float(diag[n, k]["length_2s_mae"])
            for k in ("balanced", "combined", "smooth1")
        ]
        for p, (v, c) in enumerate(zip(vals, [navy, teal, blue])):
            ax.bar(p, v, color=c, width=0.70)
            ax.text(
                p, v + max(vals) * 0.045, fmt(v, 2), ha="center", color=c, weight="bold"
            )
        ax.set_xticks([])
        ax.set_ylim(0, 1.23 * max(vals))
        ax.set_title(
            names[j].replace("\n", " ") + "  ·  ошибка за 2 с, см",
            loc="left",
            size=12.5,
            pad=11,
        )
        grid(ax)
    txt(0.071, 0.328, "Как меняется APE при сглаживании", 13, navy, True)
    txt(
        0.071,
        0.273,
        "На Tree Tunnel APE остаётся на уровне 1,977 м, а ошибка коротких перемещений возвращается к исходной.\nНа летнем FoMo APE растёт с 0,266 до 0,267 м. Ошибка за 2 с остаётся на 4,74 мм выше исходной.",
        11.5,
    )
    txt(0.071, 0.164, "В основной замер с трекером сглаживание не входит.", 11.5, muted)
    end(
        "05-local",
        "Контроль на CPU с сохранёнными входами. Сглаживается только множитель длины шага. Фактический интервал пары от 2 до 2,3 с.",
    )


def speed():
    page(
        6,
        "Условия проверки",
        "Скорость на RTX 5060 Ti",
        "Частоту подготовленного потока сравниваем со скоростью обработки стереопар и IMU без ожидания между кадрами.",
    )
    ax = s.fig.add_axes([0.088, 0.407, 0.848, 0.272])
    s.grouped(
        ax,
        names,
        [
            ("Вход, Гц", navy, numbers("required_hz")),
            ("Обработка, кадр/с", teal, numbers("fps")),
        ],
        "",
        digits=2,
    )
    total = int(numbers("frames").sum())
    count = int(numbers("poses").sum())
    txt(
        0.065,
        0.282,
        f"{total:,} кадров  ·  {count:,} поз".replace(",", " "),
        13,
        teal,
        True,
    )
    txt(
        0.065,
        0.228,
        "На Tree Tunnel взят каждый третий кадр. Первые 34 кадра ушли на инициализацию. После неё обе версии\nвыдали позы на одних и тех же кадрах. На FoMo взяты два фрагмента длительностью около двух минут.",
        11.4,
    )
    txt(
        0.065,
        0.145,
        "Полные 25 Гц M3ED и задержка на бортовом компьютере робота в эту проверку не входят.",
        11.1,
        muted,
    )
    end(
        "06-rate",
        "Число входных кадров делим на время работы потока без загрузки моделей. SuperPoint, CoTracker3 и StereoSGBM работают во время прогона.",
    )


if __name__ == "__main__":
    assert set(keys) == set(g) == set(windows)
    with PdfPages("twig-balanced-horizon.pdf") as pdf:
        s.pdf = pdf
        plot_ape()
        change()
        lag_page()
        trajectory()
        costs()
        speed()
