from pathlib import Path
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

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
base = Path(__file__).parent
ink = "#172F47"
dark = "#526476"
green = "#007E71"
red = "#BE4E35"
blue = "#306FB1"
rows = list(csv.DictReader((base / "metrics.csv").open()))


def values(group, key, field="ape"):
    return np.array(
        [float(r[field]) for r in rows if r["mode"] == key and r["platform"] == group]
    )


def gain(group, new, old, field="ape"):
    return 100 * (1 - values(group, new, field) / values(group, old, field))


def label(x, y, t, size=12, color=ink, bold=False, ha="left"):
    fig.text(
        x,
        y,
        t,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=ha,
        va="top",
        linespacing=1.45,
    )


def page(i, h, sub):
    global fig
    fig = plt.figure(figsize=(13, 8), facecolor="white")
    label(0.055, 0.949, "TWIG    /    M3ED     •     23 ДЕКАБРЯ 2026", 10, green, True)
    label(0.95, 0.949, "ГРАФ ТРЕКОВ      %02d / 02" % i, 10, dark, True, "right")
    label(0.055, 0.89, h, 23, ink, True)
    label(0.055, 0.822, sub, 12, dark)
    label(
        0.055,
        0.054,
        "34 фрагмента  •  6 записей  •  SuperPoint + KLT  •  поворот зафиксирован по гироскопу  •  до 84 поз на фрагмент",
        10,
        dark,
    )


def pct(v):
    return f"{v:+.2f}%".replace(".", ",").replace("-", "−")


def plot(bounds, group, keys, lim, ticks):
    ax = fig.add_axes(bounds)
    ax.axvline(0, color="#9BAAB5", lw=1)
    for i, (new, old, field) in enumerate(keys):
        d = gain(group, new, old, field)
        med = np.median(d)
        y = len(keys) - i - 1
        ax.scatter(
            d,
            y + np.linspace(-0.19, 0.19, len(d)),
            c=np.where(d > 0, green, red),
            s=23,
            alpha=0.72,
            linewidths=0,
        )
        ax.scatter(
            [med],
            [y],
            s=64,
            marker="D",
            c=ink,
            edgecolor="white",
            linewidth=1,
            zorder=3,
        )
        ax.text(
            1.05,
            y,
            pct(med),
            transform=ax.get_yaxis_transform(),
            color=ink,
            weight="bold",
            va="center",
            fontsize=12,
        )
        ax.text(
            1.29,
            y,
            f"{sum(d > 0)}/{len(d)}",
            transform=ax.get_yaxis_transform(),
            color=dark,
            va="center",
            fontsize=11,
        )
    ax.set(yticks=[], xticks=ticks, xlim=lim, ylim=(-0.5, len(keys) - 0.5))
    ax.tick_params(length=0, colors=dark)
    ax.grid(axis="x", color="#DDE4E7", lw=0.6)
    ax.set_axisbelow(True)


def head(y):
    label(0.055, y, "ВАРИАНТ", 10, dark, True)
    label(0.382, y, "СНИЖЕНИЕ ОШИБКИ, %   •   КАЖДАЯ ТОЧКА — ФРАГМЕНТ", 9, dark, True)
    label(0.79, y, "МЕДИАНА", 10, dark, True)
    label(0.89, y, "ЛУЧШЕ", 10, dark, True)


with PdfPages(base / "TWIG-fresh.pdf") as pdf:
    page(
        1,
        "Свежие соседи помогают выбрать вес наблюдения",
        "Автомобиль  /  База для всех строк — длинный граф с повторным стерео. Измеряем APE после совмещения SE(3).",
    )
    head(0.748)
    ks = [
        "frame_repeat",
        "local_repeat",
        "carry",
        "weight_repeat",
        "same_birth",
        "same_weight",
    ]
    plot(
        [0.38, 0.29, 0.39, 0.41],
        "car",
        [(k, "long_repeat", "ape") for k in ks],
        (-14, 7),
        [-12, -9, -6, -3, 0, 3, 6],
    )
    for i, t in enumerate(
        [
            "Поправка по всему кадру",
            "Поправка по свежим соседям",
            "Накопление свежих поправок",
            "Вес по свежим соседям",
            "Поправка по ровесникам трека",
            "Ровесники + вес по свежим",
        ]
    ):
        label(0.055, 0.68 - i * 0.41 / 6, t, 12, ink, i == 5)
    label(0.055, 0.209, "Как устроено сочетание", 14, green, True)
    label(
        0.055,
        0.165,
        "Соседи с общим стартовым кадром дают поперечную поправку по предыдущему наблюдению. Разброс у соседей\nвозрастом 1–2 шага определяет вес. Добавление этого веса улучшило 19 из 24 фрагментов относительно одной\nпоправки. Медианное снижение APE составило 0,55%.",
        11,
    )
    pdf.savefig(fig)
    plt.close(fig)
    page(
        2,
        "Длинные связи точнее передают форму пути",
        "Сравниваем сочетание двух групп с коротким графом. В обоих графах есть повторное стерео. Шаг составляет 0,12 с.",
    )
    head(0.748)
    ks = [("same_weight", "short_repeat", f) for f in ("ape", "rpe", "sim3")]
    for g, y in [("car", 0.545), ("spot", 0.319)]:
        plot([0.38, y, 0.39, 0.16], g, ks, (-60, 100), [-60, -30, 0, 30, 60, 90])
        for i, k in enumerate(
            ["APE, метрическая", "RPE, интервал 2,04 с", "APE с подгонкой масштаба"]
        ):
            label(
                0.055,
                y + 0.147 - i * 0.16 / 3,
                ("Авто" if g == "car" else "Spot") + "   /   " + k,
                11,
                ink,
                i == 0,
            )
    label(0.055, 0.229, "Почему важен масштаб", 14, green, True)
    label(
        0.055,
        0.187,
        "На автомобиле при разрешённой подгонке масштаба медианный выигрыш растёт с 0,20% до 34,59%. Подгонка\nиспользует эталон и служит диагностикой. На Spot длинные связи помогают и без неё, но худший фрагмент\nпроигрывает короткому графу 36,48%. На шести фрагментах с лидаром сочетание не улучшило точность глубины.",
        11,
    )
    pdf.savefig(fig)
    plt.close(fig)
