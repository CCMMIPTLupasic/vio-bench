from analyze import *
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


def chart(rect):
    ax = fig.add_axes(rect)
    ax.tick_params(length=0, colors=slate, labelsize=9)
    ax.grid(axis="y", color="#DDE4E7", lw=0.6)
    ax.set_axisbelow(True)
    return ax


text(
    0.055,
    0.949,
    "TWIG    /    M3ED TREE TUNNEL      •      993 ПОЗЫ      •      23 ДЕКАБРЯ 2026",
    10,
    green,
    True,
)
text(0.055, 0.9, "Что меняется без доступа к будущим кадрам", 23, ink, True)
text(
    0.055,
    0.84,
    "В потоке APE снизилась на 3,33%, а 95-й процентиль ошибки вырос на 12,27%. Эталон служит для оценки.",
    12,
    slate,
)
text(0.055, 0.768, "Ошибка положения после SE(3), м", 13, ink, True)
for x, t in zip([0.06, 0.294, 0.388, 0.471], ["Способ", "APE", "P95", "Путь, м"]):
    text(x, 0.71, t, 10, slate, True)
rows = read("scores")
for i, (k, title, colr) in enumerate(
    [
        ("baseline", "Исходный TWIG", ink),
        ("offline", "Вся поездка", blue),
        ("past_mean", "Только прошлое", green),
    ]
):
    r = next(r for r in rows if r["method"] == k)
    for x, t in zip(
        [0.06, 0.294, 0.388, 0.471],
        [
            title,
            *[f"{float(r[c]):.3f}".replace(".", ",") for c in ("ape", "p95", "length")],
        ],
    ):
        text(x, 0.665 - 0.05 * i, t, 11, colr, True)
text(0.575, 0.768, "Проверка на укороченной записи", 13, ink, True)
text(
    0.575,
    0.71,
    "Для первых 497 поз максимальное изменение\nпосле добавления хвоста записи составило",
    11,
    slate,
)
text(0.575, 0.62, "1,31 м", 16, blue, True)
text(0.70, 0.614, "при обработке всего пути", 11)
text(0.575, 0.565, "0 м", 16, green, True)
text(0.70, 0.559, "при потоковой поправке", 11)
text(0.055, 0.47, "Прогноз необходимой поправки на следующие 2,4 с", 14, ink, True)
text(0.055, 0.421, "Ранговая корреляция. Сравнение двух разных веток.", 10, slate)
ax = chart([0.23, 0.154, 0.285, 0.23])
keys = ["survival", "fb", "radius", "near", "scatter", "parallax"]
data = read("correlations")
for j, (branch, c) in enumerate([("full", green), ("klt", blue)]):
    v = [
        float(
            next(
                r["rho"]
                for r in data
                if r["branch"] == branch
                and r["feature"] == k
                and r["h"] == "20"
                and r["target"] == "future"
            )
        )
        for k in keys
    ]
    ax.scatter(v, np.arange(6)[::-1] + 0.09 - 0.18 * j, c=c, s=37, zorder=3)
ax.axvline(0, color=slate, lw=0.8)
ax.set(
    xlim=(-0.48, 0.48),
    ylim=(-0.5, 5.5),
    yticks=np.arange(6)[::-1],
    yticklabels=[
        "Дожили до шага 6",
        "Ошибка возврата KLT",
        "Удаление от центра",
        "Доля ближе 10 м",
        "Разброс соседей",
        "Параллакс",
    ],
    xticks=[-0.4, -0.2, 0, 0.2, 0.4],
)
text(0.055, 0.089, "●  TWIG, 47 окон", 10, green, True)
text(0.242, 0.089, "●  KLT, 126 окон на 6 записях", 10, blue, True)
text(0.575, 0.406, "Проверка по времени", 13, ink, True)
text(
    0.575,
    0.355,
    "На Tree Tunnel модель обучалась только на уже\nзавершённых участках с известным эталоном.\nПо 37 прогнозам средняя абсолютная ошибка\nсоставила 1,89 п. п. для всех признаков вместе\nи 1,85 п. п. для прогноза без поправки.",
    11,
    ink,
)
text(
    0.575,
    0.207,
    "Это диагностика предсказуемости. В расчёте\nпотоковой траектории модель с эталонной\nразметкой не участвовала.",
    11,
    slate,
)
fig.savefig("TWIG-past.pdf")
fig.savefig("preview.png", dpi=70)
