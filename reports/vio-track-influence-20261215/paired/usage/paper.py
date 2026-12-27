"""Generate a short research note with vector figures."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

d = Path(__file__).parent


def read(n):
    return json.loads((d / (n + ".json")).read_text())


navy = "#183449"
blue = "#196696"
sky = "#76b5d3"
red = "#b04d30"
gold = "#bd802a"
muted = "#536a78"
light = "#deeaef"
teal = "#087d75"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": muted,
        "text.color": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "ytick.color": muted,
        "xtick.color": muted,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
    }
)


def fmt(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def txt(x, y, s, size=13, c=navy, bold=False, ha="left"):
    return fig.text(
        x,
        y,
        s,
        ha=ha,
        va="top",
        fontsize=size,
        color=c,
        fontweight="bold" if bold else "normal",
        linespacing=1.38,
    )


def page(num, section, title, sub):
    global fig
    fig = plt.figure(figsize=(13, 8.2), facecolor="white")
    txt(0.054, 0.952, "TWIG-VIO     /     " + section.upper(), 10, blue, True)
    txt(
        0.946,
        0.952,
        "15.12.2026     /     " + str(num).zfill(2),
        10,
        muted,
        False,
        "right",
    )
    txt(0.054, 0.895, title, 24, navy, True)
    txt(0.055, 0.823, sub, 13, muted)


def end(name, note):
    fig.add_artist(
        Line2D(
            [0.055, 0.946], [0.092, 0.092], transform=fig.transFigure, lw=1, color=light
        )
    )
    txt(0.055, 0.072, note, 9.8, muted)
    fig.savefig(d / (name + ".svg"))
    pdf.savefig(fig)
    plt.close(fig)


def block(x, y, head, body):
    txt(x, y, head, 14, blue, True)
    txt(x, y - 0.05, body, 12.2)


def bars(box, keys, values, colors, n=3):
    ax = fig.add_axes(box)
    y = np.arange(len(keys))
    ax.barh(y, values, color=colors, height=0.58)
    ax.set_yticks(y, keys)
    mx = max(values)
    ax.set_xlim(0, mx * 1.35)
    ax.invert_yaxis()
    ax.set_xticks([])
    for j, val in enumerate(values):
        ax.text(
            val + 0.025 * mx,
            j,
            fmt(val, n),
            ha="left",
            va="center",
            color=navy,
            fontsize=11,
        )
    return ax


u = read("usage")
forecast = read("fresh")
diag = read("direction")
S = read("stabilized")["combination"]
A = {(r["ds"], r["variant"]): r["ape_m"] for r in u["records"]}
cases = ["winter", "summer", "m3ed", "rosario", "garden", "park"]
labels = ["FoMo · зима", "FoMo · лето", "M3ED", "Rosario", "Garden", "Park"]
with PdfPages(
    d / "twig-uncertainty.pdf",
    metadata={"Title": "TWIG-VIO. Как используется неопределённость треков"},
) as pdf:
    page(
        1,
        "Проверка решателя",
        "Когда неопределённость меняет оценку позы",
        "Для одной точки трекер несколько раз уточняет координаты на одном кадре. Их разброс задаёт вес измерения.",
    )
    txt(
        0.055,
        0.737,
        "Доля наблюдений с изменением вклада в перенос более чем на 10%, %",
        14,
        navy,
        True,
    )
    for i, ds in enumerate(["m3ed", "rosario"]):
        v = u["probe"][ds]
        txt(0.055 + 0.46 * i, 0.66, ["M3ED", "Rosario"][i], 13, blue, True)
        values = [
            100 * v[k]["trans_over10"] / v[k]["n"] for k in ("all", "depth", "latest")
        ]
        ax = bars(
            [0.21 + 0.46 * i, 0.395, 0.27, 0.215],
            ["Всё окно", "Есть глубина", "Свежий кадр"],
            values,
            [blue, teal, muted],
            1,
        )
        ax.set_xlim(0, 35)
        for t, val in zip(ax.texts, values):
            t.set_x(val + 0.7)
    block(
        0.055,
        0.31,
        "Почему на новом кадре ноль",
        "В момент первого прогноза ещё нет повторной\nоценки того же пикселя. Модель использует\nбазовое отклонение в 1 пиксель. Уточнения\nвозможны с поступлением следующих кадров.",
    )
    block(
        0.53,
        0.31,
        "Как измеряли",
        "Каждый 20-й вызов пересчитывали на той же позе\nс разбросом и без него. Сравнивали векторы\nвклада отдельных наблюдений в градиент.\nЧасть поз окна к этому моменту уже фиксирована.",
    )
    end(
        "01-effect",
        "52 среза на M3ED и 53 на Rosario. На свежем кадре проверено 13 545 и 15 143 факторов. Подсчёт включает повторные появления в окнах.",
    )

    page(
        2,
        "Вклад в точность",
        "Длина перемещения и ошибка всей траектории",
        "Разница после включения разброса. Группы движения включены в обоих вариантах. Слева от нуля — улучшение.",
    )
    for j, title in enumerate(
        ["Средняя ошибка длины шага за 2 с, мм", "APE по всей записи, мм"]
    ):
        left = 0.055 + 0.465 * j
        txt(left, 0.728, title, 13.2, navy, True)
        ax = fig.add_axes([left + 0.11, 0.288, 0.27, 0.38])
        ax.axvline(0, color=muted, lw=1)
        for i, ds in enumerate(cases):
            v = u["comparisons"][ds]["full-groups"]
            val = v["ape_delta_mm"] if j else v["2"]["delta_mm"]
            c = teal if val < 0 else red
            if not j:
                ax.plot(v["2"]["ci95_mm"], [i, i], color=c, lw=1.6)
                ax.scatter(val, i, color=c, s=42, zorder=3)
            else:
                ax.barh(i, val, color=c, height=0.56)
            ax.text(
                1.05,
                i,
                fmt(val, 2),
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
                fontsize=10,
                color=c,
            )
        ax.set_yticks(range(6), labels)
        ax.set_ylim(5.5, -0.5)
        ax.set_xlim((-18, 6) if not j else (-11, 78))
        ax.grid(axis="x", color=light)
        ax.set_axisbelow(True)
    txt(
        0.055,
        0.192,
        "На M3ED средняя абсолютная ошибка шага снизилась с 42,35 до 41,31 см. Медиана при этом выросла с 37,94 до 39,01 см.\nНа остальных записях интервалы для среднего изменения ошибки шага включают ноль.",
        11.7,
    )
    end(
        "02-deltas",
        "Полосы — 95% интервалы бутстрэпа по блокам около 10 с внутри каждой записи. На M3ED 59 шагов, 12 блоков. Результаты разведочные.",
    )

    page(
        3,
        "Разбор M3ED",
        "Как возникает разница в 6,95 см APE",
        "Разложили движение между соседними позами на длину шага, направление в системе робота и ориентацию корпуса.",
    )
    parts = read("splice")["1"]["full"]["decomposition"]
    txt(0.055, 0.733, "Вклад в изменение APE, мм", 14, navy, True)
    ax = fig.add_axes([0.211, 0.395, 0.292, 0.233])
    vals = [parts[k] * 1000 for k in ("length", "local_direction", "attitude")]
    ax.axvline(0, color=muted, lw=1)
    ax.barh(range(3), vals, color=[teal, teal, red], height=0.52)
    ax.set_yticks(range(3), ["Длина шага", "Направление\nв корпусе", "Ориентация"])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_xlim(-44, 117)
    for j, v in enumerate(vals):
        ax.text(
            v + (3 if v > 0 else -3),
            j,
            fmt(v, 1),
            ha="left" if v > 0 else "right",
            va="center",
        )
    block(
        0.527,
        0.733,
        "Как разделили эффекты",
        "Собрали восемь траекторий из двух прогонов.\nДля каждого шага три компонента можно взять\nиз любой версии. Вклад оценили по среднему\nизменению APE по всем порядкам замены.",
    )
    block(
        0.527,
        0.465,
        "Почему нельзя обвинять гироскоп",
        "Ориентацию оценивают камера и гироскоп\nвместе. Средняя ошибка поворота за 2 с даже\nслегка снизилась с 0,433° до 0,430°. Для APE\nважно, когда и куда отклонялась траектория.",
    )
    txt(
        0.055,
        0.268,
        "Если взять локальное перемещение из TWIG, а ориентацию из версии без разброса",
        13.5,
        navy,
        True,
    )
    txt(
        0.055,
        0.21,
        "APE на M3ED составит 1,999 м при исходных 2,017 и 2,087 м. Для такого расчёта нужны две траектории.\nНа Garden и Park этот приём уступил обеим исходным версиям.",
        12,
    )
    end(
        "03-decomposition",
        "993 совпадающие позы M3ED. При прореживании в 4, 8 и 17 раз знаки вкладов сохранились. Разложение описывает уже полученные траектории.",
    )

    page(
        4,
        "Прогноз до уточнения",
        "Что можно узнать из истории трека",
        "На свежем кадре проверили, предсказывает ли прошлый разброс отклонение от эталонной эпиполярной линии.",
    )
    txt(0.055, 0.728, "Ранжирование ошибок свыше 3 пикселей", 13.5, navy, True)
    v = forecast["risk_3"]
    bars(
        [0.177, 0.477, 0.322, 0.18],
        ["История", "CoTracker3"],
        [v["auc_history"], v["auc_ct3"]],
        [teal, blue],
    )
    txt(
        0.055,
        0.413,
        "AUC измеряет, как часто ошибочная точка\nполучает оценку риска выше, чем корректная.\nСлучайное ранжирование даёт 0,5.",
        11.9,
        muted,
    )
    txt(
        0.055,
        0.239,
        "13 916 наблюдений с историей\nиз 21 634 видимых на свежем кадре",
        13,
        navy,
        True,
    )
    block(
        0.54,
        0.728,
        "Даёт ли история новый сигнал?",
        "К возрасту трека и confidence добавили прошлый\nразброс. На отложенных временных блоках AUC\nизменилась с 0,8477 до 0,8465. Выигрыша нет.",
    )
    block(
        0.54,
        0.492,
        "Стоит ли сдвигать точку?",
        "Перенесли последнюю поправку трекера на новую\nкоординату той же точки. Средняя ошибка выросла\nс 1,39 до 1,44 пикселя. В обратную сторону\nполучили также 1,39 пикселя после округления.",
    )
    txt(
        0.54,
        0.247,
        "При проверке переноса поправки использовали\n11 250 точек с двумя видимыми оценками\nна кадре двумя шагами ранее.",
        11.5,
        muted,
    )
    end(
        "04-forecast",
        "Фрагмент M3ED около 24 с, окно CT3 из 12 кадров. Ошибки вдоль эпиполярной линии не видны. Эталон используется для проверки прогноза.",
    )

    page(
        5,
        "Варианты модели",
        "Проверка в полном TWIG Balanced",
        "Ошибка положения после жёсткого совмещения с эталоном, м. В каждом прогоне заново считали треки и глубину.",
    )
    modes = [
        "groups",
        "full",
        "shuffle",
        "amplified",
        "pooled",
        "fresh",
        "placebofresh",
    ]
    legends = [
        "Без разброса",
        "TWIG",
        "Перестановка",
        "Разброс ×16",
        "Вес трека",
        "Свежий кадр",
        "Контроль",
    ]
    for i, ds in enumerate(["m3ed", "rosario"]):
        left = 0.055 + 0.466 * i
        txt(left, 0.733, ["M3ED", "Rosario"][i], 14, navy, True)
        present = [j for j, m in enumerate(modes) if (ds, m) in A]
        bars(
            [left + 0.13, 0.344, 0.297, 0.33],
            [legends[j] for j in present],
            [A[ds, modes[j]] for j in present],
            [[muted, blue, sky, gold, gold, teal, sky][j] for j in present],
            4,
        )
    txt(
        0.055,
        0.281,
        "При перестановке точки обмениваются оценками разброса. «Вес трека» дополнительно ослабляет весь трек\nпо его истории. Для свежего кадра переносим только величину разброса с кадра двумя шагами ранее. В контроле\nеё передаём другой точке той же группы по времени рождения. Во всех версиях группы движения включены.",
        11.7,
    )
    end(
        "05-models",
        "Времена поз совпали. На M3ED с переносом разброса выполнено 1 037 шагов решателя, в контроле — 1 038. Пресет оставлен без изменений.",
    )

    page(
        6,
        "Следующая гипотеза",
        "Отдельно уточнять перенос при заданном повороте",
        "Взяли ориентацию из варианта без разброса и перемещение в системе робота из TWIG. Совместили их по времени.",
    )
    txt(
        0.055,
        0.719,
        "Изменение APE относительно лучшего из двух исходных вариантов, мм",
        13.5,
        navy,
        True,
    )
    ax = fig.add_axes([0.16, 0.267, 0.324, 0.37])
    y = np.arange(6)
    delta = [
        1000
        * (
            S[k]["full"]["body"]
            - min(S[k]["full"]["original"], S[k]["groups"]["original"])
        )
        for k in cases
    ]
    ax.axvline(0, color=muted, lw=1)
    ax.barh(y, delta, height=0.56, color=[teal if v < 0 else red for v in delta])
    ax.set_yticks(y, labels)
    ax.set_xlim(-23, 10)
    ax.invert_yaxis()
    ax.set_xticks([])
    for j, v in enumerate(delta):
        ax.text(
            v + (0.55 if v >= 0 else -0.55),
            j,
            fmt(v, 2),
            ha="left" if v > 0 else "right",
            va="center",
            fontsize=10,
        )
    txt(0.055, 0.18, "Отрицательное значение означает улучшение.", 11.4, muted)
    block(
        0.535,
        0.632,
        "Как проверить в одном решателе",
        "Сначала оценить позу и смещение гироскопа\nбез разброса. Затем при фиксированном повороте\nуточнить перенос, используя разброс. Оставить\nпервую оценку для следующего шага графа.",
    )
    block(
        0.535,
        0.382,
        "Что уже проверено",
        "На 152 парах кадров с исходной глубиной второй\nшаг с разбросом улучшил среднюю ошибку длины\nтолько на двух записях. Полную версию такого\nрешателя на GPU пока не проверяли.",
    )
    end(
        "06-conditional",
        "Комбинация требует двух прогонов. Локальный тест использует общий поворот и одинаковое число итераций в обеих версиях уточнения.",
    )

    page(
        7,
        "Дополнительная проверка",
        "Что даёт общий вес трека при разделении оценок",
        "Ориентацию берём из прогона без разброса. Для перемещения сравниваем TWIG и вариант с общим весом трека.",
    )
    for j, ds in enumerate(["m3ed", "rosario"]):
        left = 0.055 + 0.465 * j
        txt(
            left,
            0.728,
            ["M3ED   /   APE, м", "Rosario   /   APE, м"][j],
            14,
            navy,
            True,
        )
        values = [
            S[ds][k][key]
            for k, key in [
                ("groups", "original"),
                ("full", "body"),
                ("pooled", "body"),
                ("pooled", "original"),
            ]
        ]
        bars(
            [left + 0.144, 0.422, 0.265, 0.255],
            ["Без разброса", "Шаг TWIG", "Шаг с весом", "Вес во всём графе"],
            values,
            [muted, blue, teal, gold],
            4,
        )
    txt(
        0.055,
        0.339,
        r"$\Delta p_k = R_k^{(0)} (R_k^{(w)})^\top (p_{k+1}^{(w)}-p_k^{(w)})$",
        17,
        navy,
    )
    txt(
        0.055,
        0.242,
        "Индекс 0 обозначает версию без разброса, w —\nверсию с весами. Местный шаг переводим в мир\nс ориентацией из первой версии.",
        11.7,
        muted,
    )
    txt(
        0.52,
        0.347,
        "На M3ED комбинация дала 1,921 м. На Rosario\nобщий вес трека пользы не принёс. Вариант\nвыбран после просмотра результатов. Проверки\nна независимых маршрутах ещё не было.",
        12.2,
    )
    end(
        "07-dual",
        "Вариант «Вес во всём графе» работает за один проход. Для двух средних столбцов нужны два прогона. Скорость одного прохода к ним неприменима.",
    )

    clock = read("clocks")
    page(
        8,
        "Проверка по времени",
        "На M3ED разброс помогает оценивать длину шага",
        "Сдвигали старт разбиения на один кадр. Каждый шаг занимает 17 кадров, или 2,04 с. Это одна и та же поездка.",
    )
    keys = [
        ("groups", "Без разброса"),
        ("full", "TWIG"),
        ("shuffle", "Перестановка"),
        ("pooled", "Вес трека"),
        ("fresh", "Свежий кадр"),
        ("placebofresh", "Контроль"),
    ]
    keys = [(k, l) for k, l in keys if k in clock["scores"]]

    def phase(k, method):
        return 100 * np.array([r[method] for r in clock["scores"][k]["phase"]])

    for j, (method, title) in enumerate(
        [
            ("nearest_m", "Ближайший отсчёт эталона"),
            ("interp_m", "Эталон на время камеры"),
        ]
    ):
        start = 0.055 + 0.465 * j
        txt(start, 0.736, title, 14, navy, True)
        values = [np.mean(phase(k, method)) for k, l in keys]
        ax = bars(
            [start + 0.135, 0.355, 0.283, 0.315],
            [l for k, l in keys],
            values,
            [muted, blue, sky, gold, teal, sky],
            2,
        )
        ax.set_xlim(0, 55)
        txt(start + 0.134, 0.34, "Средняя ошибка длины шага, см", 10.7, muted)
    txt(
        0.055,
        0.257,
        "Ближайший отсчёт отстоит от времени камеры в среднем на 25 мс. Справа положение эталона интерполировано\nна время кадра. Обе проверки используют одни и те же 992 позы и одинаковые границы шагов.",
        11.9,
    )
    txt(
        0.055,
        0.157,
        "Общий вес трека улучшил оценку длины шага при всех 17 смещениях старта в обеих проверках.",
        12.1,
        navy,
        True,
    )
    end(
        "08-timing",
        "17 разбиений пересекаются. Это проверка чувствительности. На странице 2 границы выбирались по времени ближайших отсчётов эталона.",
    )
