from summary import read
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

navy = "#183551"
grey = "#496176"
teal = "#007b74"
rust = "#c25229"
plt.rcParams.update(
    {
        "text.color": navy,
        "xtick.color": grey,
        "ytick.color": navy,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
    }
)
fig = plt.figure(figsize=(12, 6.6))
fig.text(
    0.05,
    0.923,
    "Повторные стереозамеры уточняют глубину точек",
    fontsize=20,
    weight="bold",
)
fig.text(
    0.05,
    0.862,
    "TWIG-VIO    /    M3ED      •      Выигрыш в точности траектории зависит от способа коррекции и входного графа.",
    fontsize=11,
    color=grey,
)
routes = ["m3ed", "ponds", "long", "sand"]
names = ["Tree Tunnel", "Ponds Short", "Ponds Long", "Sand"]
a = read("lidar")
b = read("metrics")
left = fig.add_axes([0.14, 0.29, 0.315, 0.40])
for j, (m, label, color) in enumerate(
    [
        ("base", "Первый замер", "#849aaf"),
        ("point", "Трек", navy),
        ("joint", "Трек и область", teal),
    ]
):
    rows = [
        next(
            r
            for r in a
            if r["route"] == n
            and r["method"] == m
            and r["subset"] == "repeated"
            and r["age"] == "8"
        )
        for n in routes
    ]
    v = [float(r["median"]) for r in rows]
    left.barh(np.arange(4) + 0.213 * (j - 1), v, height=0.196, color=color, label=label)
    for i, x in enumerate(v):
        left.text(
            x + 0.11,
            i + 0.213 * (j - 1),
            f"{x:.2f}%".replace(".", ","),
            va="center",
            fontsize=9,
        )
left.set_yticks(range(4), [name + " (" + r["n"] + ")" for name, r in zip(names, rows)])
left.set_xlim(0, 10.6)
left.invert_yaxis()
left.legend(
    frameon=False,
    loc="upper center",
    ncol=3,
    bbox_to_anchor=(0.39, 0.015),
    fontsize=9,
    columnspacing=1.2,
)
right = fig.add_axes([0.63, 0.29, 0.325, 0.40])
for j, (m, label, color) in enumerate(
    [
        ("pair_cross_point", "Соседние кадры", teal),
        ("pair_cross_neutral_past_point", "До 8 кадров в прошлое", rust),
    ]
):
    v = [
        float(next(r for r in b if r["route"] == n and r["model"] == m)["ape_pct"])
        for n in ("m3ed", "klt-ponds", "klt-long", "klt-sand")
    ]
    right.barh(
        np.arange(4) + 0.26 * (j - 0.5), v, height=0.23, color=color, label=label
    )
    for i, x in enumerate(v):
        right.text(
            x + np.sign(x) * 0.17,
            i + 0.26 * (j - 0.5),
            f"{x:+.2f}%".replace(".", ","),
            ha="left" if x >= 0 else "right",
            va="center",
            fontsize=9,
        )
right.set_yticks(range(4), names)
right.invert_yaxis()
right.set_xlim(-13.1, 4.4)
right.axvline(0, color=grey, lw=0.8)
right.legend(
    frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.42, 0.015), fontsize=9
)
for ax in [left, right]:
    ax.set_xticks([])
    ax.tick_params(length=0)
fig.text(0.05, 0.758, "Медианная ошибка глубины по лидару", weight="bold", fontsize=13)
fig.text(0.525, 0.758, "Изменение APE относительно TWIG", weight="bold", fontsize=13)
fig.text(
    0.05,
    0.142,
    "Слева — 350 треков с повторными замерами на четырёх фрагментах. В скобках указано число треков. Расчёт выполнен офлайн.",
    color=grey,
    fontsize=9.5,
)
fig.text(
    0.05,
    0.095,
    "Справа — полные записи. Оба варианта учитывают общую поперечную ошибку пары. Для истории убран средний сдвиг логарифма глубины.",
    color=grey,
    fontsize=9.5,
)
fig.text(
    0.05,
    0.048,
    "Отрицательное изменение APE означает улучшение. На Tree Tunnel использован граф CoTracker3, на остальных записях — инициализация KLT.",
    color=grey,
    fontsize=9.5,
)
fig.savefig("TWIG-stereo-repeat.pdf")
fig.savefig("preview.png", dpi=92)
