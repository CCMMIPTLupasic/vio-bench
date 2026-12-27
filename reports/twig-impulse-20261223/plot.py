import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(name):
    with open(name + ".csv") as fp:
        return list(csv.DictReader(fp))


def field(rows, name):
    return np.array([float(r[name]) for r in rows])


ink = "#142c40"
grey = "#637487"
red = "#b84429"
teal = "#007c74"
blue = "#3557a4"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3cfd5",
        "xtick.color": grey,
        "ytick.color": grey,
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(figsize=(12, 8), facecolor="white")
fig.text(
    0.065,
    0.942,
    "Как отличить торможение от потери визуальной опоры",
    size=20,
    weight="bold",
)
fig.text(
    0.065,
    0.899,
    "TWIG-VIO    /    FoMo Winter    •    Прогноз модуля скорости до выбора визуальной гипотезы",
    color=grey,
    size=12,
)
a = fig.add_axes([0.075, 0.545, 0.885, 0.245])
rows = [
    r
    for r in read("steps")
    if r["span"] == "1" and r["route"] == "winter" and 930 <= int(r["i"]) <= 965
]
x = field(rows, "i")
dt = field(rows, "dt")
a.plot(x, field(rows, "truth") / dt, color=ink, lw=2.6, label="Эталон")
a.plot(
    x, field(rows, "cv"), color=red, ls="--", lw=2, label="Медиана прошлых скоростей"
)
a.plot(
    x, field(rows, "imu"), color=teal, lw=2.2, marker="o", ms=4, label="С учётом IMU"
)
a.scatter(
    x,
    field(rows, "majority") / dt,
    color=blue,
    s=26,
    marker="x",
    label="Большинство треков",
    zorder=4,
)
a.set(xlim=(929.5, 965.5), ylim=(-0.08, 2.55), ylabel="м/с", xlabel="Номер перехода")
a.set_xticks([930, 935, 940, 942, 945, 947, 950, 954, 958, 962, 965])
a.legend(
    ncol=4, frameon=False, bbox_to_anchor=(0, 1.015), loc="lower left", borderaxespad=0
)
a.axvspan(946, 951, color="#dfe6eb", alpha=0.6, zorder=-2)
a.text(948.5, 1.95, "Скорость\nблизка к нулю", ha="center", color=grey)
a.annotate(
    "Доступна только\nмедленная версия",
    (942, 0.24),
    xytext=(936, 0.78),
    fontsize=9,
    arrowprops=dict(arrowstyle="->", color=blue),
    color=blue,
)
b = fig.add_axes([0.075, 0.155, 0.405, 0.225])
b.set_title("Если видна только медленная группа", loc="left", weight="bold", pad=17)
stress = read("stress")
for policy, color, style, label in [
    ("imu_raw", red, "--", "В историю попадает большинство"),
    ("imu_safe", teal, "-", "Только принятые шаги"),
]:
    r = [r for r in stress if r["policy"] == policy and r["b"] == "734"]
    if policy == "imu_raw":
        d = np.load("inputs/winter.npz")["dt"][734:749]
        b.plot(np.arange(15), field(r, "truth") / d, color=ink, lw=2.2, label="Эталон")
    b.plot(np.arange(15), field(r, "pred"), style, color=color, lw=2, label=label)
b.axvspan(-0.5, 9.5, color="#f8e8dc", zorder=-2)
b.set(
    xlim=(-0.5, 14.5), ylim=(-0.1, 2.65), ylabel="м/с", xlabel="Переход от начала опыта"
)
b.text(0.2, 2.31, "Быстрая группа скрыта", color=red, fontsize=9)
b.text(10, 2.31, "Возврат", color=grey, fontsize=9)
b.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.61), fontsize=9)
c = fig.add_axes([0.57, 0.155, 0.39, 0.225])
c.set_title("Ошибка скорости после 2,5 с без зрения", loc="left", weight="bold", pad=17)
data = read("gap_stats")
for i, col, lab in [
    (0, grey, "Постоянная поправка"),
    (1, red, "Линейный тренд"),
    (2, teal, "Тренд с проверкой согласия"),
]:
    y = [
        float(r["end_mae"])
        for r in data
        if r["trend"] == str(i) and r["seconds"] == "2.5"
    ]
    bars = c.bar(np.arange(3) + 0.255 * (i - 1), y, width=0.24, color=col, label=lab)
    c.bar_label(
        bars, labels=[("%.3f" % v).replace(".", ",") for v in y], fontsize=8, padding=3
    )
c.set(ylim=(0, 0.35), ylabel="Средняя абсолютная ошибка, м/с")
c.set_xticks([0, 1, 2], ["Winter", "Summer", "Tree Tunnel"])
c.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.61), fontsize=9)
for ax in [a, b, c]:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6eb", lw=0.75)
fig.savefig("TWIG-impulse.pdf")
fig.savefig("preview.png", dpi=105)
