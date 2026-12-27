import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from previous import POLYGONS
from stats import read, np
from matplotlib.lines import Line2D

ink = "#102f4c"
gray = "#455d73"
pale = "#b1c2cf"
teal = "#00786f"
red = "#bd4c23"
fig = plt.figure(figsize=(12, 8.5))
fig.text(
    0.06,
    0.935,
    "TWIG-VIO     /     FoMo Winter                                     23.12.2026",
    color=gray,
    size=11,
    weight="bold",
)
fig.text(
    0.06,
    0.859,
    "Одни кадры допускают две версии движения",
    color=ink,
    size=22,
    weight="bold",
)
fig.text(
    0.06,
    0.805,
    "Модель использовала координаты треков, стереоглубину и гироскоп. Контур тени добавлен после расчёта.",
    color=gray,
    size=11,
)
rows = read("pairs")
for j, p in enumerate([769, 805]):
    left = 0.06 + 0.46 * j
    r = next(r for r in rows if r["packet"] == str(p) and r["k"] == "10")
    ax = fig.add_axes([left, 0.419, 0.415, 0.31])
    pts = np.load(f"inputs/winter_{p}_10.npz")["ct"][:, 2:4]
    label = np.load(f"labels{p}.npz")["label"]
    poly = np.array(POLYGONS[p])
    ax.fill(*poly.T, color="#e0e7eb")
    ax.plot(*poly.T, color="#8599aa", lw=1, ls="--")
    for k, c in [(-1, pale), (0, red), (1, teal)]:
        ax.scatter(*pts[label == k].T, color=c, s=26, edgecolor="white", linewidth=0.45)
    ax.set_facecolor("#f4f7f9")
    ax.set(xticks=[], yticks=[], xlim=(0, 640), ylim=(400, 0))
    ax.spines[:].set_visible(False)
    ax.set_title(
        "Пакет " + str(p) + "    /    " + r["N"] + " треков",
        loc="left",
        size=12,
        color=ink,
        pad=9,
    )
    for i, (name, col, key) in enumerate(
        [
            ("Почти остановка", red, "step0"),
            ("Движение", teal, "step1"),
            ("Эталон", ink, "truth"),
        ]
    ):
        x = left + [0.001, 0.168, 0.323][i]
        fig.text(x, 0.326, name, size=10, color=gray)
        fig.text(
            x,
            0.281,
            (f"{float(r[key]) * 100:.2f} см").replace(".", ","),
            size=14,
            weight="bold",
            color=col,
        )
handles = [
    Line2D([], [], ls="", marker="o", ms=8, color=c, label=s)
    for c, s in [
        (red, "Почти остановка"),
        (teal, "Движение"),
        (pale, "Недостаточно данных для выбора"),
    ]
]
fig.legend(
    handles=handles,
    ncol=3,
    loc="center",
    bbox_to_anchor=(0.50, 0.385),
    frameon=False,
    labelcolor=ink,
    fontsize=10,
)
fig.text(
    0.06,
    0.194,
    "В пакете 805 число треков почти одинаковое",
    size=15,
    color=ink,
    weight="bold",
)
fig.text(
    0.06,
    0.137,
    "92 трека поддержали почти остановившуюся камеру, 91 — движение. На коротких треках KLT картина другая.",
    size=11,
    color=ink,
)
fig.text(
    0.06,
    0.093,
    "С движением согласуются 82% коротких треков, с почти нулевым шагом — 45%. Группы могут пересекаться.",
    size=11,
    color=ink,
)
fig.text(
    0.06,
    0.035,
    "Две заранее выбранные пары кадров. Эталон подтверждает только длину шага. Это локальная проверка, без перестройки траектории.",
    size=9.4,
    color=gray,
)
fig.savefig("TWIG-motion.pdf")
fig.savefig("preview.png", dpi=95)
