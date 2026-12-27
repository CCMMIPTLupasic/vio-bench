from soft import Evidence
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from proposals import candidates, norm
from run import save

ink = "#172c42"
grey = "#637487"
teal = "#00786d"
red = "#bd482e"
blue = "#375fa5"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ccd7df",
        "xtick.color": grey,
        "ytick.color": grey,
        "font.size": 10,
        "pdf.fonttype": 42,
    }
)
a = dict(np.load("inputs/winter_805_10.npz"))
h = np.load("inputs/winter_805_10_prior.npy")
e = Evidence(a)
seeds = [h, np.zeros(3), *(candidates(a["short"], a["K"], a["R"])[0] + e.arm)]
sol = e.solve(seeds, h)
x = sol[0][1]
z = next(q for _, q in sol if norm(q - x) > 0.04)
u = np.linspace(-0.10, 1.10, 301)
T = z + u[:, None] * (x - z)
v = np.array([e.energy(q, None)[0] for q in T])
E = np.array([e.energy(q, h)[0] for q in T])
E -= E.min()
v -= v.min()
save(
    "section",
    [
        dict(fraction=t, step_m=norm(q), joint=cost, vision=vv)
        for t, q, cost, vv in zip(u, T, E, v)
    ],
)
fig = plt.figure(figsize=(10.7, 5.6))
fig.text(0.08, 0.91, "Мягкие веса сохраняют два минимума", weight="bold", size=19)
fig.text(
    0.08,
    0.84,
    "FoMo Winter   /   Пакет 805, переход 803 → 804. Чем ниже кривая, тем лучше согласие.",
    size=11,
    color=grey,
)
ax = fig.add_axes([0.09, 0.275, 0.855, 0.455])
ax.plot(u, v, ls="--", color=blue, lw=2, label="Только зрение")
ax.plot(u, E, color=teal, lw=2.3, label="Зрение и инерциальный прогноз")
ax.grid(axis="y", color="#e5eaef", lw=0.8)
ax.set_xlim(-0.09, 1.09)
ax.set_ylabel("Рост функции потерь")
ax.set_xticks([0, 0.5, 1], ["Почти остановка", "Среднее двух векторов", "Движение"])
for j, t in enumerate([0, 0.5, 1]):
    i = np.abs(u - t).argmin()
    y = E[i]
    ax.scatter([t], [y], c=red if j == 1 else teal, zorder=3)
    ax.annotate(
        ("%.2f см" % (100 * norm(T[i]))).replace(".", ","),
        (t, y),
        xytext=(0, 12 if j != 1 else -22),
        textcoords="offset points",
        ha="center",
        color=red if j == 1 else ink,
        weight="bold",
        fontsize=11,
    )
ax.legend(frameon=False, loc="upper right", fontsize=9)
fig.text(
    0.08,
    0.135,
    "Срез функции вдоль прямой между найденными минимумами по трём компонентам переноса.",
    color=grey,
    fontsize=10,
)
fig.text(
    0.08,
    0.083,
    "Эталонная длина шага 15,03 см использована только для проверки. У каждой кривой вычтен свой минимум.",
    color=grey,
    fontsize=10,
)
fig.savefig("TWIG-soft-motion.pdf")
fig.savefig("preview.png", dpi=105)
