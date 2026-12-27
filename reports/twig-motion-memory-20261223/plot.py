import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from proposals import norm
from anchor import forecast
from evaluate import load_modes
from memory import run

ink = "#152f48"
teal = "#007c75"
red = "#c65430"
blue = "#597494"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#c6cfd1",
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
fig, (ax, bx) = plt.subplots(2, 1, figsize=(10, 7.4))
fig.subplots_adjust(left=0.095, right=0.96, top=0.81, bottom=0.115, hspace=0.94)
fig.text(0.038, 0.947, "Когда помогает прогноз движения", fontsize=20, weight="bold")
fig.text(
    0.039,
    0.898,
    "FoMo Summer    /    Разные версии скорости на одном участке",
    fontsize=13,
    weight="bold",
)
a = load_modes("summer")
gt = norm(np.diff(np.load("inputs/summer_truth.npy"), axis=0)) / a["dt"]
idx = np.arange(296, 335)
ax.plot(idx, gt[idx], color=ink, lw=3, label="Эталон")
ax.scatter(
    idx, norm(a["v"][idx, 0]), color=red, s=22, label="Зрительный минимум", zorder=4
)
ax.plot(
    idx,
    norm(run(a, lag=1, share=0.5, fallback=4.0)["mean"][idx]),
    color=teal,
    marker="o",
    ms=3,
    lw=1.6,
    label="С H₀ и задержкой в один кадр",
    zorder=5,
)
ax.set(
    xlim=(295, 335), ylabel="Скорость, м/с", xlabel="Номер перехода", ylim=(-0.06, 2.1)
)
ax.grid(axis="y", alpha=0.21)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.005), frameon=False)
fig.text(
    0.039,
    0.452,
    "Tree Tunnel    /    Даже самая быстрая версия обычно отстаёт",
    fontsize=13,
    weight="bold",
)
a = load_modes("m3ed")
gt = norm(np.diff(np.load("inputs/m3ed_truth.npy"), axis=0))
h = forecast(a)
ok = np.isfinite(gt) & np.isfinite(h[:, 0]) & np.isfinite(a["E"][:, 0])
top = np.nanmax(np.c_[norm(a["v"]), norm(h)], axis=1)
err = np.sort(1000 * (top * a["dt"] - gt)[ok])
bx.fill_between(np.arange(len(err)), np.minimum(0, err), 0, color=red, alpha=0.88)
bx.fill_between(np.arange(len(err)), np.maximum(0, err), 0, color=teal, alpha=0.88)
bx.axhline(0, color=ink, lw=0.9)
bx.set(
    xlim=(0, len(err)),
    ylabel="Разность длин, мм",
    xlabel="Переходы по возрастанию разности",
)
bx.text(
    0.0,
    1.24,
    f"На {sum(err < 0)} из {len(err)} шагов все версии короче эталона",
    transform=bx.transAxes,
    weight="bold",
    fontsize=12,
)
bx.text(
    0.0,
    1.09,
    "Сравниваем самый длинный шаг среди H₀ и зрительных версий с эталонным шагом.",
    transform=bx.transAxes,
    fontsize=10,
)
fig.text(
    0.039,
    0.022,
    "TWIG-VIO    /    Прототип на коротких треках KLT и IMU. Эталон используется только при оценке.",
    color=blue,
    fontsize=9,
)
fig.savefig("preview.png", dpi=135)
fig.savefig("TWIG-motion-memory.pdf")
