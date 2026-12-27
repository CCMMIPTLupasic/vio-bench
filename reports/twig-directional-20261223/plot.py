from stats import load, select
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ink = "#172c42"
plt.rcParams.update(
    {
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
    }
)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.1))
fig.subplots_adjust(left=0.128, right=0.973, top=0.72, bottom=0.18, wspace=0.50)
fig.text(
    0.032,
    0.907,
    "TWIG   /   Как меняется ошибка траектории",
    fontsize=20,
    weight="bold",
)
fig.text(
    0.032,
    0.838,
    "Изменение APE относительно базы, %. Левее нуля — точнее. Каждая строка соответствует одной записи или фрагменту.",
    fontsize=11,
)


def panel(ax, labels, data, variants, limits):
    y = np.arange(len(labels))
    ax.set_yticks(y, list(labels.values()))
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_xlim(*limits)
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, pos: f"{x:g}".replace("-", "−"))
    )
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ec")
    ax.axvline(0, color=ink, lw=1)
    series = []
    for mode, t, name, c, marker in variants:
        b = select(data, 100, t)
        d = [
            100 * (float(b[n, mode]["ape"]) / float(b[n, "base"]["ape"]) - 1)
            for n in labels
        ]
        series.append(d)
        ax.scatter(
            d,
            y,
            color=c,
            s=127 if marker == "s" else 60,
            edgecolor="white",
            linewidth=0.75,
            label=name,
            marker=marker,
            zorder=3,
        )
    if len(series) > 1:
        ax.hlines(y, *series, color="#8d9dab", lw=1.5)
    else:
        ax.hlines(y, 0, series[0], color="#8d9dab", lw=1.5)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
        borderaxespad=0,
        frameon=False,
        ncol=2,
        handlelength=1,
        fontsize=10,
    )


ax.set_title("Observer  ·  полные записи", loc="left", pad=12, weight="bold")
panel(
    ax,
    dict(
        m3ed="Tree Tunnel",
        winter="FoMo зима",
        summer="FoMo лето",
        rosario="Rosario",
        garden="ROVER Garden",
        park="ROVER Park",
    ),
    load("observer"),
    [("split", 24, "Раздельные веса KLT", "#146f9a", "o")],
    (-4.2, 1.7),
)
bx.set_title("CT3  ·  асимметричные веса на M3ED", loc="left", pad=12, weight="bold")
panel(
    bx,
    dict(
        m3ed="Tree Tunnel",
        ponds="Ponds Short",
        long="Ponds Long",
        sand="Sand",
        spot_easy="Spot Easy",
        spot_hard="Spot Hard",
    ),
    load("controls", "asymmetry", "convergence"),
    [
        ("protect_cross", 24, "До 24 итераций", "#ce6622", "s"),
        ("protect_cross", 256, "До 256 итераций", "#04756b", "o"),
    ],
    (-4.2, 1.7),
)
fig.savefig("preview.png", dpi=145)
fig.savefig("directional.pdf")
