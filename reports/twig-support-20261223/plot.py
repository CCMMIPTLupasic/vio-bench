import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from winter import POLYGONS
import csv

navy = "#163451"
gray = "#485e72"
red = "#bd4a2d"
teal = "#007b73"
blue = "#2978ba"
fig = plt.figure(figsize=(12, 8.5))
fig.text(
    0.06,
    0.944,
    "TWIG-VIO     /     FoMo Winter     +     M3ED Tree Tunnel",
    color=gray,
    weight="bold",
    size=11,
)
fig.text(
    0.06,
    0.88,
    "Когда соседние треки согласны, но ошибаются вместе",
    color=navy,
    weight="bold",
    size=20,
)
fig.text(
    0.06,
    0.83,
    "Точки CoTracker3 с локальным расхождением до 1 px. Закрашен прежний ручной контур тени.",
    color=gray,
    size=12,
)
for i, pkt in enumerate([769, 805]):
    a = fig.add_axes([0.06 + i * 0.46, 0.46, 0.42, 0.31])
    z = np.load(f"ct{pkt}.npz")
    x = np.load(f"inputs/winter{pkt}.npz")["ct"][:, 2:4]
    good = z["close"] & (z["local_gap"] <= 1)
    poly = np.array(POLYGONS[pkt])
    a.fill(*poly.T, color="#cdd7de")
    for mask, c in [(z["residual"] > 3, red), (z["residual"] <= 3, teal)]:
        a.scatter(*x[good & mask].T, color=c, s=24, edgecolor="white", linewidth=0.45)
    a.set(xlim=(0, 640), ylim=(400, 0), xticks=[], yticks=[])
    a.set_title("Переход " + str(pkt), loc="left", size=12, color=navy, pad=7)
    a.set_facecolor("#f1f5f8")
    a.spines[:].set_visible(False)
fig.text(
    0.06,
    0.415,
    "●  Расхождение с прогнозом по KLT и гироскопу больше 3 px",
    color=red,
    size=11,
)
fig.text(0.61, 0.415, "●  Расхождение до 3 px", color=teal, size=11)
fig.text(
    0.06,
    0.342,
    "Tree Tunnel   /   Ошибка прогноза через пять кадров",
    color=navy,
    size=16,
    weight="bold",
)
fig.text(
    0.06,
    0.296,
    "Медиана в пикселях для 61 основной точки дороги на каждом фрагменте. Меньше — лучше.",
    color=gray,
    size=11,
)
with open("neighbors.csv") as f:
    rows = [r for r in csv.DictReader(f) if r["age"] == "5" and r["source"] == "klt"]
for i, r in enumerate(rows):
    a = fig.add_axes([0.06 + i * 0.46, 0.078, 0.405, 0.16])
    a.set_title(["58,56–68,52 с", "88,32–98,28 с"][i], loc="left", size=11, color=gray)
    for j, (k, label, c) in enumerate(
        [
            ("own", "Исходная стереоглубина", gray),
            ("plane_early", "По соседям", blue),
            ("early", "По самой точке", teal),
        ]
    ):
        v = float(r[k])
        a.barh(j, v, color=c, height=0.78)
        a.text(0.055, j, label, color="white", va="center", fontsize=10)
        a.text(
            v + 0.055,
            j,
            f"{v:.2f}".replace(".", ","),
            color=c,
            va="center",
            weight="bold",
        )
    a.set(xlim=(0, 4), ylim=(2.5, -0.5), xticks=[], yticks=[])
    a.spines[:].set_visible(False)
fig.text(
    0.06,
    0.026,
    "Глубина уточнена по первым трём переходам с движением по KLT и гироскопу. При проверке использованы эталонные позы.",
    size=9.6,
    color=gray,
)
fig.savefig("TWIG-support.pdf")
fig.savefig("preview.png", dpi=95)
