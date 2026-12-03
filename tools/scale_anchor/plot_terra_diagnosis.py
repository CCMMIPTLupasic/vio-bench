"""Reproduce the old and current TerraSentia trajectories on identical timestamps."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

p = Path(__file__).resolve().parent / "results/terra-diagnosis"
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from anchor_replay import interpolate
from terra_transfer_score import ANTENNA_IN_CAMERA

out = root / "results/stereo-transfer"
g = np.loadtxt(root / "results/other-lk/terrasentia-ct3/matched_position_eval.txt")
gt = g[:, 4:]
t = g[:, 0]
good = p / "good"
assert (good / "source-heading.py").read_bytes() == (
    p / "current/source-heading.py"
).read_bytes()
np.testing.assert_array_equal(
    json.loads((good / "online/heading/metrics.json").read_text())["matched_GPS"], t
)
old = np.loadtxt(good / "online/heading/traj_tum.txt")
new = np.loadtxt(root / "results/other-lk/terrasentia-ct3/traj_tum.txt")
np.testing.assert_array_equal(old[:, 0], new[:, 0])


def align(tr):
    ant = tr[:, 1:4] + Rotation.from_quat(tr[:, 4:8]).apply(ANTENNA_IN_CAMERA)
    est = interpolate(tr[:, 0], ant, t)
    x = est - est.mean(0)
    y = gt - gt.mean(0)
    u, _s, v = np.linalg.svd(x.T @ y)
    d = np.eye(3)
    d[2, 2] = np.linalg.det(u @ v)
    return x @ (u @ d @ v) + gt.mean(0)


old, new = align(old), align(new)
qr = np.arange(t[0], t[-1], 3)
length = lambda v: np.linalg.norm(v, axis=1)
dg, do, dn = [np.diff(interpolate(t, v, qr), axis=0) for v in (gt, old, new)]
lg, lo, ln = map(length, (dg, do, dn))
valid = lg > 0.5


def angles(a, b):
    return np.degrees(
        np.arccos(
            np.clip(
                np.sum(a * b, axis=1) / np.maximum(1e-10, length(a) * length(b)), -1, 1
            )
        )
    )


with (out / "terra-route-diagnosis.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "start_s_from_first_fix",
            "end_s_from_first_fix",
            "gps_chord_m",
            "good_CT3_chord_m",
            "drop_CT3_chord_m",
            "moving_GT",
            "good_direction_deg",
            "drop_direction_deg",
        ]
    )
    w.writerows(
        zip(
            qr[:-1] - t[0],
            qr[1:] - t[0],
            lg,
            lo,
            ln,
            valid,
            angles(dg, do),
            angles(dg, dn),
        )
    )
np.testing.assert_allclose(
    [np.mean(length(v - gt) ** 2) ** 0.5 for v in (old, new)],
    [0.75391253, 11.85149396],
    atol=1e-7,
)
print("moving intervals", sum(valid), "of", len(lg))
fig, (a, b) = plt.subplots(
    2,
    1,
    figsize=(9, 6.6),
    layout="constrained",
    gridspec_kw={"height_ratios": [1.15, 1]},
)
colors = ["#202020", "#197853", "#bc4625"]
labels = ["GPS", "CT3, прежний граф", "CT3, drop-missing-birth"]
for v, col, l in zip((gt, old, new), colors, labels):
    a.plot(v[:, 0], v[:, 1], color=col, label=l, lw=1.6)
a.set_aspect("equal", adjustable="datalim")
a.set_xlabel("Восток, м")
a.set_ylabel("Север, м")
a.set_title("Маршрут после SE(3)-выравнивания с фиксированным масштабом")
a.legend(ncols=3, fontsize=9)
for v, col, l in zip((lg, lo, ln), colors, labels):
    b.plot(qr[1:] - t[0], np.cumsum(v), color=col, label=l, lw=2)
b.set_xlabel("Время от первой общей отметки GPS, с")
b.set_ylabel("Сумма длин хорд, м")
b.set_title("Накопленное перемещение по трёхсекундным интервалам")
for ax in (a, b):
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(out / "terra-route-diagnosis.png", dpi=165)
print("total sum metres", lg.sum(), lo.sum(), ln.sum())
