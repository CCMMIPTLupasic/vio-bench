"""Visualize the measured motion relative to a static-scene projection on two City Hall frames. GT diagnostic only."""

import argparse
from pathlib import Path
import cv2
import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.transform import Rotation, Slerp
from stereo_odometry import geometry, match_sparse, points3d, temporal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "gt", "out"):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    with h5py.File(a.images) as f, h5py.File(a.gt) as g:
        K, B, P, mp = geometry(f)
        st = f["ovc/ts"][:] * 1e-6
        tg = g["ts"][:] * 1e-6
        G = np.linalg.inv(g["Cn_T_C0"][:]) @ P
        sl = Slerp(tg, Rotation.from_matrix(G[:, :3, :3]))

        def pose(t):
            T = np.eye(4)
            T[:3, :3] = sl(t).as_matrix()
            T[:3, 3] = [np.interp(t, tg, G[:, k, 3]) for k in range(3)]
            return T

        def img(k, side):
            return cv2.remap(
                f["ovc/" + ("left", "right")[side] + "/data"][k].squeeze(),
                *mp[side],
                cv2.INTER_LINEAR,
            )

        def project(X):
            return K[0, 0] * X[:, :2] / X[:, 2:] + K[:2, 2]

        for ax, time in zip(axes, (176.52, 255.72)):
            i = int(np.argmin(abs(st - time)))
            j = i + 3
            left = img(i, 0)
            tr = np.linalg.inv(pose(st[j])) @ pose(st[i])
            p, q = temporal(left, img(j, 0), selection="grid")
            d = match_sparse(left, img(i, 1), p)
            ok = np.isfinite(d) & (d > 3) & (d < 65)
            p, q, d = p[ok], q[ok], d[ok]
            # Shift estimated independently in the post-hoc temporal disparity audit.
            X = points3d(p, d + 0.474, K, K[0, 0] * B)
            v = X @ tr[:3, :3].T
            rot = project(v)
            static = project(v + tr[:3, 3]) - rot
            observed = q - rot
            magnitude = np.linalg.norm(static, axis=1)
            ratio = (static * observed).sum(1) / np.maximum(magnitude**2, 0.1)
            ax.imshow(left, cmap="gray", vmin=0, vmax=255)
            for mask, col in [
                (ratio < 0.6, "#ff713f"),
                ((ratio >= 0.75) & (ratio <= 1.25), "#14d3d6"),
            ]:
                pts = p[mask & (magnitude >= 2)]
                ax.scatter(
                    pts[:, 0],
                    pts[:, 1],
                    s=16,
                    color=col,
                    edgecolors="black",
                    linewidths=0.25,
                )
            ax.set_title(f"City Hall · {time:.2f} с")
            ax.set_axis_off()
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                color="#ff713f",
                label="Меньше 60% ожидаемого потока",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                color="#14b7bb",
                label="75–125% ожидаемого потока",
            ),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(a.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
