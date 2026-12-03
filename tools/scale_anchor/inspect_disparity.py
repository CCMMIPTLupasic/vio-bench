"""Post-hoc audit: stereo disparity minus independent temporal triangulation using reference motion."""

import argparse
import csv
import h5py
import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from stereo_odometry import geometry, gyro_between, imu_rates, match_sparse, temporal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images")
    ap.add_argument("ground")
    ap.add_argument("csv")
    a = ap.parse_args()
    cv2.setNumThreads(2)
    rows = []
    with h5py.File(a.images) as f, h5py.File(a.ground) as g:
        K, B, P, mp = geometry(f)
        fb = K[0, 0] * B
        t = f["ovc/ts"][:] * 1e-6
        gt = g["ts"][:] * 1e-6
        poses = np.linalg.inv(g["Cn_T_C0"][:]) @ P
        orientation = Slerp(gt, Rotation.from_matrix(poses[:, :3, :3]))
        its, w = imu_rates(f, P)
        starts = (
            f["starts"][:]
            if "starts" in f
            else np.unique(np.rint(np.linspace(0, (len(t) - 46) // 45, 16)).astype(int))
            * 45
        )

        def camera(s):
            T = np.eye(4)
            T[:3, :3] = orientation(s).as_matrix()
            T[:3, 3] = [np.interp(s, gt, poses[:, i, 3]) for i in range(3)]
            return T

        def img(i, side):
            d = f["ovc/" + ("left", "right")[side] + "/data"][i].squeeze()
            return cv2.remap(d, *mp[side], cv2.INTER_LINEAR)

        for start in starts:
            offsets = []
            disps = []
            rot_error = []
            lateral = []
            for k in (3, 7, 11):
                i = start + 3 * k
                j = i + 3
                if t[i] < gt[0] or t[j] > gt[-1]:
                    continue
                move = np.linalg.inv(camera(t[j])) @ camera(t[i])
                R = move[:3, :3]
                tr = move[:3, 3]
                if np.linalg.norm(tr) < 0.15:
                    continue
                Rg = gyro_between(t[i], t[j], its, w)
                if Rg is not None:
                    rot_error.append(
                        np.rad2deg(Rotation.from_matrix(Rg @ R.T).magnitude())
                    )
                left = img(i, 0)
                p, q = temporal(left, img(j, 0), selection="grid")
                d = match_sparse(left, img(i, 1), p)
                ray = np.column_stack(((p - K[:2, 2]) / K[0, 0], np.ones(len(p)))) @ R.T
                n = (q - K[:2, 2]) / K[0, 0]
                coef = ray[:, :2] - n * ray[:, 2:]
                rhs = n * tr[2] - tr[:2]
                z = (coef * rhs).sum(1) / np.maximum((coef * coef).sum(1), 1e-10)
                xyz = ray * z[:, None] + tr
                proj = K[0, 0] * xyz[:, :2] / np.maximum(xyz[:, 2:], 0.1) + K[:2, 2]
                residual = np.linalg.norm(q - proj, axis=1)
                parallax = K[0, 0] * np.linalg.norm(n - ray[:, :2] / ray[:, 2:], axis=1)
                valid = (
                    np.isfinite(d)
                    & (d > 2)
                    & (d < 96)
                    & (z > 2)
                    & (z < 35)
                    & (parallax > 3)
                    & (residual < 0.8)
                )
                offsets.extend((fb / z[valid] - d[valid]).tolist())
                disps.extend(d[valid].tolist())
                lateral.extend(parallax[valid].tolist())
            if offsets:
                rows.append(
                    [
                        t[start],
                        len(offsets),
                        np.median(offsets),
                        *np.percentile(offsets, [25, 75]),
                        np.median(disps),
                        np.median(lateral),
                        np.median(rot_error) if rot_error else np.nan,
                    ]
                )
    with open(a.csv, "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "start_s",
                "tracks",
                "required_shift_px",
                "p25_px",
                "p75_px",
                "raw_disp_px",
                "parallax_px",
                "gyro_rot_error_deg",
            ]
        )
        writer.writerows(rows)
    x = np.array(rows)
    print(
        "bursts/tracks",
        len(rows),
        sum(x[:, 1]),
        "median of burst medians, shift / raw disparity / gyro angular err",
        np.median(x[:, [2, 5, 7]], axis=0),
    )


if __name__ == "__main__":
    main()
