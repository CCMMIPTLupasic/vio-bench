"""Audit stereo rejection reasons on sampled TerraSentia camera frames."""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from stereo_odometry import temporal
from transfer_stereo import timestamps

parser = argparse.ArgumentParser(
    description="Audit temporal and stereo matches on TerraSentia"
)
parser.add_argument("inputs", type=Path)
parser.add_argument("grid", type=Path)
args = parser.parse_args()
tmp = args.inputs
ns = timestamps(args.grid)
rows = list(csv.DictReader((root / "results/stereo-transfer/terra-steps.csv").open()))
cv2.setNumThreads(2)
out = root / "results/stereo-transfer/terra-frame-audit.csv"
panels = []
with out.open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "group",
            "frame",
            "fb_tracks",
            "usable_disparity",
            "boundary_peak",
            "poor_correlation",
            "ambiguous",
            "disparity_lt2",
            "range_or_border",
            "sift_mutual",
            "median_abs_dy",
            "median_disp",
            "sift_frac_gt96",
            "median_flow_px",
            "sharpness",
        ]
    )
    for group in (
        "success",
        "insufficient_stereo_matches",
        "translation_consensus_failed",
    ):
        group_rows = [r for r in rows if r["outcome"] == group]
        imgs = []
        for j, idx in enumerate(
            np.linspace(0, len(group_rows) - 1, 24).round().astype(int)
        ):
            i = int(group_rows[idx]["frame"])

            def image(s, k):
                return cv2.imread(str(tmp / s / f"{ns[k]}.png"), 0)

            a, b, nxt = image("left", i), image("right", i), image("left", i + 1)
            p, q = temporal(a, nxt, selection="grid", max_corners=240)
            counts = np.zeros(6, int)
            for u, v in p.astype(int):
                lo = max(5, u - 96)
                if u - lo < 4 or v < 5 or v + 5 >= a.shape[0] or u + 5 >= a.shape[1]:
                    counts[5] += 1
                    continue
                scores = cv2.matchTemplate(
                    b[v - 5 : v + 6, lo - 5 : u + 6],
                    a[v - 5 : v + 6, u - 5 : u + 6],
                    cv2.TM_CCOEFF_NORMED,
                )[0]
                k = int(scores.argmax())
                if k == 0 or k + 1 == len(scores):
                    counts[1] += 1
                    continue
                if scores[k] < 0.82:
                    counts[2] += 1
                    continue
                if (
                    scores[k]
                    - max(
                        scores[: max(0, k - 2)].max(initial=-1),
                        scores[k + 3 :].max(initial=-1),
                    )
                    < 0.06
                ):
                    counts[3] += 1
                    continue
                t, m, z = scores[k - 1 : k + 2].astype(float)
                frac = (
                    np.clip(0.5 * (t - z) / (t - 2 * m + z), -0.5, 0.5)
                    if t - 2 * m + z < -1e-6
                    else 0
                )
                d = u - lo - k - frac
                counts[0 if 2 < d < 96 else 4] += 1
            assert counts[0] == int(group_rows[idx]["matched_stereo"])
            sift = cv2.SIFT_create(nfeatures=1200)
            ka, da = sift.detectAndCompute(a, None)
            kb, db = sift.detectAndCompute(b, None)

            def match(da, db):
                return {
                    m.queryIdx: m.trainIdx
                    for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
                    if m.distance < 0.75 * n.distance
                }

            ab = match(da, db)
            ba = match(db, da)
            diff = np.array(
                [np.array(ka[x].pt) - kb[y].pt for x, y in ab.items() if ba.get(y) == x]
            )
            epi = diff[abs(diff[:, 1]) <= 2] if len(diff) else np.empty((0, 2))
            med = lambda x: float(np.median(x)) if len(x) else np.nan
            w.writerow(
                [
                    group,
                    i,
                    len(p),
                    *counts,
                    len(diff),
                    med(abs(diff[:, 1])) if len(diff) else np.nan,
                    med(epi[:, 0]),
                    np.mean(epi[:, 0] > 96) if len(epi) else np.nan,
                    med(np.linalg.norm(q - p, axis=1)),
                    np.var(cv2.Laplacian(a, cv2.CV_32F)),
                ]
            )
            if j in (3, 10, 19):
                thumb = cv2.resize(a, (300, 169))
                cv2.putText(
                    thumb,
                    f"{group[:7]} {i / 10:.1f}s",
                    (5, 18),
                    0,
                    0.55,
                    255,
                    1,
                    cv2.LINE_AA,
                )
                imgs.append(thumb)
        panels.append(np.hstack(imgs))
cv2.imwrite(str(root / "results/stereo-transfer/terra-examples.jpg"), np.vstack(panels))
