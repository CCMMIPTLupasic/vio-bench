"""Speed from gyro-derotated flow + per-cell metric depth (stereo oracle).

par = d * sin(theta) / R for a static point at range R, so each cell gives d_hat = par * R / sin(theta).
Per frame pair: median of d_hat over the cells of one range band; compared with the RTK displacement d.

    pixi run python -m landmarks.speed results/fl/fs_full/cache/cells.npz --out results/fl/fs_full/speed
"""
import argparse
import json
import os

import numpy as np

BANDS = ((3, 8), (8, 15), (15, 30), (30, 60), (8, 30), (3, 60))
MIN_PX = 6
MIN_DVAL = 0.3        # share of the cell with valid stereo
MIN_D = 0.1           # m, pairs with less RTK motion are skipped (relative error undefined)
MIN_SIN = np.sin(np.deg2rad(15))
TAU_C = 2.0           # |perp| < TAU_C * median |perp| of the frame's textured cells


def cell_estimates(z, kk):
    """(N, nC) per-cell displacement estimates d_hat for K index kk, NaN where unusable, and the range R."""
    par = z["par"][:, kk].astype(np.float64); perp = z["perp"][:, kk].astype(np.float64)
    cnt = z["cnt"][:, kk]; sin = z["cell_sin"]; rz = z["cell_ray"][:, 2]
    R = z["depth_med"].astype(np.float64) / np.maximum(rz, 1e-3)[None]          # optical depth -> range along ray
    tex = z["tex"].astype(np.float64)
    textured = tex > np.nanmedian(tex) * 0.5
    ok = (cnt >= MIN_PX) & np.isfinite(par) & (sin[None] > MIN_SIN) & textured
    ok &= (z["depth_valid"] >= MIN_DVAL) & np.isfinite(R)
    pm = np.nanmedian(np.where(ok, np.abs(perp), np.nan), axis=1, keepdims=True)
    ok &= np.abs(perp) < TAU_C * pm
    dh = np.where(ok, par * R / sin[None], np.nan)
    return dh, R


def evaluate(z, Ks_idx=None):
    d = z["d"].astype(np.float64)
    Ks = z["Ks"].tolist()
    res = {}
    for kk in (Ks_idx if Ks_idx is not None else range(len(Ks))):
        dh, R = cell_estimates(z, kk)
        gt = d[:, kk]
        moving = np.isfinite(gt) & (gt > MIN_D)
        for lo, hi in BANDS:
            m = (R >= lo) & (R < hi) & np.isfinite(dh)
            est = np.nanmedian(np.where(m, dh, np.nan), axis=1)
            n = m.sum(1)
            have = moving & (n >= 3) & np.isfinite(est)
            rel = np.abs(est[have] - gt[have]) / gt[have]
            ratio = est[have] / gt[have]
            res[f"K{Ks[kk]}/{lo}-{hi}"] = dict(
                coverage=float(have.sum() / max(moving.sum(), 1)),
                rel_med=float(np.median(rel)) if len(rel) else None,
                rel_p90=float(np.percentile(rel, 90)) if len(rel) else None,
                ratio_med=float(np.median(ratio)) if len(ratio) else None,
                cells_med=float(np.median(n[have])) if have.any() else 0.0,
                n_pairs=int(have.sum()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = dict(np.load(a.cells))
    os.makedirs(a.out, exist_ok=True)
    res = evaluate(z)
    json.dump(res, open(f"{a.out}/speed_bands.json", "w"), indent=1)
    dt = z["dt_frame"]
    for k, v in res.items():
        K = int(k.split("/")[0][1:])
        print(f"{k:12s} ~{K * dt:4.2f}s  cov {v['coverage']:.2f}  rel med {v['rel_med'] if v['rel_med'] is None else round(v['rel_med'], 3)}"
              f"  p90 {v['rel_p90'] if v['rel_p90'] is None else round(v['rel_p90'], 3)}"
              f"  ratio {v['ratio_med'] if v['ratio_med'] is None else round(v['ratio_med'], 3)}  cells {v['cells_med']:.0f}  n {v['n_pairs']}")


if __name__ == "__main__":
    main()
