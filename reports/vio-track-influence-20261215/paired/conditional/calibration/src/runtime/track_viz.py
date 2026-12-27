"""What LEAP-VO holds on to: the points of leap_stereo.py --dump-tracks runs drawn on the images, side by side per variant.

For every variant (a result dir with tracks.npz) and, per raw multiple of --dump-every, the first frame at or after it
that carries patches (LEAP puts patches on every 2nd frame only, so variants show instants up to 2 strides apart):
  * points used by BA (at least one track edge with weight > 0) green with their track (where the tracker put them in the
    later frames), points the filters rejected red, points never put into BA small grey;
  * stats.json: share used, track length (frames, s), depth of used points (stereo Z, final Z), image row of the used
    points, final vs stereo inverse depth (BA pulling depths away from the stereo prior = scale bias), reprojection error.
Outputs into --out: tracks_<k>.png (one sampled frame, variants side by side), tracks.gif, depth.png, stats.json, and
heat.png (needs no images): over all frames, where in the image the used points sit, which share the filters rejected,
median stereo depth and BA / stereo inverse depth, per cell of an 8x6 grid. Dumps from before 02.11 evening have no
full tracks (sampled on frames without patches): points only.

    python methods/leapvo/track_viz.py --img <rect dir>/mav0/cam0/data --run s1=<res dir> --run s3=<res dir> --out <dir>
"""
import argparse
import json
import os

import cv2
import numpy as np


def load(d):
    z = np.load(f"{d}/tracks.npz")
    return {k: z[k] for k in z.files}


def stats(T):
    M, n_edge, n_used = int(T["M"]), T["n_edge"], T["n_used"]
    used, rej = n_used > 0, (n_edge > 0) & (n_used == 0)
    fi = np.repeat(np.arange(len(n_used))[:, None], M, 1)
    span_f = np.where(used, T["last_j"] - fi, np.nan)
    dt = np.median(np.diff(T["t"])) if len(T["t"]) > 1 else np.nan
    ok = used & T["stereo_ok"] & (T["invd"] > 0)
    zs, zf = 1 / T["invd_stereo"][ok], 1 / T["invd"][ok]
    H = 2 * np.nanmedian(T["uv"][..., 1])                         # ~ image height (points spread over the frame)
    return dict(points=int((n_edge > 0).sum()), used_share=float(used.sum() / max((n_edge > 0).sum(), 1)),
                rejected_share=float(rej.sum() / max((n_edge > 0).sum(), 1)),
                track_frames_med=float(np.nanmedian(span_f)), track_s_med=float(np.nanmedian(span_f) * dt),
                stereo_share_used=float((used & T["stereo_ok"]).sum() / max(used.sum(), 1)),
                z_stereo_med=float(np.median(zs)) if len(zs) else None, z_final_med=float(np.median(zf)) if len(zf) else None,
                z_stereo_p90=float(np.percentile(zs, 90)) if len(zs) else None,
                invd_ratio_med=float(np.median(T["invd"][ok] / T["invd_stereo"][ok])) if ok.any() else None,
                upper_half_share_used=float((T["uv"][..., 1][used] < H / 2).mean()) if used.any() else None,
                res_px_med=float(np.median(T["res_sum"][used] / np.maximum(n_used[used], 1))) if used.any() else None)


def panel(img, T, f, label):
    M = int(T["M"])
    im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    e = T["edges"]
    e = e[(e[:, 0] // M).astype(int) == f]
    used = T["n_used"][f] > 0
    tracked = T["n_edge"][f] > 0
    for m in range(M):
        if not used[m]:
            continue
        tr = e[(e[:, 0].astype(int) == f * M + m) & (e[:, 6] > 0)]
        tr = tr[np.argsort(tr[:, 1])]
        pts = np.round(np.vstack([T["uv"][f, m], tr[:, 2:4]])).astype(np.int32)
        cv2.polylines(im, [pts.reshape(-1, 1, 2)], False, (60, 200, 60), 1, cv2.LINE_AA)
    for m in range(M):
        u, v = np.round(T["uv"][f, m]).astype(int)
        if used[m]:
            cv2.circle(im, (u, v), 3, (60, 220, 60), -1, cv2.LINE_AA)
        elif tracked[m]:
            cv2.drawMarker(im, (u, v), (40, 40, 230), cv2.MARKER_TILTED_CROSS, 7, 2)
        else:
            cv2.circle(im, (u, v), 1, (160, 160, 160), -1)
    txt = f"{label}  raw {int(T['raw_index'][f])}  t={T['t'][f] - T['t'][0]:.1f}s  used {used.sum()}/{tracked.sum()}"
    cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(im, txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def heat(runs, out, nx=8, ny=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W = max(float(T["uv"][..., 0].max()) for _, T in runs) + 1
    H = max(float(T["uv"][..., 1].max()) for _, T in runs) + 1
    titles = ["доля используемых точек", "отброшено фильтрами", "стерео-глубина, м (медиана)", "итог / стерео обр. глубина"]
    fig, axs = plt.subplots(len(runs), 4, figsize=(15, 2.9 * len(runs)), squeeze=False)
    for r, (lab, T) in enumerate(runs):
        cx = np.clip((T["uv"][..., 0] / W * nx).astype(int), 0, nx - 1)
        cy = np.clip((T["uv"][..., 1] / H * ny).astype(int), 0, ny - 1)
        tracked, used = T["n_edge"] > 0, T["n_used"] > 0
        ok = used & T["stereo_ok"] & (T["invd"] > 0)
        maps = [np.zeros((ny, nx)) for _ in range(4)]
        for y in range(ny):
            for x in range(nx):
                c = (cx == x) & (cy == y)
                maps[0][y, x] = (c & used).sum() / max(used.sum(), 1) * nx * ny     # 1 = uniform
                maps[1][y, x] = ((c & tracked & ~used).sum() / (c & tracked).sum()) if (c & tracked).sum() else np.nan
                zc = ok & c
                maps[2][y, x] = np.median(1 / T["invd_stereo"][zc]) if zc.sum() > 20 else np.nan
                maps[3][y, x] = np.median(T["invd"][zc] / T["invd_stereo"][zc]) if zc.sum() > 20 else np.nan
        for k, (m, cm, lim) in enumerate(zip(maps, ["viridis", "Reds", "viridis_r", "RdBu_r"],
                                             [(0, 3), (0, 0.5), (0, 15), (0.8, 1.2)])):
            im = axs[r, k].imshow(m, cmap=cm, vmin=lim[0], vmax=lim[1], extent=(0, W, H, 0))
            for y in range(ny):
                for x in range(nx):
                    if np.isfinite(m[y, x]):
                        axs[r, k].text((x + 0.5) * W / nx, (y + 0.5) * H / ny, f"{m[y, x]:.2f}" if k != 2 else f"{m[y, x]:.1f}",
                                       ha="center", va="center", fontsize=7, color="k" if k in (1, 3) else "w")
            axs[r, k].set_title(f"{lab}: {titles[k]}", fontsize=9)
            axs[r, k].set_xticks([]); axs[r, k].set_yticks([])
            fig.colorbar(im, ax=axs[r, k], fraction=0.035)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", help="dir with the left rectified images (tracks.npz frame_file names); without it only stats, heat, depth")
    ap.add_argument("--run", action="append", required=True, help="label=result dir with tracks.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-every", type=int, default=48)
    ap.add_argument("--n-png", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [(r.split("=", 1)[0], load(r.split("=", 1)[1])) for r in a.run]
    st = {lab: stats(T) for lab, T in runs}
    json.dump(st, open(f"{a.out}/stats.json", "w"), indent=1)
    print(json.dumps(st, indent=1), flush=True)
    # sampled raw frames present in every run
    heat(runs, f"{a.out}/heat.png")
    last = min(int(T["raw_index"][-1]) for _, T in runs)
    frames = []
    for raw in range(a.dump_every, last - a.dump_every, a.dump_every) if a.img else []:   # the very first frame has no history
        row = []
        for lab, T in runs:
            cand = np.where((T["raw_index"] >= raw) & (T["n_edge"] > 0).any(1))[0]
            if not len(cand) or T["raw_index"][cand[0]] - raw > 4 * int(T["stride"]):
                break
            f = int(cand[0])
            img = cv2.imread(f"{a.img}/{T['frame_file'][f]}", cv2.IMREAD_GRAYSCALE)
            row.append(panel(img, T, f, lab))
        if len(row) == len(runs):
            frames.append(np.hstack(row))
    for k, i in enumerate(np.linspace(0, len(frames) - 1, min(a.n_png, len(frames))).astype(int)):
        cv2.imwrite(f"{a.out}/tracks_{k}.png", frames[i])
    if frames:
        import imageio.v2 as imageio
        small = [cv2.cvtColor(cv2.resize(fr, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for fr in frames]
        imageio.mimsave(f"{a.out}/tracks.gif", small, duration=0.5, loop=0)
    # depth: stereo vs final for the used points, per variant
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for lab, T in runs:
        ok = (T["n_used"] > 0) & T["stereo_ok"] & (T["invd"] > 0)
        zs, r = 1 / T["invd_stereo"][ok], T["invd"][ok] / T["invd_stereo"][ok]
        axs[0].hist(zs, bins=np.linspace(0, 35, 71), histtype="step", label=lab, density=True)
        bins = np.linspace(0, 35, 15)
        idx = np.digitize(zs, bins)
        med = [np.median(r[idx == i]) if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins))]
        axs[1].plot((bins[1:] + bins[:-1]) / 2, med, "o-", label=lab)
    axs[0].set(xlabel="стерео-глубина используемых точек, м", ylabel="доля", title="за что цепляемся")
    axs[1].axhline(1, color="k", lw=0.8)
    axs[1].set(xlabel="стерео-глубина, м", ylabel="итоговая / стерео обратная глубина", title=">1: BA придвинул точки")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}/depth.png", dpi=110)
    print("track_viz:", len(frames), "frames ->", a.out, flush=True)


if __name__ == "__main__":
    main()
