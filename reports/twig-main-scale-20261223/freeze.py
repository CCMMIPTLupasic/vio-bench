from pathlib import Path
import cv2, json, zipfile, numpy as np
from scipy.spatial.transform import Rotation
from frames import ROOT, STRIDE, ZIPS
from rosario import Stereo
from tools.native_joint.uncertainty import local_depth_geometry
from tools.native_joint.short_scale import corners, measure
from tools.native_joint.packet_scale import track_rows
from tools.native_joint.motion_bias import integrate

cv2.setNumThreads(1)


def metadata(n, ids):
    if n == "terra":
        with zipfile.ZipFile(ROOT / (ZIPS[n] + ".zip")) as z:
            p = np.loadtxt(z.open("camera.txt"))[ids]
            gps = np.loadtxt(z.open("gps.csv"), delimiter=",")
            t = (
                np.loadtxt(z.open("timestamps.csv"), delimiter=",", usecols=0)[ids]
                * 1.0e-9
            )
            np.testing.assert_allclose(t, p[:, 0], rtol=0.0, atol=2.0e-6)
        lat, lon = gps[0, 1:3]
        pos = (
            np.column_stack(
                ((gps[:, 2] - lon) * np.cos(np.deg2rad(lat)), gps[:, 1] - lat)
            )
            * np.pi
            / 180
            * 6371000.0
        )
        gt = np.c_[gps[:, 0] * 1.0e-9, pos, np.zeros(len(pos))]
        f = 342.5251159667969
        K = np.array(
            [[f, 0.0, 407.8915100097656], [0.0, f, 221.78985595703125], [0.0, 0.0, 1.0]]
        )
        return dict(
            K=K,
            T=np.eye(4),
            fxB=f * 0.11989579701747963,
            gt=gt,
            lever=np.zeros(3),
            time=t,
            stamps=np.empty(0),
            rates=np.empty((0, 3)),
            visual=Rotation.from_quat(p[:, 4:8]).as_matrix(),
        )
    with np.load(f"data/{n}.npz") as z:
        a = {k: z[k] for k in ("K", "T", "gt", "lever")}
        t = z["main_head"][ids, 0]
        ok = (z["stamps"] >= t[0] - 0.2) & (z["stamps"] <= t[-1])
        a.update(
            stamps=z["stamps"][ok],
            rates=z["rates"][ok],
            time=t,
            fxB=41.4640317848221 if n == "rosario" else 17.045672186920026,
        )
    return a


def freeze(spec):
    n, start, count = spec.split(":")
    name = n + "-" + start
    root = Path("frames") / n
    runs = Path("runs") / name
    out = Path("windows") / name
    out.mkdir(exist_ok=True, parents=True)
    ids = int(start) + STRIDE[n] * np.arange(int(count))
    a = metadata(n, ids)
    fb = float(a["fxB"])
    if n == "rosario":
        with zipfile.ZipFile(ROOT / "overnight/rosario_dense.zip") as z:
            stereo = Stereo(a["K"], json.loads(z.read("metadata.json")), (376, 672))
    W = (
        a["visual"]
        if n == "terra"
        else integrate(a["time"], a["stamps"], a["rates"]).as_matrix() @ a["T"][:3, :3]
    )
    R = W[:-1].transpose(0, 2, 1) @ W[1:]
    history = {}
    maps = []
    lengths = []
    for frame in range(int(count)):
        left, right = [
            cv2.imread(str(root / f"{int(start) + frame:05d}-{side}.png"), -1)
            for side in range(2)
        ]
        if n == "rosario":
            depth = stereo.compute(left, right)
        else:
            y, x = np.indices(left.shape)
            depth = (
                right[
                    np.minimum((y + 1) // 3, right.shape[0] - 1),
                    np.minimum((x + 1) // 3, right.shape[1] - 1),
                ]
                / 4000.0
            )
        maps.append(depth)
        curr = corners(left, depth)
        if frame:
            tracks = np.vstack(
                [
                    track_rows(l[0], r[0], l[1], l[2], i, 1 - i)
                    for i, (l, r) in enumerate([(prev, curr), (curr, prev)])
                ]
            )
            lengths.append(measure(tracks, a["K"], fb, R[frame - 1], True))
        prev = curr
        if frame < 9 or frame % 2 == 0:
            continue
        k = frame - 9
        z = np.load(runs / f"{k:04d}.npz")
        q = z["queries"]
        # SuperPoint can deliver fewer than 100 points. Validate identities by frame.
        if k:
            np.testing.assert_array_equal(
                prevq[prevq[:, 0] >= 2, 1:], q[q[:, 0] < 8, 1:]
            )
        prevq = q
        pid = np.empty(len(q), dtype=int)
        for t0 in np.unique(q[:, 0]):
            which = q[:, 0] == t0
            assert which.sum() <= 100
            pid[which] = int(k + t0) * 100 + np.arange(which.sum())
        s = q[:, 0].astype(int)
        j, idx = np.where(z["vis"] & (np.arange(10)[:, None] > s))
        i = s[idx]
        src = q[idx, 1:]
        target = z["tracks"][j, idx]
        u, v = src.astype(int).T
        rho = np.array([maps[k + t][y, x] for t, x, y in zip(i, u, v)])
        ok = rho > 0
        i, j, src, target, rho, idx = [x[ok] for x in (i, j, src, target, rho, idx)]
        meta = np.empty(
            len(i), dtype=[(key, "i8") for key in ("point_id", "source", "target")]
        )
        meta["source"] = i
        meta["target"] = j
        meta["point_id"] = pid[idx]
        xy = np.full((len(i), 5, 2), np.nan)
        for h, (pid, t) in enumerate(zip(meta["point_id"], j + k)):
            history_list = history.setdefault((pid, t), [])
            history_list.append(target[h])
            xy[h, : len(history_list)] = history_list
        cnt = np.isfinite(xy[:, :, 0]).sum(1)
        d = np.nan_to_num(xy - np.nanmean(xy, 1, keepdims=True))
        C = (
            np.eye(2)
            + np.einsum("nki,nkj->nij", d, d) / np.maximum(cnt - 1, 1)[:, None, None]
        )
        pm = np.zeros(len(j))
        rm = pm.copy()
        extra = pm.copy()
        grad = np.zeros((len(j), 2))
        for t in np.unique(j):
            dep = maps[k + t]
            prec = (dep > 0) * (fb / 0.5) ** 2
            yx = target[j == t]
            grad[j == t], extra[j == t], _ = local_depth_geometry(
                dep, prec, yx, C[j == t]
            )
            u, v = np.rint(yx).astype(int).T
            use = (yx >= 0).all(1) & (u < dep.shape[1]) & (v < dep.shape[0])
            pick = np.flatnonzero(j == t)[use]
            rm[pick] = dep[v[use], u[use]]
            pm[pick] = prec[v[use], u[use]]
        np.savez_compressed(
            out / f"{k}.npz",
            meta=meta,
            src=src,
            rho=rho,
            coords=xy,
            count=cnt,
            depth=rm,
            precision=pm,
            gradient=grad,
            extra=extra,
        )
    a["cal"] = np.array(lengths)
    np.savez_compressed("inputs/" + name, **a)
    print(name, len(lengths), int((a["cal"][:, 1] > 0).sum()), flush=True)


if __name__ == "__main__":
    Path("inputs").mkdir(exist_ok=True)
    import sys

    for spec in Path("clips.txt").read_text().split():
        if not sys.argv[1:] or spec.split(":")[0] in sys.argv[1:]:
            freeze(spec)
