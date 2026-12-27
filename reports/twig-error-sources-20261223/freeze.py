"""One-off extraction of image measurements, geometry and separate evaluation data."""

from pathlib import Path
import cv2, numpy as np, sys

root = Path("../twig-region-ablation-20261223")
sys.path.insert(0, str(root))
from impulse import inertial
from reference import camera

src = Path("../twig-track-belief-20261223/inputs")
images = Path("../twig-scale-night-20261221/frames/m3ed")
cv2.setNumThreads(1)


def motion(n):
    a = dict(np.load(src / (n + ".npz")))
    z = dict(np.load(src / (n + "_imu.npz")))
    C, _ = inertial(z)
    v = np.load(root / "cache" / (n + "_blend.npz"))["density_0.75"]
    X = -np.einsum("nji,nj->ni", C[1:], v) * a["dt"][:, None]
    R = a["R"]
    T = X - np.einsum("nij,j->ni", R, a["lever"]) + a["lever"]
    return z["ts"], R, T


def match(A, B, u, v):
    # Direct anchor check, initialized at the sequential tracker endpoint.
    opt = dict(
        winSize=(13, 13),
        maxLevel=1,
        criteria=(3, 30, 0.01),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
    )
    x = np.ascontiguousarray(u, np.float32)
    y, status, err = cv2.calcOpticalFlowPyrLK(
        A, B, x, np.array(v, dtype="f", order="C", copy=True), **opt
    )
    back, ok, _ = cv2.calcOpticalFlowPyrLK(B, A, y, x.copy(), **opt)
    valid = (
        (status.ravel() > 0)
        & (ok.ravel() > 0)
        & (np.linalg.norm(back - x, axis=1) < 0.5)
        & (y >= 8).all(1)
        & (y < [632, 392]).all(1)
    )
    return np.where(valid[:, None], y, np.nan)


def clip(n):
    d = dict(np.load(src / (n + ".npz")))
    assert d["offset"] == 1.5
    ts, R, t = motion("m3ed")
    k = abs(ts - d["time"][0]).argmin()
    frames = np.arange(k, k + len(d["time"]))
    np.testing.assert_allclose(ts[frames], d["time"])
    np.testing.assert_allclose(np.load(images / "imu.npz")["clock"][frames], d["time"])
    S = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    read = lambda j, c: cv2.imread(str(images / f"{j:05d}-{c}.png"), 0)
    left = [read(j, 0) for j in frames]
    disp = []
    for im, j in zip(left, frames):
        z = S.compute(im, read(j, 1)) / 16.0
        disp.append(np.where(z > 0.5, z + 1.5, np.nan))
    disp = np.array(disp)
    p = d["points"]
    start = p[:, 0].astype(int)
    idx, j = d["obs"][:, :2].astype(int).T
    age = j - start[idx]
    o = np.full((len(p), 6, 2), np.nan)
    ok = age <= 5
    o[idx[ok], age[ok]] = d["obs"][ok, 2:4]
    o[:, 0] = p[:, 1:3]
    assert np.all(np.diff(np.isfinite(o[:, :, 0]).astype(int), axis=1) <= 0)
    x, y = p[:, 1:3].astype(int).T
    orig = np.nan_to_num(disp[start, y, x])
    print(n, "start match", np.mean(abs(orig - p[:, 3] * d["fxB"]) < 0.001), flush=True)
    rep = np.full((len(p), 4), np.nan)
    direct = np.full((len(p), 4, 2), np.nan)
    for b in np.unique(start):
        for a in range(1, 4):
            u = np.where((start == b) & np.isfinite(o[:, a, 0]))[0]
            if not len(u):
                continue
            v = o[u, a]
            x, y = np.rint(v).astype(int).T
            rep[u, a] = disp[b + a, y, x]
            direct[u, a] = match(left[b], left[b + a], o[u, 0], v)
    np.savez_compressed(
        "inputs/" + n,
        xy=o[:, :4],
        start=start,
        disparity=p[:, 3] * d["fxB"],
        main=p[:, 4].astype(bool),
        repeat=rep,
        direct=direct,
        K=d["K"],
        fb=d["fxB"],
        R=R[frames[:-1]],
        t=t[frames[:-1]],
    )
    r, g = camera(d)
    s, h = camera(d, False)
    np.savez_compressed(
        "inputs/" + n + "_eval",
        R=r.as_matrix(),
        p=g,
        Rs=s.as_matrix(),
        ps=h,
        future=o[:, 4:],
    )
    print(n, np.isfinite(rep).sum(0), np.isfinite(direct[:, :, 0]).sum(0), flush=True)


if __name__ == "__main__":
    for name in ["straight", "bend"]:
        clip(name)
    for name, packets in [("winter", [563, 769, 805]), ("summer", [599, 819, 859])]:
        _, R, t = motion(name)
        K = np.load(src / (name + ".npz"))["K"]
        for pkt in packets:
            z = np.load(src / f"{name}_{pkt}_10.npz")
            j = int(z["i"])
            np.savez_compressed(
                "inputs/" + str(pkt),
                o=z["ct"],
                K=K,
                R=R[j],
                t=t[j],
                fb=29.449032,
                ids=z["ids"],
            )
