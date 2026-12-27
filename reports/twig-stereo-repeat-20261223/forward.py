"""Extra Tree Tunnel observations available before each anchor is published."""

from backwards import inputs, cv2, Path, np


def generate():
    z, t, o, s = inputs("m3ed")
    clock = z["main_head"][:, 0]
    np.testing.assert_allclose(clock[: len(t)], t, atol=1.0e-6, rtol=0.0)
    path = Path("../twig-scale-night-20261221/frames/m3ed")
    np.testing.assert_allclose(
        np.load(path / "imu.npz")["clock"][: len(clock)], clock, atol=1.0e-6, rtol=0.0
    )
    st = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=128,
        blockSize=5,
        P1=200,
        P2=800,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=2,
    )
    opt = dict(winSize=(17, 17), maxLevel=3, criteria=(3, 30, 0.01))
    order = np.argsort(s, kind="stable")
    data = []
    buf = {}
    depth = {}
    for k in range(len(t)):
        for j in range(k, k + 9):
            if j in buf:
                continue
            buf[j] = cv2.imread(str(path / f"{j:05d}-0.png"), 0)
            if j % 2 == 0:
                d = (
                    st.compute(buf[j], cv2.imread(str(path / f"{j:05d}-1.png"), 0))
                    / 16.0
                )
                depth[j] = np.where(d > 0.5, d + 1.5, 0.0)
        idx = order[np.searchsorted(s[order], k) : np.searchsorted(s[order], k + 1)]
        _, first = np.unique(o[idx, 2:4], axis=0, return_index=True)
        idx = idx[first]
        xy = o[idx, 2:4].astype(np.float32)
        for j in range(k + 1, k + 9):
            if len(idx) < 6:
                break
            a, ok, _ = cv2.calcOpticalFlowPyrLK(buf[j - 1], buf[j], xy, None, **opt)
            b, good, _ = cv2.calcOpticalFlowPyrLK(
                buf[j],
                buf[j - 1],
                a,
                xy.copy(),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                **opt,
            )
            keep = (
                (ok[:, 0] > 0)
                & (good[:, 0] > 0)
                & (np.linalg.norm(b - xy, axis=1) < 0.5)
                & (a >= 13).all(1)
                & (a < [627, 387]).all(1)
            )
            idx = idx[keep]
            xy = a[keep]
            if j % 2 == 0 and len(idx):
                x, y = np.rint(xy).astype(int).T
                data.append(np.c_[idx, np.full(len(idx), j), xy, depth[j][y, x]])
        buf.pop(k)
        depth.pop(k, None)
    r = np.vstack(data)
    np.savez_compressed(
        "backward/forward",
        ix=r[:, 0].astype(np.int32),
        target=r[:, 1].astype(np.int16),
        xy=r[:, 2:4].astype(np.float32),
        d=r[:, 4].astype(np.float32),
    )
    print(len(r))


if __name__ == "__main__":
    generate()
