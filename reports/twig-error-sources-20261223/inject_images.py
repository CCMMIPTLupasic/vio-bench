"""Generate counterfactual endpoints and query actual pixels again."""

from freeze import images, match, cv2, np
from model import batch, project

for name in ["straight", "bend"]:
    a = dict(np.load("inputs/" + name + ".npz"))
    z = batch(a, 3)
    p, J, D = project(z["q"], z["t"], z["d"], z["K"], z["fb"])
    rng = np.random.default_rng(42)
    # A missing pixel of initial disparity vs a drift with the same residual.
    sign = rng.choice([-1.0, 1.0], size=len(p))
    for suffix, factor in [("", 1.0), ("_small", 0.25)]:
        shift = factor * sign
        p2, _, D2 = project(z["q"], z["t"], z["d"] + shift, z["K"], z["fb"])
        y = z["y"] + p - p2
        valid = (
            (D > 0.2)
            & (D2 > 0.2)
            & (y >= 12).all(1)
            & (y < [628, 388]).all(1)
            & (z["d"] + shift > 1.0)
        )
        read = lambda j, c: cv2.imread(str(images / f"{j:05d}-{c}.png"), 0)
        k = {"straight": 454, "bend": 702}[name]
        direct = np.full_like(y, np.nan)
        stereo = cv2.StereoSGBM_create(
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
        path = np.full((len(y), 3), np.nan)
        for b in np.unique(z["b"]):
            ix = np.flatnonzero(valid & (z["b"] == b))
            if not len(ix):
                continue
            A, B = read(k + b, 0), read(k + b + 3, 0)
            direct[ix] = match(A, B, z["u"][ix], y[ix])
            for j in (1, 2, 3):
                xy = a["xy"][z["ids"][ix], j] + (y[ix] - z["y"][ix]) * (j / 3)
                u, v = np.rint(xy).astype(int).T
                inview = (u >= 0) & (u < 640) & (v >= 0) & (v < 400)
                dis = (
                    stereo.compute(read(k + b + j, 0), read(k + b + j, 1))[
                        v[inview], u[inview]
                    ]
                    / 16.0
                )
                path[ix[inview], j - 1] = np.where(dis > 0.5, dis + 1.5, np.nan)
        np.savez_compressed(
            "inputs/" + name + "_inject" + suffix,
            shift=shift,
            y=y,
            valid=valid,
            direct=direct,
            last=path[:, 2],
            path=path,
        )
