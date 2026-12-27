"""One-pair inverse depth update. LiDAR is loaded only for scoring."""

import numpy as np
from tree import predict
from pipeline import save, load
from belief import modes, norm


def estimates():
    features, d, dest = predict("straight")
    a = load("m3ed")
    k = dict(np.load("bank/m3ed.npz"))
    pick = np.load("bank/m3ed_pick.npy")
    ts = np.load("inputs/m3ed_imu.npz")["ts"]
    idx = abs(ts[:, None] - d["time"]).argmin(0)
    K = d["K"]
    pp = K[:2, 2]
    f = np.diag(K)[:2]
    pts = d["points"]
    rows = []
    for r in features:
        u = r["id"]
        i = idx[r["frame"]]
        t = modes(a, k, i, pick[i])[0]
        q = a["R"][i] @ np.r_[(pts[u, 1:3] - pp) / f, 1.0]
        v = dest[u, 1] - pp
        A = t[:2] * f - t[2] * v
        b = q[2] * v - q[:2] * f
        rho = pts[u, 3]
        weight = A @ A
        proposal = A @ b / max(weight, 1e-10)
        # 0.5 px disparity prior and 1 px image noise.
        precision = (d["fxB"] / 0.5) ** 2
        update = (rho * precision + A @ b) / (precision + weight)
        # A large normalized innovation may also indicate a failed match.
        innovation2 = (proposal - rho) ** 2 / (
            1 / precision + 1 / max(weight, 1e-10)
        ) + r["cross"] ** 2
        guarded = 1 / update if update > 0 and innovation2 <= 5.99 else 1 / rho
        rows.append(
            dict(
                guarded=guarded,
                id=u,
                frame=r["frame"],
                zone=r["zone"],
                stereo=1 / rho,
                updated=1 / update if update > 0 else 1 / rho,
                proposed=1 / proposal if proposal > 0 else np.nan,
                innovation=(proposal - rho) * d["fxB"],
                cross=r["cross"],
                along=r["along"],
                area=r["area"],
            )
        )
    return rows


if __name__ == "__main__":
    rows = estimates()
    z = np.load("inputs/lidar.npz")
    D = z["patch"].astype(float)
    stable = ((D > 0).sum(1) >= 5) & (
        D.max(1) < 1.1 * np.where(D > 0, D, np.inf).min(1)
    )
    depth = dict(
        zip(
            z["ids"][stable],
            np.nanmedian(np.where(D[stable] > 0, D[stable], np.nan), 1),
        )
    )
    use = [
        dict(**r, truth=1.0 / depth[r["id"]])
        for r in rows
        if 0.025 < depth.get(r["id"], 0) < 1
    ]
    save("lidar", use)
    out = []
    for zone in ["all", "road", "other", "trees", "low"]:
        subset = [r for r in use if zone == "all" or r["zone"] == zone]
        if not subset:
            continue
        for model in ["stereo", "updated", "guarded", "proposed"]:
            e = np.array([abs(r[model] / r["truth"] - 1) for r in subset])
            out.append(
                dict(
                    zone=zone,
                    model=model,
                    N=len(e),
                    finite=np.isfinite(e).sum(),
                    median=np.nanmedian(e),
                    p90=np.nanpercentile(e, 90),
                    over10=np.sum(e > 0.1),
                )
            )
    save("depth", out)
