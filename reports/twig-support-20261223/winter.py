import numpy as np, cv2, csv
from scipy.spatial import cKDTree

# Diagnostic polygons from the 15 Dec FoMo analysis, used after all predictions.
POLYGONS = {
    769: [
        [150, 405],
        [226, 301],
        [268, 260],
        [289, 236],
        [340, 235],
        [353, 209],
        [381, 211],
        [392, 202],
        [406, 213],
        [444, 209],
        [466, 229],
        [494, 229],
        [642, 342],
        [642, 405],
    ],
    805: [
        [154, 405],
        [221, 298],
        [268, 263],
        [301, 232],
        [339, 232],
        [346, 209],
        [361, 209],
        [368, 200],
        [381, 211],
        [413, 212],
        [434, 229],
        [469, 231],
        [641, 346],
        [641, 405],
    ],
}


def save(name, rows):
    with open(name + ".csv", "w") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rays(o, K, R):
    return np.c_[(o[:, :2] - K[:2, 2]) / np.diag(K)[:2], np.ones(len(o))] @ R.T


def project(o, K, R, t):
    v = rays(o, K, R) + t * o[:, 4, None]
    return v[:, :2] / v[:, 2:] * np.diag(K)[:2] + K[:2, 2]


def fit(o, K, R, init=None):
    src = rays(o, K, R)
    f = np.diag(K)[:2]
    v = o[:, 2:4] - K[:2, 2]
    A = np.empty((len(o), 2, 3))
    A[:, :, :2] = np.diag(f)
    A[:, :, 2] = -v
    y = v * src[:, 2:] - src[:, :2] * f
    A *= o[:, 4, None, None]
    t = np.zeros(3) if init is None else init.copy()
    for _ in range(12):
        e = norm(A @ t - y)
        w = 1 / (1 + (e / 1.5) ** 2)
        t = np.linalg.solve(
            np.einsum("nij,nik,n->jk", A, A, w), np.einsum("nij,ni,n->j", A, y, w)
        )
    return t


def analyze(pkt):
    a = np.load(f"inputs/winter{pkt}.npz")
    K, R, L = a["K"], a["R"], a["lever"]

    def step(t):
        return norm(R @ L + t - L)

    ct, lk = a["ct"], a["klt"]
    results = []
    for name, o in [("ct", ct), ("klt", lk)]:
        dist, idx = cKDTree(o[:, :2]).query(o[:, :2], k=6)
        flow = o[:, 2:4] - o[:, :2]
        nbr = idx[:, 1:]
        gap = norm(flow - np.median(flow[nbr], axis=1))
        close = dist[:, -1] <= 40
        d, j = cKDTree(lk[:, :2]).query(o[:, :2])
        local = norm(flow - (lk[j, 2:4] - lk[j, :2]))
        t = fit(o, K, R)
        # Compare with the other half of the short tracks even for KLT itself.
        pred = np.zeros_like(flow)
        for k in range(2):
            sub = (np.arange(len(o)) % 2) == k
            pred[sub] = project(o[sub], K, R, fit(lk[1 - k :: 2], K, R))
        error = norm(o[:, 2:4] - pred)
        shift = norm(pred - o[:, :2])
        margin = np.array(
            [
                cv2.pointPolygonTest(np.array(POLYGONS[pkt], np.int32), tuple(p), True)
                for p in o[:, 2:4]
            ]
        )
        near = d <= 20
        print(
            pkt,
            name,
            "ref",
            round(float(a["truth"]), 4),
            "fit",
            round(step(t), 4),
            "half KLT",
            [round(step(fit(lk[k::2], K, R)), 4) for k in range(2)],
        )
        for label, mask in [
            ("inside", margin > 12),
            ("edge", abs(margin) <= 12),
            ("outside", margin < -12),
        ]:
            if not mask.any():
                continue
            u = mask & close
            v = mask & near
            both = u & (gap <= 1)
            row = dict(
                packet=pkt,
                tracker=name,
                zone=label,
                n=mask.sum(),
                gt=float(a["truth"]),
                whole_step=step(t),
                zone_step=step(fit(o[mask], K, R)) if mask.sum() >= 10 else np.nan,
                motion=np.median(norm(flow[mask])),
                expected=np.median(shift[mask]),
                residual=np.median(error[mask]),
                neighbors=u.sum(),
                local_gap=np.median(gap[u]) if u.any() else np.nan,
                coherent=both.sum(),
                coherent_bad=(both & (error > 3)).sum(),
                klt_close=v.sum(),
                klt_gap=np.median(local[v]) if v.any() and name == "ct" else np.nan,
            )
            print(label, *(round(float(x), 3) for x in list(row.values())[3:]))
            results.append(row)
        np.savez_compressed(
            f"{name}{pkt}.npz",
            motion=flow,
            pred=pred,
            expected=shift,
            residual=error,
            margin=margin,
            local_gap=gap,
            close=close,
        )
    return results


if __name__ == "__main__":
    save("winter", analyze(769) + analyze(805))
