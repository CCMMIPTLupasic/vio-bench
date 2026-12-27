from winter import norm, save
from scipy.spatial import cKDTree
import numpy as np

rows = []
for pkt in (769, 805):
    a = np.load(f"inputs/winter{pkt}.npz")
    o = a["ct"]
    z = np.load(f"ct{pkt}.npz")
    dist, idx = cKDTree(o[:, :2]).query(o[:, :2], k=len(o))
    for sep in (0, 5, 10):
        gap = np.full(len(o), np.nan)
        for i in range(len(o)):
            ix = idx[i, (dist[i] <= 40) & (dist[i] >= sep) & (idx[i] != i)]
            if len(ix) >= 5:
                gap[i] = norm(z["motion"][i] - np.median(z["motion"][ix[:5]], axis=0))
        for label, q in [
            ("inside", z["margin"] > 12),
            ("edge", abs(z["margin"]) <= 12),
            ("outside", z["margin"] < -12),
        ]:
            m = q & (gap <= 1)
            rows.append(
                dict(
                    pkt=pkt,
                    zone=label,
                    sep=sep,
                    N=q.sum(),
                    available=(q & np.isfinite(gap)).sum(),
                    close1=(q & (dist[:, 1] < 1)).sum(),
                    close3=(q & (dist[:, 1] < 3)).sum(),
                    coherent=m.sum(),
                    over3=(m & (z["residual"] > 3)).sum(),
                )
            )
save("diversity", rows)
