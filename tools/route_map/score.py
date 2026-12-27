import numpy as np
from tools.route_map.evaluate import align, matched, rmse, sensor


def metrics(tr, gt, lever, R, b):
    ids, y = matched(gt, tr[:, 0])
    x = sensor(tr[ids, 1:], lever)
    r, t = align(x, y)
    e = np.linalg.norm(np.einsum("ni,ij->nj", x, r) + t - y, axis=1)
    f = np.linalg.norm(np.einsum("ni,ij->nj", x, R) + b - y, axis=1)
    post = tr[ids, 0] > (tr[int(0.4 * len(tr)) - 1, 0] + 15)
    return dict(
        ape=rmse(e),
        count=len(e),
        p95=np.percentile(e, 95),
        fixed=rmse(f[post]) if post.any() else None,
        npost=int(post.sum()),
    )
