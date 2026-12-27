"""Generate offline labels at reference poses using the same residual as TWIG."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from unittest.mock import patch
import experiment as ex
from tools.native_joint.likelihood import frame
from concurrent.futures import ProcessPoolExecutor

ROUTES = ["m3ed", "klt-ponds", "klt-long", "klt-sand", "klt-spot_easy", "klt-spot_hard"]


def collect(n):
    a, _ = ex.inputs(n)
    t = a["init" if n.startswith("klt") else "native"][:, 0]
    g, T, K = a["gt"], a["T"], a["K"]
    q = Slerp(g[:, 0], Rotation.from_quat(g[:, 4:]))(t.clip(g[0, 0], g[-1, 0]))
    p = np.column_stack([np.interp(t, g[:, 0], x) for x in g[:, 1:4].T])
    ref = np.c_[t, p, q.as_quat()]
    blocks = []
    original = ex.Audit.__call__

    def record(self, packet, rows, keep, z):
        k = t.searchsorted(packet[0, 0])
        assert np.all(t[k : k + 3] == packet[:, 0])
        if t[k] >= g[0, 0] and t[k + 2] <= g[-1, 0]:
            r, _, A, _ = ex.joint_packet._vision(ref[k : k + 3], z, K, T, 1.0)
            e = (frame(A) @ r[:, :, None])[:, :, 0]
            blocks.append(
                np.c_[
                    e,
                    z[:, 7:13],
                    z[:, 13],
                    np.full(len(e), k),
                    np.linalg.norm(A, axis=1),
                    z[:, :2],
                    z[:, 2:6],
                ]
            )
        original(self, packet, rows, keep, z)

    with patch.object(ex.Audit, "__call__", record):
        ex.task((n, ["base"], "audit"))
    x = np.vstack(blocks)
    assert np.isfinite(x).all()
    np.save("labels/" + n, x)
    print(
        n,
        x.shape,
        np.percentile(abs(x[:, :2]), [50, 90, 99], axis=0).round(2).tolist(),
        x[:, :2].mean(0).round(2),
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(collect, ROUTES))
