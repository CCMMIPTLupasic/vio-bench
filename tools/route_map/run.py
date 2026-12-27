import numpy as np


def inputs(name):
    z = dict(np.load(name + ".npz"))
    c = np.load(name + "_cam.npz")
    tr = np.loadtxt(name + "_balancedpace.txt")[:, :8]
    ts = z["ns"] * 1e-9
    idx = z["ids"] - c["ids"][0]
    assert np.all(np.abs(ts[idx < len(tr)] - tr[idx[idx < len(tr)], 0]) < 2e-6)
    xy = np.split(z["rows"], z["cuts"][1:-1])
    des = np.split(z["des"], z["cuts"][1:-1])
    return c["K"], c["T"], tr, ts, idx, xy, des
