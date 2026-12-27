import numpy as np
from repeat import integrate, Rotation, packet, NAMES
from concurrent.futures import ProcessPoolExecutor

ROUTES = [
    "m3ed",
    "klt-ponds",
    "klt-long",
    "klt-sand",
    "klt-spot_easy",
    "klt-spot_hard",
    "klt-m3ed",
]


def build(n):
    z = np.load("data/" + n + ".npz")
    o = z["obs"].astype(float)
    st = z["stamps"]
    if n == "m3ed":
        t = z["main_native"][:, 0]
        keys = z["keys"]
        cuts = z["cuts"]
        stereo = np.load("data/stereo.npz")
    else:
        t = z["init"][:, 0]
        cuts = np.r_[0, z["cut"]]
        keys = np.arange(len(cuts) - 1) * 2
        stereo = z
    fb = float(stereo["fb"])
    dt = stereo["target"]
    ok = np.flatnonzero((t >= st[0]) & (t <= st[-1] + 0.04))
    lo, hi = ok[0], ok[-1] + 1
    R = integrate(t[lo:hi], st, z["rates"]) * Rotation.from_matrix(z["T"][:3, :3])
    delta = np.zeros((len(o), len(NAMES)))
    check = stereo["check"]
    for k, i, j in zip(keys, cuts[:-1], cuts[1:]):
        if k < lo or k + 2 >= hi or i == j:
            continue
        assert np.max(check[i:j]) < 1.0e-4
        delta[i:j] = packet(o[i:j], dt[i:j], fb, z["K"], R[k - lo : k - lo + 3])
    assert np.isfinite(delta).all()
    np.save("offsets/" + n, delta)
    print(n, len(o), np.mean(abs(delta), axis=0), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, ROUTES))
