from compare import *
from score import delta, align
from analyze_run import pairs
from scipy.spatial.transform import Rotation


def prefix(a, p):
    j, i = pairs(p[:, 0], a["gt"])
    y = a["gt"][i, 1:4]
    x = p[j, 1:4] + Rotation.from_quat(p[j, 4:]).apply(a["lever"])
    t = p[j, 0] - p[j[0], 0]
    sel = t < 100.0
    x0 = x[sel].mean(0)
    y0 = y[sel].mean(0)
    U, s, V = np.linalg.svd(np.einsum("ij,ik->jk", x[sel] - x0, y[sel] - y0))
    U[:, -1] *= np.sign(np.linalg.det(U @ V))
    dif = np.einsum("ij,jk->ik", x - x0, U @ V) + y0 - y
    return (
        np.sqrt(np.mean(np.sum(dif[~sel] ** 2, axis=1))),
        np.linalg.norm(dif[-1] - dif[0]),
        s,
    )


def run_test(mode):
    n = "rosario"
    a = load(n, mode)
    for tag, kw in [
        ("base", {}),
        ("ray", dict(turn=False)),
        ("turn", dict(ray=0.0)),
        ("combined", {}),
        ("freeze", dict(freeze=100.0)),
        ("span35", dict(span=0.35)),
        ("span60", dict(span=0.6)),
        ("span100", dict(span=1.0)),
        ("threshold25", dict(threshold=2.5)),
        ("threshold4", dict(threshold=4.0)),
    ]:
        p, y, h = replay(a, "balanced-tilt" if tag == "base" else "balanced-turn", **kw)
        scores, v = score(n, a, p, y)
        tail, drift, s = prefix(a, p)
        if tag == "combined":
            ref = p
        elif tag == "freeze":
            np.testing.assert_array_equal(
                p[p[:, 0] - p[0, 0] < 100], ref[p[:, 0] - p[0, 0] < 100]
            )
            assert np.ptp(h[h[:, 0] >= 100, -1]) == 0.0
        print(
            mode,
            tag,
            *np.round([scores["ape"], tail, drift, h[-1, -1] if len(h) else 0], 5),
            flush=True,
        )
        yield dict(
            mode=mode,
            tag=tag,
            ape=scores["ape"],
            rms_tail=tail,
            drift=drift,
            first=h[h[:, -1] != 0.0, 0][0] if len(h) and np.any(h[:, -1]) else None,
            gain=h[-1, -1] if len(h) else 0,
            condition=s[0] / s[2],
        )


if __name__ == "__main__":
    results = [q for m in ["main", "wide"] for q in run_test(m)]
    with open("frozen.csv", "w") as stream:
        w = csv.DictWriter(stream, results[0])
        w.writeheader()
        w.writerows(results)
