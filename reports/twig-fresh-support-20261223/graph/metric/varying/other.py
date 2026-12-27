"""Secondary check on saved KLT observer runs, not on the full CT3 pipeline."""

from controls import *
from metric import ROOT, cases


def prepare(n):
    src = EXT / "observer" / "data" / ("klt-" + n + ".npz")
    target = HERE / "inputs" / ("test-" + n + ".npz")
    if target.exists():
        return dict(np.load(target))
    with np.load(src) as inp:
        a = {k: inp[k] for k in ("T", "live", "gt")}
    a["lever"] = np.zeros(3)
    p = a["live"]
    blocks = []
    for s, k in cases():
        if k != n:
            continue
        d = dict(np.load(ROOT / s / "inputs" / (n + ".npz")))
        ds = np.load(EXT / s / "samples" / (n + ".npz"))["d"]
        ix = np.searchsorted(p[:, 0].round(6), d["time"].round(6))
        np.testing.assert_allclose(p[ix, 0], d["time"], rtol=0, atol=1.0e-6)
        np.testing.assert_allclose(a["T"], d["T"])
        R = Rotation.from_quat(p[ix, 4:])
        q = p[ix, 1:4] + R.apply(a["T"][:3, 3])
        cam = R * Rotation.from_matrix(a["T"][:3, :3])
        x, y, id0, _ = auxiliary(d, q, cam, d["time"], ds)
        use = x > 4
        k, b, N = robust(x[use], y[use], id0[use], True)
        blocks.append([ix[0], ix[-1], float(d["offset"]), k, b, N])
    a["blocks"] = np.array(sorted(blocks))
    np.savez_compressed(target, **a)
    return a


def run():
    rows = []
    details = []
    for n in ("m3ed", "sand", "ponds", "long", "spot_easy", "spot_hard"):
        a = prepare(n)
        p = a["live"]
        blocks = a["blocks"]
        centers = blocks[:, :2].mean(1)
        B = np.stack(
            [
                np.interp(np.arange(len(p) - 1) + 0.5, centers, row)
                for row in np.eye(len(centers))
            ],
            1,
        )
        baseline = ev.score(a, p)
        for l, r, offset, k, b, N in blocks:
            details.append(
                dict(route=n, start=l, finish=r, offset=offset, factor=k, bias=b, N=N)
            )
        for mode, est in split(blocks[:, 3]).items():
            f = multiplier(p, B, est, 0.1)
            path = corrected(p, f)
            val = ev.score(a, path)
            cnt, err = ev.independent(a, path)
            np.testing.assert_allclose(val["ape"], err, atol=1e-7)
            assert cnt == val["paired"] == baseline["paired"]
            rows.append(
                dict(
                    route=n,
                    mode=mode,
                    n=len(centers),
                    base=baseline["ape"],
                    gain=100 * (1 - err / baseline["ape"]),
                    **val,
                )
            )
    save("other", rows)
    save("other_windows", details)


if __name__ == "__main__":
    run()
