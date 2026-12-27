from features import *
from evaluate import basis, multiplier
from local_scale import samples, model


def apply(p, f):
    out = p.copy()
    out[1:, 1:4] = p[0, 1:4] + np.cumsum(
        np.diff(p[:, 1:4], axis=0) * f[:, None], axis=0
    )
    return out


def offline(p, b, d):
    x = samples(p, b["T"], b, d)
    n = len(p) - 1
    edges, c, B = basis(n, 12)
    estimate = [v["affine"] for v in model(x, edges)]
    return multiplier(p, B, estimate, 0.1)


def stream(p, b, d, h=84, stride=20):
    # Only observations with timestamps <= stop are available to update(). Hold its result through the next stride.
    signals = []
    for stop in range(h, len(p), stride):
        s = calc(*crop(p, b, d, stop - h, stop), detail=False)
        signals.append(dict(stop=stop, **s))
    out = {}
    for mode in ("past_mean", "difference", "past_slow"):
        f = np.ones(len(p) - 1)
        running = []
        for r in signals:
            if r["count"] < 20 or not 0.5 < r["affine"] < 1.5:
                continue
            k = r["affine"]
            running.append(k)
            avg = np.mean(running)
            if mode == "difference":
                avg = running[-2] if len(running) > 1 else k
            if mode == "past_slow":
                avg = np.mean(running[-5:])
            stop = r["stop"]
            f[stop : stop + stride] = 1 + np.clip(0.1 * (k / avg - 1), -0.02, 0.02)
        out[mode] = f
    return out, signals


def score(p, fac, name, a):
    path = apply(p, fac)
    r = ev.score(a, path)
    cnt, ape = ev.independent(a, path)
    assert r["paired"] == cnt
    np.testing.assert_allclose(ape, r["ape"], atol=1.0e-7)
    return dict(method=name, length=ev.norm(np.diff(path[:, 1:4], axis=0)).sum(), **r)


def run():
    p, b, d = inputs()
    signals, streamrows = stream(p, b, d)
    save("updates", streamrows)
    signals["baseline"] = np.ones(len(p) - 1)
    signals["offline"] = offline(p, b, d)
    np.testing.assert_allclose(
        signals["offline"],
        np.load(HERE.parent / "fields.npz")["aux_12_affine"],
        atol=1e-12,
    )
    result = []
    for end in (248, 496, 741):
        short = crop(p, b, d, 0, end)
        prefix, _ = stream(*short)
        prefix["offline"] = offline(*short)
        for k, f in prefix.items():
            ref = signals[k][:end]
            shift = ev.norm(apply(short[0], ref)[:, 1:4] - apply(short[0], f)[:, 1:4])
            if k != "offline":
                np.testing.assert_array_equal(f, ref)
            result.append(
                dict(
                    poses=end + 1,
                    method=k,
                    max_change_m=shift.max(),
                    last_change_m=shift[-1],
                )
            )
    save("prefix", result)
    with np.load(HERE.parent / "inputs/twig.npz") as inp:
        a = {k: inp[k] for k in ("gt", "lever", "live")}
    save("scores", [score(p, f, k, a) for k, f in signals.items()])
    print(open("scores.csv").read())


if __name__ == "__main__":
    run()
