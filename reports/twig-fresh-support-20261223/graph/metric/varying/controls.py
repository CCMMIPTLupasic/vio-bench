from local_scale import *


def split(est):
    t = np.linspace(-1, 1, len(est))
    trend = np.polyval(np.polyfit(t, est, 1), t)
    return dict(
        observed=est,
        trend=trend,
        residual=est - trend + est.mean(),
        reverse=est[::-1],
        half=np.repeat(
            [est[: len(est) // 2].mean(), est[len(est) // 2 :].mean()],
            [len(est) // 2, len(est) - len(est) // 2],
        ),
    )


def assess_mix(a, B, est, label):
    p = a["live"]
    rows = []
    for name, value in split(est).items():
        fac = multiplier(p, B, value, 0.1)
        rows.append(assess(a, fac, label + "_" + name))
    return rows


def controls():
    a = source()
    p = a["live"]
    n = len(p) - 1
    _, _, B = basis(n, 12)
    with open("blocks.csv") as f:
        rec = [
            r for r in csv.DictReader(f) if r["bins"] == "12" and r["source"] == "aux"
        ]
    est = np.array([float(r["affine"]) for r in rec])
    ref = np.array([float(r["ref"]) for r in rec])
    rows = assess_mix(a, B, est, "aux")
    W = np.linspace(1.0, -1.0, 12)
    for sign in (-1, 1):
        field = multiplier(p, B, est, 0.1)
        v = multiplier(p, B, 1 + sign * W * 0.01)
        v = 1 + (v - 1) * np.std(field) / np.std(v)
        rows.append(assess(a, v, "linear_" + str(sign)))
    for w in [0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0]:
        rows.append(assess(a, multiplier(p, B, est, w), "strength_" + str(w)))
    for k in range(len(est)):
        v = est.copy()
        v[k] = np.interp(k, np.delete(np.arange(12), k), np.delete(est, k))
        rows.append(assess(a, multiplier(p, B, v, 0.1), "omit_" + str(k)))
    save("controls", rows)
    for name, v in split(est).items():
        print(
            name,
            np.corrcoef(v, ref)[0, 1],
            np.corrcoef(split(est)["residual"], split(ref)["residual"])[0, 1],
        )
    q = corrected(p, multiplier(p, B, est, 0.1))
    np.savetxt("Tree-Tunnel-local.tum", q, fmt="%.12f")
    np.savetxt("Tree-Tunnel-base.tum", p, fmt="%.12f")
    oracle_field = oracle(a, B)
    gt = gt_interp(a)
    out = []
    errors = []
    for j, path in enumerate([p, q, corrected(p, oracle_field)]):
        errors.append(ev.norm(ev.align(path[:, 1:4], gt) - gt))
    for i, t in enumerate(p[:, 0]):
        out.append(
            dict(
                t=t,
                elapsed=t - p[0, 0],
                step=ev.norm(np.diff(p[:, 1:4], axis=0))[i] if i < n else 0,
                correct=multiplier(p, B, est, 0.1)[i] if i < n else 1,
                oracle=oracle_field[i] if i < n else 1,
                raw=errors[0][i],
                after=errors[1][i],
                fitted=errors[2][i],
            )
        )
    save("profile", out)


if __name__ == "__main__":
    controls()
