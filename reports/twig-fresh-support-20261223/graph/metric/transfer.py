from full import *


def centered(p):
    return p - p.mean(0)


def run():
    a = dict(np.load(EXT / "observer/data/m3ed.npz"))
    path = a["live"]
    T = a["T"]
    body = Rotation.from_quat(path[:, 4:])
    q = path[:, 1:4] + body.apply(T[:3, 3])
    cam = body * Rotation.from_matrix(T[:3, :3])
    windows = []
    basis = []
    for s in ("new1", "new2", "test", "fresh2", "first", "confirm", "second", "fresh"):
        src = HERE / s if s.startswith("new") else ROOT / s
        b = dict(np.load(src / "inputs/m3ed.npz"))
        ix = np.searchsorted(path[:, 0].round(6), b["time"].round(6))
        ds = np.load((src if s.startswith("new") else EXT / s) / "samples/m3ed.npz")[
            "d"
        ]
        P = np.load(
            src / "m3ed-result.npz"
            if s.startswith("new")
            else HERE.parent / "controls" / (s + "-m3ed-same_weight.npz")
        )
        clock = P["clock"]
        index = np.searchsorted(b["time"], clock)
        jj = ix[index]
        qp = q[jj]
        g = cam[jj]
        gyro = integrate(b["time"], b["stamps"], b["rates"]) * Rotation.from_matrix(
            T[:3, :3]
        )
        gyro = gyro[index]
        # Align the global reference axes at the start without using any reference poses.
        Q = P["q"]
        rot = g[0] * gyro[0].inv()
        scenarios = [
            ("twig", qp, g),
            ("twig_gyro", qp, rot * gyro),
            ("graph", rot.apply(Q), rot * gyro),
            ("graph_twig_rot", rot.apply(Q), g),
        ]
        for label, p, R in scenarios:
            x, y, id0, _ = auxiliary(b, p, R, clock, ds)
            mask = x > 4
            k, offset, count = robust(x[mask], y[mask], id0[mask], True)
            ape, _, oracle = score(p, P["gt"], clock)
            windows.append(
                dict(
                    series=s,
                    source=label,
                    estimated=k,
                    optimal=oracle,
                    bias=offset,
                    ape=ape,
                    after=score(k * p, P["gt"], clock)[0],
                    transfer=k * rms(centered(p)) / rms(centered(qp)),
                )
            )
    save("transfer", windows)
    J, I = ev.pairs(path[:, 0], a["gt"])
    gt = a["gt"][I, 1:4]
    aligned = align(path[J, 1:4], gt)
    oracle = (centered(gt) * centered(aligned)).sum() / (centered(aligned) ** 2).sum()
    for key in ["base", "oracle"] + [s[0] for s in scenarios]:
        k = (
            1
            if key == "base"
            else oracle
            if key == "oracle"
            else np.median([w["transfer"] for w in windows if w["source"] == key])
        )
        v = path.copy()
        v[:, 1:4] = path[0, 1:4] + (v[:, 1:4] - path[0, 1:4]) * k
        r = ev.score(a, v)
        basis.append(dict(source=key, factor=k, **r))
    save("transfer_summary", basis)


if __name__ == "__main__":
    run()
