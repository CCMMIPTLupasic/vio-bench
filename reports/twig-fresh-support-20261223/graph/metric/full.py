"""Frozen full-route TWIG trajectory, existing stereo tracks over eight nonoverlapping windows."""

from metric import *
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("observer_metric", EXT / "observer" / "ape_metric.py")
ev = module_from_spec(spec)
spec.loader.exec_module(ev)


def full():
    a = dict(np.load(EXT / "observer/data/m3ed.npz"))
    path = a["live"]
    T = a["T"]
    body = Rotation.from_quat(path[:, 4:])
    q = path[:, 1:4] + body.apply(T[:3, 3])
    cam = body * Rotation.from_matrix(T[:3, :3])
    all_samples = []
    clips = []
    for s in ("new1", "new2", "test", "fresh2", "first", "confirm", "second", "fresh"):
        src = HERE / s if s.startswith("new") else ROOT / s
        b = dict(np.load(src / "inputs/m3ed.npz"))
        ix = np.searchsorted(path[:, 0].round(6), b["time"].round(6))
        assert float(b["offset"]) == 1.5
        np.testing.assert_allclose(path[ix, 0], b["time"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(T, b["T"])
        ds = np.load((src if s.startswith("new") else EXT / s) / "samples/m3ed.npz")[
            "d"
        ]
        x, y, track, _ = auxiliary(b, q[ix], cam[ix], b["time"], ds)
        use = x > 4
        all_samples.append((x[use], y[use], track[use] + 1000000 * len(clips)))
        factor, bias, N = robust(*all_samples[-1], True)
        clips.append(
            dict(series=s, begin=ix[0], end=ix[-1], factor=factor, bias=bias, N=N)
        )
    save("full_blocks", clips)
    combined = lambda blocks: tuple(np.concatenate(k) for k in zip(*blocks))
    factors = {"base": np.ones(len(path) - 1)}
    for affine in (False, True):
        factor, _, _ = robust(*combined(all_samples), affine)
        factors["affine" if affine else "proportional"] = np.full(len(path) - 1, factor)
    past = np.ones(len(path) - 1)
    for i, clip in enumerate(clips):
        past[clip["end"] :] = robust(*combined(all_samples[: i + 1]), True)[0]
    factors["past"] = past
    out = []
    for key, fac in factors.items():
        p = path.copy()
        p[1:, 1:4] = p[0, 1:4] + np.cumsum(
            np.diff(path[:, 1:4], axis=0) * fac[:, None], axis=0
        )
        r = ev.score(a, p)
        cnt, v = ev.independent(a, p)
        np.testing.assert_allclose(r["ape"], v, atol=1e-6)
        assert r["paired"] == cnt
        if key == "base":
            np.testing.assert_allclose(v, 1.286, atol=0.001)
        out.append(dict(mode=key, final=fac[-1], **r))
    save("full", out)


if __name__ == "__main__":
    full()
