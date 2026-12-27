"""Causal feature extraction. Pass only a time slice ending at the reported timestamp."""

from pathlib import Path
import numpy as np
import sys, csv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import Rotation, auxiliary, robust, ev, EXT
from metric import ROOT, cases
from support import support


def save(name, rows):
    with open(HERE / (name + ".csv"), "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs(route="m3ed", series="full"):
    full = series == "full"
    root = HERE.parent / "inputs" if full else ROOT / series / "inputs"
    with np.load(root / (route + ".npz")) as raw:
        b = {
            k: raw[k]
            for k in (
                "K",
                "T",
                "fxB",
                "time",
                "offset",
                "points",
                "obs",
                "rates",
                "stamps",
            )
        }
    with np.load(
        HERE.parent / "inputs" / ("twig.npz" if full else "test-" + route + ".npz")
    ) as f:
        p = f["live"]
        np.testing.assert_allclose(f["T"], b["T"])
    idx = p[:, 0].round(6).searchsorted(b["time"].round(6))
    p = p[idx]
    np.testing.assert_allclose(p[:, 0], b["time"], rtol=0, atol=1.0e-6)
    assert float(b["offset"]) == (0 if route.startswith("spot") else 1.5)
    ds = np.load(
        root / "stereo.npz" if full else EXT / series / "samples" / (route + ".npz")
    )["d"]
    assert np.all(np.diff(b["obs"][:, 1]) >= 0) and np.all(
        np.diff(b["points"][:, 0]) >= 0
    )
    return p, b, ds


def crop(p, b, ds, lo, hi):
    P, o = b["points"], b["obs"]
    l, r = np.searchsorted(P[:, 0], [lo, hi + 1])
    i, j = np.searchsorted(o[:, 1], [lo + 1, hi + 1])
    sel = (o[i:j, 0] >= l) & (o[i:j, 0] < r)
    S = P[l:r].copy()
    S[:, 0] -= lo
    O = o[i:j][sel].copy()
    O[:, 0] -= l
    O[:, 1] -= lo
    t = b["time"][lo : hi + 1]
    ix = max(0, b["stamps"].searchsorted(t[0], side="right") - 1)
    end = b["stamps"].searchsorted(t[-1], side="right")
    block = dict(
        points=S,
        obs=O,
        time=t,
        stamps=b["stamps"][ix:end],
        rates=b["rates"][ix:end],
        **{k: b[k] for k in ("T", "K", "offset", "fxB")},
    )
    return p[lo : hi + 1], block, ds[i:j][sel]


def calc(p, b, ds, detail=True):
    T = b["T"]
    P = b["points"]
    o = b["obs"]
    assert max(o[:, 1]) <= len(p) - 1 and b["stamps"][-1] <= b["time"][-1]
    R = Rotation.from_quat(p[:, 4:])
    q = p[:, 1:4] + R.apply(T[:3, 3])
    cam = R * Rotation.from_matrix(T[:3, :3])
    x, y, tr, _ = auxiliary(b, q, cam, b["time"], ds)
    u = x > 4
    k, bias, count = robust(x[u], y[u], tr[u], True)
    result = dict(affine=k, bias=bias, count=count)
    if not detail:
        return result
    result.update(prop=robust(x[u], y[u], tr[u])[0])
    ids, t = o[:, :2].astype(int).T
    birth = P[ids, 0].astype(int)
    age = t - birth
    # Fixed observation age avoids censoring differences between the beginning and the end.
    eligible = (P[:, 0] + 6 < len(p)) & (P[:, 4] == 0)
    observed = eligible[ids]
    D = P[:, 3] * float(b["fxB"])
    active = eligible & (D > 0)
    S = P[active, 1:3]
    c = b["K"][:2, 2]
    f = b["K"][0, 0]
    depth = float(b["fxB"]) / D[active]
    grid = np.histogram2d(S[:, 0], S[:, 1], bins=[4, 3], range=[[0, 640], [0, 400]])[
        0
    ].ravel()
    rays = np.c_[(S - c) / f, np.ones(len(S))]
    src = P[ids, 1:3]
    ray = np.c_[(src - c) / f, np.ones(len(src))]
    rot = (cam[t].inv() * cam[birth]).apply(ray)
    par = ev.norm(o[:, 2:4] - (rot[:, :2] / rot[:, 2:] * f + c))
    one = observed & (age == 1)
    late = observed & (age == 6)
    ix = np.flatnonzero(P[ids, 4] > 0)
    z = support(
        dict(b, target=o[ix, 2:4], id=ids[ix], age=age[ix], t=t[ix], rho=P[ids[ix], 3])
    )
    valid = np.isfinite(z[:, 0])
    scatter = np.median(z[valid, 0]) if valid.any() else np.nan
    disagreement = np.median(z[valid, 1]) if valid.any() else np.nan
    dt = p[-1, 0] - p[0, 0]
    result.update(
        speed=ev.norm(np.diff(p[:, 1:4], axis=0)).sum() / dt,
        rotation=np.rad2deg((R[:-1].inv() * R[1:]).magnitude().sum()) / dt,
        depth=np.median(depth),
        near=np.mean(depth < 10),
        far=np.mean(depth > 20),
        depth_iqr=np.ptp(np.percentile(depth, [25, 75])),
        left=np.mean(S[:, 0] < c[0]),
        bottom=np.mean(S[:, 1] >= c[1]),
        radius=np.median(ev.norm(S - c)),
        density=np.sum((grid / grid.sum()) ** 2),
        survival=late.sum() / max(1, one.sum()),
        short=np.sum((age <= 2) & observed) / max(1, observed.sum()),
        parallax=np.median(par[one]),
        scatter=scatter,
        disagree=disagreement,
        supported=valid.mean(),
        fb=np.median(o[one, 4]),
        total=one.sum(),
    )
    return result


def rows(args):
    route, series = args
    p, b, d = inputs(route, series)
    out = []
    for h in (20, 40):
        for stop in range(h, len(p), h):
            values = calc(*crop(p, b, d, stop - h, stop))
            out.append(
                dict(
                    route=route,
                    series=series,
                    h=h,
                    start=stop - h,
                    stop=stop,
                    time=p[stop, 0],
                    **values,
                )
            )
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    tasks = [("m3ed", "full")] + [(n, s) for s, n in cases()]
    with ProcessPoolExecutor(3) as pool:
        out = sum(pool.map(rows, tasks), [])
    save("features", out)
    print(len(out))
