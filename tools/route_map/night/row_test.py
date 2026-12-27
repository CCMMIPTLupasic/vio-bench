"""Cross-check seed-independent recordings and projection assumptions."""

import json
from zipfile import ZipFile

import numpy as np
from tools.route_map.night.fields import data, rolling
from tools.route_map.night.planar import xy
from tools.route_map.night.row_prior import adjust, score
from tools.route_map.night.terra import P


def reliable(r):
    # Reject peaks at / near the search boundary, require the camera to see the gap instead of a wall.
    z = r.copy()
    ok = (
        (r[:, 7] > 0.58)
        & (r[:, 7] < 0.93)
        & (np.abs(r[:, 8]) > np.pi / 2)
        & (r[:, 9] > 0.06)
        & (r[:, 6] > 0.20)
    )
    z[~ok, 6] = 0
    return z


def curves():
    with ZipFile(P / "four_rows.zip") as f:
        raw = np.loadtxt(f.open("camera.txt"))
        g = np.loadtxt(f.open("gps.csv"), delimiter=",")
    out = dict(disparity=raw)
    with ZipFile(P / "terra_controls.zip") as f:
        for k in ("tracked", "linear"):
            out[k] = np.loadtxt(f.open(k + ".txt"))
    return out, g


def report(tr, g):
    v = xy(tr, g)
    d = dict(
        **v,
        proxy=score(tr, g)["proxy"],
        xy_no_arm=xy(tr, g, (0.0, 0.0, 0.0))["xy"],
        xy_mean=xy(tr, g, orient="mean")["xy"],
    )
    return d


def run():
    poses, g = curves()
    _, ids, c = data()
    results = {}
    for n, tr in poses.items():
        stats = {"raw": report(tr, g)}
        for w in (5, 3, 8):
            if n == "disparity":
                r = np.load(P / f"corn_{w}.npz")["values"]
            else:
                r = rolling(tr, ids, c, w)
            np.savez(P / f"corn_{n}_{w}.npz", ids=ids, values=r)
            for mode in ("path", "gate", "cloud"):
                a, cor, ok = adjust(tr, ids, reliable(r), mode)
                stats[f"{mode}_{w}"] = dict(**report(a, g), updates=len(ok))
                if w == 5:
                    np.savez(P / f"row_{n}_{mode}.npz", tr=a, ids=ok, cor=cor)
        results[n] = stats
        print(
            n,
            [(k, round(v["xy"], 3), round(v["lateral"], 3)) for k, v in stats.items()],
            flush=True,
        )
        (P / "rows.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
