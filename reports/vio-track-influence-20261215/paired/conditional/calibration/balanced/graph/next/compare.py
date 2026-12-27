from score import load, routes, score, root
from run_stream import replay
import csv, sys, numpy as np
from pathlib import Path

here = Path(__file__).parent


def run(n, mode, verify=False):
    a = load(n, mode)
    configs = [("base", "balanced-tilt", {}), ("combined", "balanced-turn", {})]
    if mode == "main":
        configs += [
            ("ray", "balanced-turn", dict(turn=False)),
            ("turn", "balanced-turn", dict(ray=0.0)),
        ]
    rows = []
    for tag, profile, kw in configs:
        p, y, h = replay(a, profile, **kw)
        scores, v = score(n, a, p, y)
        assert np.isfinite(p).all() and np.isfinite(y).all() and np.isfinite(h).all()
        if tag == "base":
            ref = v
            val = scores
            old = np.load(root / "baseline" / (n + "-" + mode + "-balanced-tilt.npz"))
            for data, k in ((p, "p"), (y, "y")):
                np.testing.assert_allclose(data, old[k], atol=2.0e-6, rtol=0.0)
        np.testing.assert_array_equal(v[:, 0], ref[:, 0])
        path = here / (n + "-" + mode + "-" + tag + ".npz")
        if verify:
            cached = np.load(path)
            for k, r in zip(("p", "y", "h"), (p, y, h)):
                np.testing.assert_allclose(cached[k], r, atol=2.0e-6, rtol=0.0)
        else:
            np.savez_compressed(path, p=p, y=y, h=h)
        act = h[h[:, -1] != 0.0]
        row = dict(
            ds=n,
            mode=mode,
            variant=tag,
            **scores,
            gain=100 * (1 - scores["ape"] / val["ape"]),
            updates=len(act),
            first_s=act[0, 0] if len(act) else 0.0,
            avg_turn=act[:, 6].mean() if len(act) else 0.0,
        )
        rows.append(row)
        print(
            n,
            mode,
            tag,
            *[round(row[k], 6) for k in ("ape", "end", "gain", "updates", "avg_turn")],
            flush=True,
        )
    return rows


def collect(n, verify=False):
    rows = [r for mode in ("main", "wide") for r in run(n, mode, verify)]
    if verify:
        expected = [
            q for q in csv.DictReader(open(here / "scores.csv")) if q["ds"] == n
        ]
        assert len(expected) == len(rows) == 6
        for q, r in zip(expected, rows):
            assert [q[k] for k in ("ds", "mode", "variant")] == [
                r[k] for k in ("ds", "mode", "variant")
            ]
            np.testing.assert_allclose(
                [float(q[k]) for k in list(r)[3:]],
                [r[k] for k in list(r)[3:]],
                atol=2.0e-5,
                rtol=1.0e-5,
            )
    else:
        with open(here / (n + "-check.csv"), "w") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    collect(sys.argv[1], "--verify" in sys.argv)
