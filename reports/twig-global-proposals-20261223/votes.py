"""Rescore the same candidate set. All scoring precedes reference access."""

from proposals import candidates, design, norm
from experiment import save
from pathlib import Path
import numpy as np


def cost(o, K, R, t):
    A, b = design(o, K, R)
    e = norm(np.einsum("nij,mj->nmi", A, t) - b[:, None])
    return np.log1p((e / 1.5) ** 2)


def score(o, K, R, t, side, offset):
    err = cost(o, K, R, t)
    cells = np.floor((o[:, :2] + offset) / side).astype(int) @ [1, 64]
    u, j, count = np.unique(cells, return_inverse=True, return_counts=True)
    by_cell = np.stack([np.bincount(j, weights=e) / count for e in err.T], 1)
    return dict(
        raw=err.mean(0),
        equal=by_cell.mean(0),
        majority=-(by_cell == by_cell.min(1, keepdims=True)).mean(0),
    )


def run(path, source, side, offset):
    z = dict(np.load(path))
    n, packet, j = path.stem.split("_")
    t, _ = candidates(z[source], z["K"], z["R"])
    steps = norm(t + z["R"] @ z["lever"] - z["lever"])
    votes = {k: score(z[k], z["K"], z["R"], t, side, offset) for k in ["ct", "short"]}
    rows = []
    for rule in ["raw", "equal", "majority"]:
        for voter, w in [("ct", 1.0), ("short", 0.0), ("mix", 0.5)]:
            v = w * votes["ct"][rule] + (1 - w) * votes["short"][rule]
            tied = len(v) == 2 and np.isclose(v[0], v[1])
            rows.append(
                dict(
                    source=source,
                    packet=int(packet),
                    j=int(j),
                    side=side,
                    offset=offset,
                    voter=voter,
                    rule=rule,
                    step=steps[v.argmin()] if not tied else np.nan,
                )
            )
    truth = float(np.load(path.with_name(path.stem + "_truth.npy")))
    for r in rows:
        r["truth"] = truth
    return rows


if __name__ == "__main__":
    out = []
    summary = []
    for source in ["ct", "short"]:
        for side, offset in [(80, 0), (80, 40), (60, 0), (100, 0)]:
            rows = sum(
                [
                    run(f, source, side, offset)
                    for f in sorted(Path("inputs").glob("*.npz"))
                ],
                [],
            )
            out += rows
            for key in ["ct", "short", "mix"]:
                for rule in ["raw", "equal", "majority"]:
                    for scene in ["shadow", "control"]:
                        cases = [
                            r
                            for r in rows
                            if r["voter"] == key
                            and r["rule"] == rule
                            and (r["packet"] in (769, 805)) == (scene == "shadow")
                        ]
                        y = np.array([r["truth"] for r in cases])
                        e = abs(np.array([r["step"] for r in cases]) - y)
                        summary.append(
                            dict(
                                source=source,
                                side=side,
                                offset=offset,
                                voter=key,
                                rule=rule,
                                scene=scene,
                                N=len(e),
                                ok=sum(e <= np.maximum(0.05, 0.3 * y)),
                                abstain=np.isnan(e).sum(),
                                mae_mm=1000 * np.nanmean(e),
                            )
                        )
    save("votes", out)
    save("vote_summary", summary)
