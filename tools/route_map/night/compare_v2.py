"""Whole-route evaluation. Both policies run in a single forward pass over the observations."""

import json

import numpy as np
from tools.route_map.night.recovery import FINAL, Reacquire, RowDirection
from tools.route_map.night.v2study import P, compare, tracks


def apply(wheel, ids, features, state):
    out = wheel.copy()
    diag = []
    j = 0
    for i, x in enumerate(wheel):
        f = None
        if j < len(ids) and ids[j] == i:
            f = features[j]
            j += 1
        out[i] = state.step(x, f)
        diag.append([state.angle, state.target, state.updates])
    assert j == len(ids)
    return out, np.array(diag)


def compare_all(folder):
    wheel, gt = tracks(folder)
    d = np.load(folder / "v2obs.npz")
    ids = np.searchsorted(wheel[:, 0], d["stamps"])
    ok = (ids < len(wheel)) & (ids > 0)
    ids = ids[ok]
    assert np.all(np.diff(ids) > 0)
    assert np.max(abs(np.diff(gt[:, 0]) - 0.2)) < 0.001
    stats = {}
    arrays = {}
    for k in [
        "wheel",
        "brightness",
        "height",
        "flat",
        "recover",
        "recover_height",
        "recover_flat",
        "recover_axis",
        "recover_blind",
    ]:
        state = Reacquire() if k.startswith("recover") else RowDirection(FINAL)
        if k == "wheel":
            out = wheel
            diag = np.zeros((len(wheel), 3))
        else:
            field = k.removeprefix("recover_") if k != "recover" else "brightness"
            features = d["brightness" if field in ("axis", "blind") else field][
                ok
            ].copy()
            if field == "axis":
                features[:, 0] = 0.0
            if field == "blind":
                features[:] = [0.0, 1.0, 0.5, 0.0, 1.0, 1000.0]
            out, diag = apply(wheel, ids, features, state)
        res, est, y = compare(out, gt)
        stats[k] = dict(
            **res,
            updates=state.updates,
            events=getattr(state, "recoveries", []),
            observations=len(ids),
        )
        arrays[k] = est
        arrays[k + "_diag"] = diag
    print(
        folder,
        len(ids),
        *[round(v["xy"], 2) for v in stats.values()],
        len(stats["recover"]["events"]),
        flush=True,
    )
    np.savez_compressed(folder / "comparison.npz", gt=y, **arrays)
    (folder / "comparison.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    for folder in [P, *sorted(P.glob("2023*"))]:
        if (folder / "v2obs.npz").exists():
            compare_all(folder)
