import json
from pathlib import Path

import numpy as np
from tools.route_map.night.heading import Config, normal, replay
from tools.route_map.night.scoring import Scores


def cases():
    return dict(
        translation=Config("translation"),
        yaw=Config("yaw"),
        rotation=Config(),
        half=Config(weight=0.5),
        motion=Config("motion_only"),
        pose=Config("pose_only"),
        forget=Config(persistence=6),
        rate=Config(extrapolate=1),
        slow=Config(gain=0.2),
        quick=Config(gain=0.8),
    )


def run(n):
    score = Scores(n)
    tr = score.tr
    rows = np.load(n + "_replay.npz")["out"]
    axis = normal(tr[: int(0.4 * len(tr))])
    results = dict(base=score(tr))
    for k, cfg in cases().items():
        out, d = replay(tr, rows, cfg, axis=axis)
        if k == "translation":
            np.testing.assert_array_equal(out, np.loadtxt(n + "_smooth.txt"))
        np.savez("overnight/" + n + "_" + k + ".npz", out=out, diag=d)
        results[k] = dict(**score(out), n=int(d[-1, 0]), nr=int(d[-1, 1]))
    for k, q in results.items():
        print(
            n,
            k,
            *[
                round(q[f], 4)
                for f in ("ape", "common", "fixed", "direction10", "rpe10", "last")
            ],
        )
    return results


if __name__ == "__main__":
    data = {n: run(n) for n in ("park", "garden")}
    Path("overnight/heading.json").write_text(json.dumps(data, indent=2))
